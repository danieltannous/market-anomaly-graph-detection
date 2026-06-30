"""
src/stage4_anomaly_detection.py
================================
Stage 4: Anomaly Detection

Applies multiple anomaly detection methods to the graph metric time series
from Stage 3, flagging windows where network topology deviates significantly
from recent norms.

Methods (three categories):
    STATISTICAL: Z-Score, CUSUM, EWMA
    ML: Isolation Forest, LOF, Elliptic Envelope, One-Class SVM
    ENSEMBLE: Score Averaging, Majority Voting

Author: Daniel Tannous
Date: 2026
"""

import sys
import time
import logging
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler, MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    FEATURES_DIR, ANOMALY_DIR, REPORTS_DIR,
    CONTAMINATION, ZSCORE_THRESHOLD, CUSUM_DRIFT, CUSUM_THRESHOLD,
    EWMA_LAMBDA, EWMA_L, RANDOM_SEED,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(REPORTS_DIR / "stage4_log.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)



# SECTION 1: FEATURE PREPARATION


EXCLUDE_COLS = {
    "window_id", "start_date", "end_date",
    "mst_n_nodes", "mst_n_edges", "thresh_n_nodes",
    "thresh_n_edges", "corr_n_assets", "corr_n_valid_pairs",
    "mst_degree_mean",
}


def prepare_features(features_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Prepare feature matrix for anomaly detection.

    Removes metadata/constant columns, selects numeric columns,
    handles NaN, drops zero-variance columns.
    """
    feature_cols = [c for c in features_df.columns if c not in EXCLUDE_COLS]
    feature_matrix = features_df[feature_cols].select_dtypes(include=[np.number]).copy()
    feature_matrix = feature_matrix.ffill().bfill()
    feature_matrix = feature_matrix.dropna(axis=1, how="all")

    low_var = feature_matrix.std() < 1e-10
    if low_var.any():
        dropped = low_var[low_var].index.tolist()
        logger.info(f"  Dropped {len(dropped)} zero-variance features: {dropped}")
        feature_matrix = feature_matrix.loc[:, ~low_var]

    return feature_matrix, feature_matrix.columns.tolist()



# SECTION 2: STATISTICAL ANOMALY DETECTION


def detect_zscore(
    feature_matrix: pd.DataFrame,
    threshold: float = ZSCORE_THRESHOLD,
    rolling_window: int = 50,
) -> pd.DataFrame:
    """
    Z-score anomaly detection. Flags points where ANY feature exceeds
    k standard deviations from a rolling mean. Catches sharp spikes.
    """
    rolling_mean = feature_matrix.rolling(window=rolling_window, min_periods=20).mean()
    rolling_std = feature_matrix.rolling(window=rolling_window, min_periods=20).std()
    rolling_std = rolling_std.replace(0, np.nan)

    z_scores = (feature_matrix - rolling_mean) / rolling_std
    max_abs_z = z_scores.abs().max(axis=1)

    result = pd.DataFrame(index=feature_matrix.index)
    result["zscore_score"] = max_abs_z
    result["zscore_flag"] = (max_abs_z > threshold).astype(int)
    return result


def detect_cusum(
    feature_matrix: pd.DataFrame,
    drift: float = CUSUM_DRIFT,
    threshold: float = CUSUM_THRESHOLD,
    rolling_window: int = 50,
) -> pd.DataFrame:
    """
    CUSUM anomaly detection applied to RATE OF CHANGE of features.

    Key insight: applying CUSUM to raw feature levels on a 20-year
    dataset causes permanent triggering because the market's baseline
    correlation structure genuinely evolves over decades. Instead, we
    apply CUSUM to the first differences (period-over-period changes),
    which are stationary. This detects ACCELERATING changes — exactly
    the signature of an approaching crisis where network topology
    shifts faster than normal (Page, 1954).
    """
    # Compute first differences — rate of change between consecutive windows
    diffs = feature_matrix.diff().iloc[1:]
    n = len(diffs)

    max_cusum = np.zeros(n)

    for col in diffs.columns:
        series = diffs[col].values

        # Rolling statistics for the rate of change
        roll_mu = pd.Series(series).rolling(
            window=rolling_window, min_periods=20
        ).mean().values
        roll_sigma = pd.Series(series).rolling(
            window=rolling_window, min_periods=20
        ).std().values

        s_pos = 0.0
        s_neg = 0.0

        for t in range(rolling_window, n):
            mu = roll_mu[t - 1] if np.isfinite(roll_mu[t - 1]) else 0
            sigma = roll_sigma[t - 1] if np.isfinite(roll_sigma[t - 1]) else 1

            if sigma < 1e-10:
                continue

            K = drift * sigma
            H = threshold * sigma

            s_pos = max(0, s_pos + (series[t] - mu) - K)
            s_neg = max(0, s_neg - (series[t] - mu) - K)

            cusum_val = max(s_pos, s_neg) / H if H > 0 else 0
            max_cusum[t] = max(max_cusum[t], cusum_val)

            # Reset after alarm to prevent permanent triggering
            if s_pos > H:
                s_pos = 0
            if s_neg > H:
                s_neg = 0

    # Align back to original index (first row lost to differencing)
    result = pd.DataFrame(index=feature_matrix.index)
    result["cusum_score"] = np.nan
    result.iloc[1:, 0] = max_cusum
    result["cusum_score"] = result["cusum_score"].fillna(0)
    result["cusum_flag"] = (result["cusum_score"] > 1.0).astype(int)

    return result


def detect_ewma(
    feature_matrix: pd.DataFrame,
    lam: float = EWMA_LAMBDA,
    L: float = EWMA_L,
    rolling_window: int = 50,
) -> pd.DataFrame:
    """
    EWMA control chart applied to RATE OF CHANGE of features.

    Same rationale as CUSUM — applying to first differences ensures
    stationarity and detects acceleration in structural change rather
    than permanent level shifts.

    EWMA statistic: Z_t = lambda * x_t + (1 - lambda) * Z_{t-1}
    Control limits: mu +/- L * sigma * sqrt(lambda / (2 - lambda))
    """
    diffs = feature_matrix.diff().iloc[1:]
    n = len(diffs)

    max_ewma_score = np.zeros(n)

    for col in diffs.columns:
        series = diffs[col].values

        roll_mu = pd.Series(series).rolling(
            window=rolling_window, min_periods=20
        ).mean().values
        roll_sigma = pd.Series(series).rolling(
            window=rolling_window, min_periods=20
        ).std().values

        z = 0.0  # EWMA statistic

        for t in range(rolling_window, n):
            z = lam * series[t] + (1 - lam) * z

            mu = roll_mu[t - 1] if np.isfinite(roll_mu[t - 1]) else 0
            sigma = roll_sigma[t - 1] if np.isfinite(roll_sigma[t - 1]) else 1

            if sigma < 1e-10:
                continue

            cl = L * sigma * np.sqrt(lam / (2 - lam))
            if cl > 0:
                ewma_dev = abs(z - mu) / cl
                max_ewma_score[t] = max(max_ewma_score[t], ewma_dev)

    result = pd.DataFrame(index=feature_matrix.index)
    result["ewma_score"] = np.nan
    result.iloc[1:, 0] = max_ewma_score
    result["ewma_score"] = result["ewma_score"].fillna(0)
    result["ewma_flag"] = (result["ewma_score"] > 1.0).astype(int)

    return result



# SECTION 3: MACHINE LEARNING ANOMALY DETECTION


def detect_isolation_forest(
    feature_matrix: pd.DataFrame,
    contamination: float = CONTAMINATION,
) -> pd.DataFrame:
    """
    Isolation Forest — isolates anomalies via random partitioning.
    No distributional assumptions. (Liu et al., 2008)
    """
    scaler = StandardScaler()
    X = scaler.fit_transform(feature_matrix.values)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_samples="auto",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X)

    raw_scores = model.score_samples(X)
    predictions = model.predict(X)
    scores = -raw_scores  # Higher = more anomalous

    result = pd.DataFrame(index=feature_matrix.index)
    result["iforest_score"] = scores
    result["iforest_flag"] = (predictions == -1).astype(int)
    return result


def detect_lof(
    feature_matrix: pd.DataFrame,
    contamination: float = CONTAMINATION,
    n_neighbors: int = 20,
) -> pd.DataFrame:
    """
    Local Outlier Factor — catches contextual anomalies via
    local density comparison. (Breunig et al., 2000)
    """
    scaler = StandardScaler()
    X = scaler.fit_transform(feature_matrix.values)

    model = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contamination,
        novelty=False,
        n_jobs=-1,
    )
    predictions = model.fit_predict(X)
    raw_scores = -model.negative_outlier_factor_

    result = pd.DataFrame(index=feature_matrix.index)
    result["lof_score"] = raw_scores
    result["lof_flag"] = (predictions == -1).astype(int)
    return result


def detect_elliptic_envelope(
    feature_matrix: pd.DataFrame,
    contamination: float = CONTAMINATION,
) -> pd.DataFrame:
    """
    Elliptic Envelope — multivariate Gaussian with Mahalanobis distance.
    Captures correlations BETWEEN graph metrics.
    """
    scaler = StandardScaler()
    X = scaler.fit_transform(feature_matrix.values)

    try:
        model = EllipticEnvelope(
            contamination=contamination,
            random_state=RANDOM_SEED,
            support_fraction=0.9,
        )
        model.fit(X)
        raw_scores = model.decision_function(X)
        predictions = model.predict(X)
        scores = -raw_scores
    except Exception as e:
        logger.warning(f"  Elliptic Envelope failed: {e}. Using NaN scores.")
        scores = np.full(len(X), np.nan)
        predictions = np.ones(len(X))

    result = pd.DataFrame(index=feature_matrix.index)
    result["envelope_score"] = scores
    result["envelope_flag"] = (predictions == -1).astype(int)
    return result


def detect_ocsvm(
    feature_matrix: pd.DataFrame,
    contamination: float = CONTAMINATION,
    train_end_idx: int = None,
) -> pd.DataFrame:
    """
    One-Class SVM — semi-supervised, trained on known-normal period.

    Uses a percentile-based flagging approach instead of the raw SVM
    decision boundary, which is often poorly calibrated. We train on
    the normal period, compute scores for all data, then flag the
    top (contamination %) as anomalies. (Schölkopf et al., 2001)
    """
    scaler = StandardScaler()

    if train_end_idx is None:
        train_end_idx = len(feature_matrix) // 5

    X_train = feature_matrix.iloc[:train_end_idx].values
    scaler.fit(X_train)
    X_all = scaler.transform(feature_matrix.values)

    model = OneClassSVM(
        kernel="rbf",
        nu=0.1,  # Moderate nu for training — actual threshold via percentile
        gamma="scale",
    )
    model.fit(X_all[:train_end_idx])

    raw_scores = model.decision_function(X_all)
    scores = -raw_scores  # Higher = more anomalous

    # Use percentile-based thresholding instead of SVM's raw boundary
    score_threshold = np.percentile(scores, (1 - contamination) * 100)
    flags = (scores >= score_threshold).astype(int)

    result = pd.DataFrame(index=feature_matrix.index)
    result["ocsvm_score"] = scores
    result["ocsvm_flag"] = flags
    return result



# SECTION 4: ENSEMBLE METHODS


def build_ensembles(
    all_results: pd.DataFrame,
    contamination: float = CONTAMINATION,
) -> pd.DataFrame:
    """
    Combine individual detectors into ensemble predictions.

    1. SCORE AVERAGING: normalise scores to [0,1], average, threshold
       at the (1 - contamination) percentile.
    2. MAJORITY VOTING: flag if >= 3 out of 7 detectors agree.
    """
    score_cols = [c for c in all_results.columns if c.endswith("_score")]
    flag_cols = [c for c in all_results.columns if c.endswith("_flag")]

    # Score Averaging
    scaler = MinMaxScaler()
    scores_matrix = all_results[score_cols].fillna(all_results[score_cols].median())

    normalised = pd.DataFrame(
        scaler.fit_transform(scores_matrix),
        index=all_results.index,
        columns=score_cols,
    )
    avg_score = normalised.mean(axis=1)
    score_threshold = avg_score.quantile(1 - contamination)

    ensemble = pd.DataFrame(index=all_results.index)
    ensemble["ensemble_avg_score"] = avg_score
    ensemble["ensemble_avg_flag"] = (avg_score >= score_threshold).astype(int)

    # Majority Voting
    flag_matrix = all_results[flag_cols]
    vote_count = flag_matrix.sum(axis=1)
    ensemble["ensemble_vote_count"] = vote_count
    ensemble["ensemble_vote_flag"] = (vote_count >= 3).astype(int)

    # Combined
    ensemble["ensemble_combined_flag"] = (
        (ensemble["ensemble_avg_flag"] == 1) |
        (ensemble["ensemble_vote_flag"] == 1)
    ).astype(int)

    return ensemble



# SECTION 5: MAIN PIPELINE


def run_anomaly_detection(
    features_df: pd.DataFrame,
    market_name: str,
    output_dir: Path,
    normal_period_end: str = None,
) -> pd.DataFrame:
    """Run the complete anomaly detection pipeline for a single market."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Running anomaly detection for {market_name}...")

    feature_matrix, feature_names = prepare_features(features_df)
    logger.info(f"  Feature matrix: {feature_matrix.shape[0]} windows x {len(feature_names)} features")

    # Determine OCSVM training period
    if normal_period_end is not None:
        train_mask = feature_matrix.index <= normal_period_end
        train_end_idx = train_mask.sum()
        logger.info(f"  OCSVM training period: first {train_end_idx} windows (up to {normal_period_end})")
    else:
        train_end_idx = None
        logger.info(f"  OCSVM training period: first 20% of data")

    # Statistical
    logger.info("  Running statistical detectors...")
    zscore_results = detect_zscore(feature_matrix)
    logger.info(f"    Z-Score: {zscore_results['zscore_flag'].sum()} anomalies flagged")

    cusum_results = detect_cusum(feature_matrix)
    logger.info(f"    CUSUM: {cusum_results['cusum_flag'].sum()} anomalies flagged")

    ewma_results = detect_ewma(feature_matrix)
    logger.info(f"    EWMA: {ewma_results['ewma_flag'].sum()} anomalies flagged")

    statistical = pd.concat([zscore_results, cusum_results, ewma_results], axis=1)
    statistical.to_parquet(output_dir / "statistical_results.parquet")

    # ML
    logger.info("  Running ML detectors...")
    iforest_results = detect_isolation_forest(feature_matrix)
    logger.info(f"    Isolation Forest: {iforest_results['iforest_flag'].sum()} anomalies flagged")

    lof_results = detect_lof(feature_matrix)
    logger.info(f"    LOF: {lof_results['lof_flag'].sum()} anomalies flagged")

    envelope_results = detect_elliptic_envelope(feature_matrix)
    logger.info(f"    Elliptic Envelope: {envelope_results['envelope_flag'].sum()} anomalies flagged")

    ocsvm_results = detect_ocsvm(feature_matrix, train_end_idx=train_end_idx)
    logger.info(f"    One-Class SVM: {ocsvm_results['ocsvm_flag'].sum()} anomalies flagged")

    ml = pd.concat([iforest_results, lof_results, envelope_results, ocsvm_results], axis=1)
    ml.to_parquet(output_dir / "ml_results.parquet")

    # Ensembles
    logger.info("  Building ensemble detectors...")
    all_individual = pd.concat([statistical, ml], axis=1)
    ensemble_results = build_ensembles(all_individual)

    logger.info(f"    Score Averaging: {ensemble_results['ensemble_avg_flag'].sum()} anomalies flagged")
    logger.info(f"    Majority Voting: {ensemble_results['ensemble_vote_flag'].sum()} anomalies flagged")
    logger.info(f"    Combined: {ensemble_results['ensemble_combined_flag'].sum()} anomalies flagged")

    ensemble_results.to_parquet(output_dir / "ensemble_results.parquet")

    # Save everything
    complete = pd.concat([all_individual, ensemble_results], axis=1)
    complete.to_parquet(output_dir / "all_results.parquet")

    # Summary
    logger.info(f"\n  {market_name} Anomaly Detection Summary:")
    flag_cols = [c for c in complete.columns if c.endswith("_flag")]
    for col in flag_cols:
        n = complete[col].sum()
        pct = n / len(complete) * 100
        logger.info(f"    {col}: {n} ({pct:.1f}%)")

    return complete



# SECTION 6: MAIN ENTRY POINT


def main():
    parser = argparse.ArgumentParser(description="Stage 4: Anomaly Detection")
    parser.add_argument("--sp500", action="store_true", help="S&P 500 only")
    parser.add_argument("--crypto", action="store_true", help="Crypto only")
    args = parser.parse_args()

    run_both = not args.sp500 and not args.crypto
    start_time = time.time()

    logger.info("=" * 70)
    logger.info("STAGE 4: ANOMALY DETECTION")
    logger.info("=" * 70)

    np.random.seed(RANDOM_SEED)
    sp500_results = crypto_results = None

    if args.sp500 or run_both:
        sp500_features = pd.read_parquet(FEATURES_DIR / "sp500_combined_features.parquet")
        logger.info(f"Loaded S&P 500 features: {sp500_features.shape}")
        sp500_results = run_anomaly_detection(
            sp500_features, "S&P 500",
            ANOMALY_DIR / "sp500",
            normal_period_end="2007-06-30",
        )

    if args.crypto or run_both:
        crypto_features = pd.read_parquet(FEATURES_DIR / "crypto_combined_features.parquet")
        logger.info(f"Loaded Crypto features: {crypto_features.shape}")
        crypto_results = run_anomaly_detection(
            crypto_features, "Crypto",
            ANOMALY_DIR / "crypto",
            normal_period_end=None,
        )

    elapsed = time.time() - start_time
    logger.info("=" * 70)
    logger.info(f"STAGE 4 COMPLETE in {elapsed:.1f} seconds ({elapsed / 60:.1f} minutes)")
    logger.info("=" * 70)

    # Summary
    print("\n" + "=" * 70)
    print("STAGE 4 OUTPUT SUMMARY")
    print("=" * 70)

    output_files = [
        ("S&P 500 statistical results", ANOMALY_DIR / "sp500" / "statistical_results.parquet"),
        ("S&P 500 ML results", ANOMALY_DIR / "sp500" / "ml_results.parquet"),
        ("S&P 500 ensemble results", ANOMALY_DIR / "sp500" / "ensemble_results.parquet"),
        ("S&P 500 all results", ANOMALY_DIR / "sp500" / "all_results.parquet"),
        ("Crypto statistical results", ANOMALY_DIR / "crypto" / "statistical_results.parquet"),
        ("Crypto ML results", ANOMALY_DIR / "crypto" / "ml_results.parquet"),
        ("Crypto ensemble results", ANOMALY_DIR / "crypto" / "ensemble_results.parquet"),
        ("Crypto all results", ANOMALY_DIR / "crypto" / "all_results.parquet"),
    ]

    for label, path in output_files:
        exists = "Y" if path.exists() else "X"
        size = ""
        if path.exists():
            sb = path.stat().st_size
            size = f" ({sb/1_000_000:.1f} MB)" if sb > 1_000_000 else f" ({sb/1_000:.1f} KB)"
        print(f"  [{exists}] {label}: {path.name}{size}")

    for name, results in [("S&P 500", sp500_results), ("Crypto", crypto_results)]:
        if results is not None:
            print(f"\n{name} Detection Rates:")
            for col in [c for c in results.columns if c.endswith("_flag")]:
                n = results[col].sum()
                pct = n / len(results) * 100
                method = col.replace("_flag", "")
                print(f"  {method:25s}: {n:4d} flagged ({pct:5.1f}%)")

    print(f"\nTotal runtime: {elapsed:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
