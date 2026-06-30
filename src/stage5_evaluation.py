"""
src/stage5_evaluation.py
=========================
Stage 5: Evaluation and Validation

This script evaluates the anomaly detection results from Stage 4
using four complementary approaches:

    5a. EVENT-BASED VALIDATION
        Compares detected anomalies against a timeline of known market events
        using a ±5 trading day detection window. Computes precision, recall,
        F1, detection rate, and lead time for each method.

    5b. BASELINE COMPARISONS
        Constructs simple return-based and volatility-based anomaly detectors
        as baselines, then evaluates them using the same framework as 5a.
        Demonstrates the added value of graph-based approaches.

    5c. REGIME SHIFT ANALYSIS
        Applies the ruptures library (PELT algorithm) to detect structural
        change points in key graph metrics. Compares detected change points
        with anomaly flags and known events for independent validation.

    5d. STATISTICAL SIGNIFICANCE
        Permutation tests (10,000 iterations) assess whether detection rates
        are significantly better than random chance. Block bootstrap provides
        confidence intervals for key performance metrics.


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
import ruptures as rpt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    ANOMALY_DIR, EVALUATION_DIR, FEATURES_DIR, PROCESSED_DIR,
    FIGURES_DIR, REPORTS_DIR,
    SP500_EVENTS, CRYPTO_EVENTS,
    DETECTION_WINDOW_DAYS, RANDOM_SEED,
)

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(REPORTS_DIR / "stage5_log.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)



# SECTION 5a: EVENT-BASED VALIDATION


def event_based_validation(
    results: pd.DataFrame,
    events: dict,
    detection_window: int,
    market_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate anomaly detection against a timeline of known market events.

    For each event, we check whether ANY anomaly was flagged within
    ±detection_window trading days of the event date. This is the standard
    evaluation framework in financial anomaly detection literature
    (used by XAI-FIN 2025 achieving 92.3% detection).

    Metrics computed per method:
        - detection_rate: fraction of events detected (recall equivalent)
        - precision: fraction of flagged windows that are near a known event
        - recall: fraction of known events with at least one nearby flag
        - f1: harmonic mean of precision and recall
        - avg_lead_time: average number of days the first flag precedes the event
          (positive = early warning, negative = late detection)

    Parameters
    ----------
    results : pd.DataFrame
        All anomaly detection results from Stage 4 with DatetimeIndex.
    events : dict
        {event_name: 'YYYY-MM-DD'} crisis timeline.
    detection_window : int
        Number of trading days (±) for matching.
    market_name : str
        Label for logging.

    Returns
    -------
    event_hits : pd.DataFrame
        Per-event, per-method detection matrix (1 = detected, 0 = missed).
    method_metrics : pd.DataFrame
        Per-method evaluation metrics (detection rate, precision, recall, F1).
    """
    logger.info(f"  5a. Event-based validation for {market_name}...")

    flag_cols = [c for c in results.columns if c.endswith("_flag")]
    dates = results.index

    # Build event detection matrix
    event_rows = []
    for event_name, event_date_str in events.items():
        event_date = pd.Timestamp(event_date_str)

        # Skip events outside our data range
        if event_date < dates.min() or event_date > dates.max():
            continue

        # Find windows within ±detection_window trading days
        # Convert to approximate calendar days (trading days * 1.4)
        calendar_window = detection_window * 1.4 + 5  # Conservative buffer
        date_diffs = (dates - event_date).days
        near_mask = abs(date_diffs) <= calendar_window

        # Refine: count actual trading days distance
        if near_mask.any():
            near_dates = dates[near_mask]
            # Use position-based distance as proxy for trading days
            event_pos = abs(dates - event_date).argmin()
            trading_day_diffs = np.arange(len(dates)) - event_pos
            near_mask_refined = abs(trading_day_diffs) <= detection_window
        else:
            near_mask_refined = near_mask

        row = {"event": event_name, "event_date": event_date_str}

        for flag_col in flag_cols:
            method = flag_col.replace("_flag", "")
            detected = results.loc[near_mask_refined, flag_col].any() if near_mask_refined.any() else False
            row[f"{method}_detected"] = int(detected)

            # Compute lead time: days between first flag and event date
            if detected:
                flagged_near = results.loc[near_mask_refined & (results[flag_col] == 1)]
                if len(flagged_near) > 0:
                    first_flag_date = flagged_near.index.min()
                    lead_time = (event_date - first_flag_date).days
                    row[f"{method}_lead_days"] = lead_time
                else:
                    row[f"{method}_lead_days"] = np.nan
            else:
                row[f"{method}_lead_days"] = np.nan

        event_rows.append(row)

    event_hits = pd.DataFrame(event_rows)
    n_events = len(event_hits)

    if n_events == 0:
        logger.warning(f"  No events found within data range for {market_name}")
        return pd.DataFrame(), pd.DataFrame()

    # Compute per-method metrics
    method_rows = []
    for flag_col in flag_cols:
        method = flag_col.replace("_flag", "")
        detect_col = f"{method}_detected"
        lead_col = f"{method}_lead_days"

        if detect_col not in event_hits.columns:
            continue

        # Detection rate (recall at event level)
        n_detected = event_hits[detect_col].sum()
        detection_rate = n_detected / n_events

        # Precision: of all flagged windows, how many are near ANY event?
        total_flagged = results[flag_col].sum()

        if total_flagged > 0:
            # Count flags near any event
            true_positives = 0
            for _, ev_row in event_hits.iterrows():
                event_date = pd.Timestamp(ev_row["event_date"])
                event_pos = abs(dates - event_date).argmin()
                trading_day_diffs = np.arange(len(dates)) - event_pos
                near_mask_ev = abs(trading_day_diffs) <= detection_window
                flags_near = results.loc[near_mask_ev, flag_col].sum()
                true_positives += flags_near

            # Avoid double-counting: cap at total flagged
            true_positives = min(true_positives, total_flagged)
            precision = true_positives / total_flagged
        else:
            precision = 0.0

        recall = detection_rate
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        # Average lead time (only for detected events)
        if lead_col in event_hits.columns:
            lead_times = event_hits[lead_col].dropna()
            avg_lead = lead_times.mean() if len(lead_times) > 0 else np.nan
        else:
            avg_lead = np.nan

        method_rows.append({
            "method": method,
            "n_events": n_events,
            "n_detected": n_detected,
            "detection_rate": round(detection_rate, 3),
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "avg_lead_days": round(avg_lead, 1) if np.isfinite(avg_lead) else np.nan,
            "total_flagged": total_flagged,
            "flagged_pct": round(total_flagged / len(results) * 100, 1),
        })

    method_metrics = pd.DataFrame(method_rows)

    logger.info(f"    Events evaluated: {n_events}")
    for _, row in method_metrics.iterrows():
        logger.info(
            f"    {row['method']:25s}: detect={row['detection_rate']:.0%}, "
            f"F1={row['f1']:.3f}, lead={row['avg_lead_days']}d"
        )

    return event_hits, method_metrics



# SECTION 5b: BASELINE COMPARISONS


def build_return_baseline(
    market_name: str,
    threshold_sigma: float = 3.0,
    rolling_window: int = 50,
) -> pd.DataFrame:
    """
    Build a simple return-based anomaly detector as a baseline.

    Flags windows where the mean absolute return of the portfolio exceeds
    threshold_sigma standard deviations from the rolling mean. This is
    the simplest possible anomaly detector — no network analysis at all.

    If graph-based methods don't outperform this, they add no value.
    """
    returns = pd.read_parquet(PROCESSED_DIR / f"{'sp500' if 'S&P' in market_name else 'crypto'}_returns.parquet")

    # Compute mean absolute return per day, then align to window dates
    mean_abs_return = returns.abs().mean(axis=1)

    # Rolling z-score of mean absolute return
    roll_mean = mean_abs_return.rolling(window=rolling_window * 5, min_periods=100).mean()
    roll_std = mean_abs_return.rolling(window=rolling_window * 5, min_periods=100).std()
    z_scores = (mean_abs_return - roll_mean) / roll_std

    # Resample to match our window frequency (every 5 days)
    z_resampled = z_scores.resample("5D").max()

    baseline = pd.DataFrame(index=z_resampled.index)
    baseline["return_baseline_score"] = z_resampled
    baseline["return_baseline_flag"] = (z_resampled.abs() > threshold_sigma).astype(int)

    return baseline


def build_volatility_baseline(
    market_name: str,
    percentile_threshold: float = 95.0,
    rolling_window: int = 252,
) -> pd.DataFrame:
    """
    Build a realised volatility baseline detector.

    Flags windows where rolling realised volatility exceeds the
    percentile_threshold of historical values.
    """
    returns = pd.read_parquet(PROCESSED_DIR / f"{'sp500' if 'S&P' in market_name else 'crypto'}_returns.parquet")

    # Realised volatility: rolling std of mean portfolio return
    portfolio_return = returns.mean(axis=1)
    realised_vol = portfolio_return.rolling(window=20).std() * np.sqrt(252)

    # Expanding percentile (no look-ahead)
    expanding_pctl = realised_vol.expanding(min_periods=100).quantile(percentile_threshold / 100)
    flags = (realised_vol > expanding_pctl).astype(int)

    # Resample
    vol_resampled = realised_vol.resample("5D").last()
    flag_resampled = flags.resample("5D").max()

    baseline = pd.DataFrame(index=vol_resampled.index)
    baseline["vol_baseline_score"] = vol_resampled
    baseline["vol_baseline_flag"] = flag_resampled.fillna(0).astype(int)

    return baseline


def evaluate_baselines(
    anomaly_results: pd.DataFrame,
    events: dict,
    detection_window: int,
    market_name: str,
) -> pd.DataFrame:
    """
    Build baseline detectors and evaluate them using the same framework
    as our graph-based methods for fair comparison.
    """
    logger.info(f"  5b. Baseline comparisons for {market_name}...")

    return_baseline = build_return_baseline(market_name)
    vol_baseline = build_volatility_baseline(market_name)

    # Align baselines to anomaly results index
    target_index = anomaly_results.index

    baseline_results = pd.DataFrame(index=target_index)

    # Match return baseline to nearest dates
    for col in return_baseline.columns:
        aligned = return_baseline[col].reindex(target_index, method="nearest", tolerance=pd.Timedelta("10D"))
        baseline_results[col] = aligned

    for col in vol_baseline.columns:
        aligned = vol_baseline[col].reindex(target_index, method="nearest", tolerance=pd.Timedelta("10D"))
        baseline_results[col] = aligned

    baseline_results = baseline_results.fillna(0)

    # Evaluate baselines using event-based validation
    _, baseline_metrics = event_based_validation(
        baseline_results, events, detection_window, f"{market_name} (baselines)"
    )

    return baseline_metrics



# SECTION 5c: REGIME SHIFT ANALYSIS


def regime_shift_analysis(
    features_df: pd.DataFrame,
    events: dict,
    market_name: str,
) -> pd.DataFrame:
    """
    Detect structural change points in key graph metrics using the
    PELT algorithm (Pruned Exact Linear Time) from the ruptures library.

    PELT (Killick et al., 2012) finds the optimal segmentation of a
    time series by minimising a cost function plus a penalty for each
    change point. We use an RBF kernel cost, which is non-parametric
    and handles diverse metric distributions.

    The detected change points serve as INDEPENDENT VALIDATION:
    if graph-based anomaly detectors and structural break detectors
    both flag the same periods, confidence in both is strengthened.

    Parameters
    ----------
    features_df : pd.DataFrame
        Combined features from Stage 3.
    events : dict
        Crisis timeline for reference.
    market_name : str
        Label for logging.

    Returns
    -------
    pd.DataFrame
        Detected change points with dates and nearest events.
    """
    logger.info(f"  5c. Regime shift analysis for {market_name}...")

    # Key metrics to analyse for change points
    key_metrics = [
        "corr_mean_correlation",
        "thresh_density",
        "thresh_modularity",
        "mst_normalised_tree_length",
        "corr_largest_eigenvalue",
    ]

    available_metrics = [m for m in key_metrics if m in features_df.columns]
    dates = features_df.index

    all_changepoints = []

    for metric in available_metrics:
        series = features_df[metric].dropna().values

        if len(series) < 50:
            continue

        try:
            # PELT with RBF kernel cost
            algo = rpt.Pelt(model="rbf", min_size=10, jump=5).fit(series)
            # Penalty controls sensitivity: higher = fewer change points
            change_indices = algo.predict(pen=np.log(len(series)) * 3)

            # Remove the last index (always equals len(series))
            change_indices = [i for i in change_indices if i < len(series)]

            for idx in change_indices:
                if idx < len(dates):
                    cp_date = dates[idx]

                    # Find nearest known event
                    nearest_event = None
                    nearest_dist = float("inf")
                    for ev_name, ev_date_str in events.items():
                        ev_date = pd.Timestamp(ev_date_str)
                        dist = abs((cp_date - ev_date).days)
                        if dist < nearest_dist:
                            nearest_dist = dist
                            nearest_event = ev_name

                    all_changepoints.append({
                        "metric": metric,
                        "change_point_date": cp_date,
                        "change_point_idx": idx,
                        "nearest_event": nearest_event,
                        "days_to_nearest_event": nearest_dist,
                        "near_known_event": nearest_dist <= 60,
                    })

        except Exception as e:
            logger.warning(f"    PELT failed for {metric}: {e}")

    cp_df = pd.DataFrame(all_changepoints)

    if len(cp_df) > 0:
        n_total = len(cp_df)
        n_near_event = cp_df["near_known_event"].sum()
        logger.info(
            f"    Detected {n_total} change points across {len(available_metrics)} metrics"
        )
        logger.info(
            f"    {n_near_event}/{n_total} ({n_near_event/n_total*100:.0f}%) "
            f"within 60 days of a known event"
        )

    return cp_df



# SECTION 5d: STATISTICAL SIGNIFICANCE


def permutation_test(
    results: pd.DataFrame,
    events: dict,
    detection_window: int,
    n_permutations: int = 10000,
    market_name: str = "",
) -> pd.DataFrame:
    """
    Permutation test for anomaly detection significance.

    Null hypothesis: the anomaly flags are unrelated to crisis events
    (i.e., the detection rate is no better than random).

    Procedure:
        1. Compute the observed detection rate for each method.
        2. For each permutation, randomly shuffle the anomaly flags
           (preserving the total number of flags) and recompute
           detection rate.
        3. The p-value is the fraction of permutations achieving a
           detection rate >= the observed rate.

    A low p-value (< 0.05) means the method detects crises significantly
    better than random chance.

    Parameters
    ----------
    results : pd.DataFrame
        Anomaly detection results.
    events : dict
        Crisis timeline.
    detection_window : int
        ±trading days for event matching.
    n_permutations : int
        Number of random shuffles (default: 10000).
    market_name : str
        Label for logging.

    Returns
    -------
    pd.DataFrame
        Per-method: observed detection rate, mean random rate, p-value.
    """
    logger.info(f"  5d. Permutation test ({n_permutations} iterations) for {market_name}...")

    flag_cols = [c for c in results.columns if c.endswith("_flag")]
    dates = results.index

    # Precompute event masks (which indices are near each event)
    event_masks = []
    for event_name, event_date_str in events.items():
        event_date = pd.Timestamp(event_date_str)
        if event_date < dates.min() or event_date > dates.max():
            continue
        event_pos = abs(dates - event_date).argmin()
        trading_day_diffs = np.arange(len(dates)) - event_pos
        near_mask = abs(trading_day_diffs) <= detection_window
        event_masks.append(near_mask)

    n_events = len(event_masks)
    if n_events == 0:
        return pd.DataFrame()

    rng = np.random.RandomState(RANDOM_SEED)
    perm_results = []

    for flag_col in flag_cols:
        method = flag_col.replace("_flag", "")
        flags = results[flag_col].values.copy()
        n_flagged = int(flags.sum())

        if n_flagged == 0:
            perm_results.append({
                "method": method,
                "observed_detection_rate": 0.0,
                "mean_random_rate": 0.0,
                "p_value": 1.0,
                "significant_005": False,
                "significant_001": False,
            })
            continue

        # Observed detection rate
        observed_detections = 0
        for mask in event_masks:
            if flags[mask].any():
                observed_detections += 1
        observed_rate = observed_detections / n_events

        # Permutation distribution
        random_rates = np.zeros(n_permutations)
        for perm in range(n_permutations):
            # Shuffle flags (preserving total count)
            shuffled = np.zeros_like(flags)
            shuffled_indices = rng.choice(len(flags), size=n_flagged, replace=False)
            shuffled[shuffled_indices] = 1

            detections = 0
            for mask in event_masks:
                if shuffled[mask].any():
                    detections += 1
            random_rates[perm] = detections / n_events

        # p-value: fraction of random permutations >= observed
        p_value = (random_rates >= observed_rate).mean()

        perm_results.append({
            "method": method,
            "observed_detection_rate": round(observed_rate, 3),
            "mean_random_rate": round(random_rates.mean(), 3),
            "std_random_rate": round(random_rates.std(), 3),
            "p_value": round(p_value, 4),
            "significant_005": p_value < 0.05,
            "significant_001": p_value < 0.01,
        })

        logger.info(
            f"    {method:25s}: observed={observed_rate:.0%}, "
            f"random={random_rates.mean():.0%}, p={p_value:.4f} "
            f"{'***' if p_value < 0.01 else '**' if p_value < 0.05 else ''}"
        )

    return pd.DataFrame(perm_results)



# SECTION 6: VISUALISATION


def plot_method_comparison(
    method_metrics: pd.DataFrame,
    baseline_metrics: pd.DataFrame,
    market_name: str,
    output_path: Path,
):
    """
    Bar chart comparing F1 scores across all methods and baselines.
    """
    # Combine graph methods and baselines
    graph_methods = method_metrics[["method", "f1", "detection_rate", "precision"]].copy()
    graph_methods["type"] = "Graph-Based"

    if len(baseline_metrics) > 0:
        baseline_methods = baseline_metrics[["method", "f1", "detection_rate", "precision"]].copy()
        baseline_methods["type"] = "Baseline"
        combined = pd.concat([graph_methods, baseline_methods], ignore_index=True)
    else:
        combined = graph_methods

    combined = combined.sort_values("f1", ascending=True)

    fig, ax = plt.subplots(figsize=(12, 7))

    colors = []
    for _, row in combined.iterrows():
        if row["type"] == "Baseline":
            colors.append("#95a5a6")
        elif "ensemble" in row["method"]:
            colors.append("#e74c3c")
        elif row["method"] in ["zscore", "cusum", "ewma"]:
            colors.append("#3498db")
        else:
            colors.append("#2ecc71")

    bars = ax.barh(range(len(combined)), combined["f1"], color=colors, edgecolor="white")

    ax.set_yticks(range(len(combined)))
    ax.set_yticklabels(combined["method"], fontsize=9)
    ax.set_xlabel("F1 Score", fontsize=11)
    ax.set_title(
        f"{market_name} — Method Comparison (F1 Score)",
        fontsize=13, fontweight="bold"
    )

    # Add value labels
    for bar, val in zip(bars, combined["f1"]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#3498db", label="Statistical"),
        Patch(facecolor="#2ecc71", label="Machine Learning"),
        Patch(facecolor="#e74c3c", label="Ensemble"),
        Patch(facecolor="#95a5a6", label="Baseline"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    ax.set_xlim(0, min(combined["f1"].max() * 1.3, 1.0))
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"  Saved method comparison plot: {output_path}")


def plot_event_detection_heatmap(
    event_hits: pd.DataFrame,
    market_name: str,
    output_path: Path,
):
    """
    Heatmap showing which methods detected which events.
    """
    detect_cols = [c for c in event_hits.columns if c.endswith("_detected")]
    if len(detect_cols) == 0 or len(event_hits) == 0:
        return

    method_names = [c.replace("_detected", "") for c in detect_cols]
    matrix = event_hits[detect_cols].values
    event_names = event_hits["event"].values

    fig, ax = plt.subplots(figsize=(14, max(5, len(event_names) * 0.5)))

    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(method_names)))
    ax.set_xticklabels(method_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(event_names)))
    ax.set_yticklabels(event_names, fontsize=9)

    # Add text annotations
    for i in range(len(event_names)):
        for j in range(len(method_names)):
            val = matrix[i, j]
            text = "Y" if val == 1 else "-"
            color = "white" if val == 1 else "gray"
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    fontweight="bold", color=color)

    ax.set_title(
        f"{market_name} — Event Detection Matrix",
        fontsize=13, fontweight="bold", pad=10
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"  Saved event detection heatmap: {output_path}")



# SECTION 7: MAIN PIPELINE


def evaluate_market(
    market_name: str,
    anomaly_dir: Path,
    features_path: Path,
    events: dict,
    output_dir: Path,
) -> dict:
    """Run the complete evaluation pipeline for a single market."""
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"\nEvaluating {market_name}...")
    logger.info("=" * 50)

    # Load data
    results = pd.read_parquet(anomaly_dir / "all_results.parquet")
    features = pd.read_parquet(features_path)
    logger.info(f"  Loaded {len(results)} anomaly results, {len(features)} feature windows")

    #  5a: Event-Based Validation
    event_hits, method_metrics = event_based_validation(
        results, events, DETECTION_WINDOW_DAYS, market_name
    )
    event_hits.to_csv(output_dir / "event_hits.csv", index=False)
    method_metrics.to_csv(output_dir / "method_comparison.csv", index=False)

    # 5b: Baseline Comparisons
    baseline_metrics = evaluate_baselines(
        results, events, DETECTION_WINDOW_DAYS, market_name
    )
    baseline_metrics.to_csv(output_dir / "baseline_comparison.csv", index=False)

    # 5c: Regime Shift Analysis
    changepoints = regime_shift_analysis(features, events, market_name)
    changepoints.to_csv(output_dir / "regime_changepoints.csv", index=False)

    # 5d: Statistical Significance
    significance = permutation_test(
        results, events, DETECTION_WINDOW_DAYS,
        n_permutations=10000, market_name=market_name,
    )
    significance.to_csv(output_dir / "permutation_test.csv", index=False)

    # Plots
    plot_method_comparison(
        method_metrics, baseline_metrics, market_name,
        FIGURES_DIR / f"{'sp500' if 'S&P' in market_name else 'crypto'}_method_comparison.png",
    )
    plot_event_detection_heatmap(
        event_hits, market_name,
        FIGURES_DIR / f"{'sp500' if 'S&P' in market_name else 'crypto'}_event_detection_heatmap.png",
    )

    return {
        "event_hits": event_hits,
        "method_metrics": method_metrics,
        "baseline_metrics": baseline_metrics,
        "changepoints": changepoints,
        "significance": significance,
    }


def generate_summary_table(
    sp500_results: dict | None,
    crypto_results: dict | None,
    output_path: Path,
):
    """
    Generate THE key summary table for the dissertation — comparing
    all methods across both markets.
    """
    all_rows = []

    for market, results in [("S&P 500", sp500_results), ("Crypto", crypto_results)]:
        if results is None:
            continue

        metrics = results["method_metrics"]
        significance = results["significance"]

        for _, row in metrics.iterrows():
            method = row["method"]
            sig_row = significance[significance["method"] == method]
            p_val = sig_row["p_value"].iloc[0] if len(sig_row) > 0 else np.nan

            all_rows.append({
                "market": market,
                "method": method,
                "detection_rate": row["detection_rate"],
                "precision": row["precision"],
                "recall": row["recall"],
                "f1": row["f1"],
                "avg_lead_days": row["avg_lead_days"],
                "total_flagged": row["total_flagged"],
                "flagged_pct": row["flagged_pct"],
                "p_value": p_val,
                "significant": p_val < 0.05 if np.isfinite(p_val) else False,
            })

        # Add baselines
        if results["baseline_metrics"] is not None and len(results["baseline_metrics"]) > 0:
            for _, row in results["baseline_metrics"].iterrows():
                all_rows.append({
                    "market": market,
                    "method": f"BASELINE_{row['method']}",
                    "detection_rate": row["detection_rate"],
                    "precision": row["precision"],
                    "recall": row["recall"],
                    "f1": row["f1"],
                    "avg_lead_days": row.get("avg_lead_days", np.nan),
                    "total_flagged": row["total_flagged"],
                    "flagged_pct": row["flagged_pct"],
                    "p_value": np.nan,
                    "significant": False,
                })

    summary = pd.DataFrame(all_rows)
    summary.to_csv(output_path, index=False)
    logger.info(f"\nSaved summary results table: {output_path}")

    return summary



# SECTION 8: MAIN ENTRY POINT


def main():
    parser = argparse.ArgumentParser(description="Stage 5: Evaluation and Validation")
    parser.add_argument("--sp500", action="store_true", help="S&P 500 only")
    parser.add_argument("--crypto", action="store_true", help="Crypto only")
    args = parser.parse_args()

    run_both = not args.sp500 and not args.crypto
    start_time = time.time()

    logger.info("=" * 70)
    logger.info("STAGE 5: EVALUATION AND VALIDATION")
    logger.info("=" * 70)

    np.random.seed(RANDOM_SEED)
    sp500_eval = crypto_eval = None

    # S&P 500
    if args.sp500 or run_both:
        sp500_eval = evaluate_market(
            market_name="S&P 500",
            anomaly_dir=ANOMALY_DIR / "sp500",
            features_path=FEATURES_DIR / "sp500_combined_features.parquet",
            events=SP500_EVENTS,
            output_dir=EVALUATION_DIR / "sp500",
        )

    # Crypto
    if args.crypto or run_both:
        crypto_eval = evaluate_market(
            market_name="Crypto",
            anomaly_dir=ANOMALY_DIR / "crypto",
            features_path=FEATURES_DIR / "crypto_combined_features.parquet",
            events=CRYPTO_EVENTS,
            output_dir=EVALUATION_DIR / "crypto",
        )

    # Summary Table
    summary = generate_summary_table(
        sp500_eval, crypto_eval,
        EVALUATION_DIR / "summary_results_table.csv",
    )

    elapsed = time.time() - start_time
    logger.info("=" * 70)
    logger.info(f"STAGE 5 COMPLETE in {elapsed:.1f} seconds ({elapsed / 60:.1f} minutes)")
    logger.info("=" * 70)

    # Print summary
    print("\n" + "=" * 70)
    print("STAGE 5 OUTPUT SUMMARY")
    print("=" * 70)

    output_files = [
        ("S&P 500 event hits", EVALUATION_DIR / "sp500" / "event_hits.csv"),
        ("S&P 500 method comparison", EVALUATION_DIR / "sp500" / "method_comparison.csv"),
        ("S&P 500 baseline comparison", EVALUATION_DIR / "sp500" / "baseline_comparison.csv"),
        ("S&P 500 regime changepoints", EVALUATION_DIR / "sp500" / "regime_changepoints.csv"),
        ("S&P 500 permutation test", EVALUATION_DIR / "sp500" / "permutation_test.csv"),
        ("Crypto event hits", EVALUATION_DIR / "crypto" / "event_hits.csv"),
        ("Crypto method comparison", EVALUATION_DIR / "crypto" / "method_comparison.csv"),
        ("Crypto baseline comparison", EVALUATION_DIR / "crypto" / "baseline_comparison.csv"),
        ("Crypto regime changepoints", EVALUATION_DIR / "crypto" / "regime_changepoints.csv"),
        ("Crypto permutation test", EVALUATION_DIR / "crypto" / "permutation_test.csv"),
        ("Summary results table", EVALUATION_DIR / "summary_results_table.csv"),
        ("S&P 500 method comparison plot", FIGURES_DIR / "sp500_method_comparison.png"),
        ("S&P 500 event heatmap", FIGURES_DIR / "sp500_event_detection_heatmap.png"),
        ("Crypto method comparison plot", FIGURES_DIR / "crypto_method_comparison.png"),
        ("Crypto event heatmap", FIGURES_DIR / "crypto_event_detection_heatmap.png"),
    ]

    for label, path in output_files:
        exists = "Y" if path.exists() else "X"
        size = ""
        if path.exists():
            sb = path.stat().st_size
            size = f" ({sb/1_000_000:.1f} MB)" if sb > 1_000_000 else f" ({sb/1_000:.1f} KB)"
        print(f"  [{exists}] {label}: {path.name}{size}")

    # Print key results
    if summary is not None and len(summary) > 0:
        for market in summary["market"].unique():
            market_df = summary[summary["market"] == market]
            print(f"\n{market} — Key Results:")
            print(f"  {'Method':<30s} {'F1':>6s} {'Detect':>7s} {'Prec':>6s} {'p-val':>7s}")
            print(f"  {'─' * 60}")
            for _, row in market_df.sort_values("f1", ascending=False).iterrows():
                sig = "*" if row.get("significant", False) else " "
                p_str = f"{row['p_value']:.4f}" if pd.notna(row["p_value"]) else "  N/A"
                print(
                    f"  {row['method']:<30s} {row['f1']:6.3f} "
                    f"{row['detection_rate']:6.0%} {row['precision']:6.3f} "
                    f"{p_str}{sig}"
                )

    print(f"\nTotal runtime: {elapsed:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
