"""
src/verify_stage3.py
====================
Verification script for Stage 3 outputs.

Checks:
    1. All expected output files exist (features + plots)
    2. Feature DataFrames have correct shape and no excessive NaN
    3. Key metrics behave as expected during known crises
    4. Feature value ranges are physically plausible
    5. Plots were generated successfully

Usage:
    python -m src.verify_stage3
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import FEATURES_DIR, FIGURES_DIR


def check(condition: bool, message: str, critical: bool = True) -> bool:
    symbol = "+" if condition else "X"
    status = "PASS" if condition else "FAIL"
    print(f"  [{symbol}] {status}: {message}")
    if not condition and critical:
        print(f"       -> Critical failure. Fix before proceeding to Stage 4.")
    return condition


def verify_market_features(
    market_name: str,
    features_path: Path,
    timeseries_plot: Path,
    corr_plot: Path,
    corr_csv: Path,
    has_gfc: bool = False,
) -> bool:
    print(f"\n{'─' * 50}")
    print(f"  {market_name} Feature Verification")
    print(f"{'─' * 50}")
    all_passed = True

    # File existence
    all_passed &= check(features_path.exists(), f"Feature file exists: {features_path.name}")
    all_passed &= check(timeseries_plot.exists(), f"Time series plot exists: {timeseries_plot.name}")
    all_passed &= check(corr_plot.exists(), f"Correlation matrix plot exists: {corr_plot.name}")
    all_passed &= check(corr_csv.exists(), f"Correlation matrix CSV exists: {corr_csv.name}")

    if not features_path.exists():
        return False

    # Load features
    df = pd.read_parquet(features_path)

    # Shape checks
    print(f"\n  Shape Checks:")
    all_passed &= check(
        len(df) >= 50,
        f"Sufficient windows: {len(df)}"
    )

    feature_cols = [c for c in df.columns if c not in
                    ["window_id", "start_date", "end_date"]]
    all_passed &= check(
        len(feature_cols) >= 25,
        f"Sufficient features extracted: {len(feature_cols)} (need >= 25)"
    )

    # NaN checks
    print(f"\n  Data Quality Checks:")
    nan_pct = df[feature_cols].isna().mean() * 100

    # Most features should have < 5% NaN
    low_nan_features = (nan_pct < 5).sum()
    all_passed &= check(
        low_nan_features >= len(feature_cols) * 0.8,
        f"Most features have <5% NaN: {low_nan_features}/{len(feature_cols)}"
    )

    # Report any high-NaN features
    high_nan = nan_pct[nan_pct > 10]
    if len(high_nan) > 0:
        for feat, pct in high_nan.items():
            print(f"       Note: {feat} has {pct:.1f}% NaN")

    # Value range checks
    print(f"\n  Value Range Checks:")

    # Mean correlation should be in [-1, 1]
    if "corr_mean_correlation" in df.columns:
        mc = df["corr_mean_correlation"].dropna()
        all_passed &= check(
            mc.min() >= -1 and mc.max() <= 1,
            f"Mean correlation in [-1,1]: [{mc.min():.3f}, {mc.max():.3f}]"
        )

    # Density should be in [0, 1]
    if "thresh_density" in df.columns:
        d = df["thresh_density"].dropna()
        all_passed &= check(
            d.min() >= 0 and d.max() <= 1,
            f"Threshold density in [0,1]: [{d.min():.4f}, {d.max():.4f}]"
        )

    # Modularity should be in [-0.5, 1]
    if "thresh_modularity" in df.columns:
        m = df["thresh_modularity"].dropna()
        all_passed &= check(
            m.min() >= -0.5 and m.max() <= 1.0,
            f"Modularity in [-0.5,1]: [{m.min():.3f}, {m.max():.3f}]"
        )

    # Clustering coefficient should be in [0, 1]
    if "thresh_clustering_coefficient" in df.columns:
        cc = df["thresh_clustering_coefficient"].dropna()
        all_passed &= check(
            cc.min() >= 0 and cc.max() <= 1,
            f"Clustering coefficient in [0,1]: [{cc.min():.3f}, {cc.max():.3f}]"
        )

    # MST normalised tree length should be positive
    if "mst_normalised_tree_length" in df.columns:
        ntl = df["mst_normalised_tree_length"].dropna()
        all_passed &= check(
            ntl.min() > 0 and ntl.max() <= 2.0,
            f"Normalised tree length in (0,2]: [{ntl.min():.3f}, {ntl.max():.3f}]"
        )

    # Survival ratio should be in [0, 1]
    if "mst_survival_ratio" in df.columns:
        sr = df["mst_survival_ratio"].dropna()
        all_passed &= check(
            sr.min() >= 0 and sr.max() <= 1,
            f"Survival ratio in [0,1]: [{sr.min():.3f}, {sr.max():.3f}]"
        )

    # Crisis behaviour checks
    print(f"\n  Crisis Behaviour Checks:")

    if has_gfc and "thresh_modularity" in df.columns:
        # During GFC, modularity should DROP (market becomes homogeneous)
        gfc_mask = (df.index >= "2008-09-01") & (df.index <= "2009-03-31")
        normal_mask = (df.index >= "2006-01-01") & (df.index <= "2007-06-30")

        if gfc_mask.any() and normal_mask.any():
            gfc_mod = df.loc[gfc_mask, "thresh_modularity"].mean()
            normal_mod = df.loc[normal_mask, "thresh_modularity"].mean()
            all_passed &= check(
                gfc_mod < normal_mod,
                f"Modularity drops during GFC: GFC={gfc_mod:.3f} vs Normal={normal_mod:.3f}"
            )

        # During GFC, density should RISE
        if "thresh_density" in df.columns:
            gfc_dens = df.loc[gfc_mask, "thresh_density"].mean()
            normal_dens = df.loc[normal_mask, "thresh_density"].mean()
            all_passed &= check(
                gfc_dens > normal_dens,
                f"Density rises during GFC: GFC={gfc_dens:.3f} vs Normal={normal_dens:.3f}"
            )

        # During GFC, normalised tree length should DECREASE
        if "mst_normalised_tree_length" in df.columns:
            gfc_ntl = df.loc[gfc_mask, "mst_normalised_tree_length"].mean()
            normal_ntl = df.loc[normal_mask, "mst_normalised_tree_length"].mean()
            all_passed &= check(
                gfc_ntl < normal_ntl,
                f"Tree length shrinks during GFC: GFC={gfc_ntl:.3f} vs Normal={normal_ntl:.3f}"
            )

    # Feature variability check
    print(f"\n  Feature Variability:")
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns
    low_variance = []
    for col in numeric_cols:
        cv = df[col].std() / (abs(df[col].mean()) + 1e-10)
        if cv < 0.01:
            low_variance.append(col)

   # These columns are structural constants (always ~same value by design),
    # not anomaly features. They are excluded in Stage 4.
    expected_constants = {"mst_degree_mean", "mst_n_nodes", "mst_n_edges",
                          "thresh_n_nodes", "corr_n_assets"}
    unexpected_low_var = [f for f in low_variance if f not in expected_constants]
    all_passed &= check(
        len(unexpected_low_var) == 0,
        f"Features with meaningful variance: {len(numeric_cols) - len(low_variance)}/{len(numeric_cols)} "
        f"({len(low_variance)} constant metadata columns excluded as expected)"
    )
    if low_variance:
        print(f"       Low-variance features: {low_variance}")

    # Summary
    print(f"\n  Summary:")
    print(f"    Total features: {len(feature_cols)}")
    print(f"    Windows: {len(df)}")
    print(f"    Date range: {df.index.min().date()} to {df.index.max().date()}")
    print(f"    Avg NaN per feature: {nan_pct.mean():.1f}%")

    return all_passed


def main():
    print("=" * 70)
    print("STAGE 3 VERIFICATION")
    print("=" * 70)
    all_passed = True

    # S&P 500
    all_passed &= verify_market_features(
        market_name="S&P 500",
        features_path=FEATURES_DIR / "sp500_combined_features.parquet",
        timeseries_plot=FIGURES_DIR / "sp500_metric_timeseries.png",
        corr_plot=FIGURES_DIR / "sp500_feature_correlations.png",
        corr_csv=FIGURES_DIR / "sp500_feature_correlations.csv",
        has_gfc=True,
    )

    # ── Crypto ──
    all_passed &= verify_market_features(
        market_name="Cryptocurrency",
        features_path=FEATURES_DIR / "crypto_combined_features.parquet",
        timeseries_plot=FIGURES_DIR / "crypto_metric_timeseries.png",
        corr_plot=FIGURES_DIR / "crypto_feature_correlations.png",
        corr_csv=FIGURES_DIR / "crypto_feature_correlations.csv",
        has_gfc=False,
    )

    # Final Verdict
    print("\n" + "=" * 70)
    if all_passed:
        print("ALL CHECKS PASSED — Stage 3 features are ready for Stage 4.")
        print("You can proceed to anomaly detection.")
    else:
        print("SOME CHECKS FAILED — Review the failures above before proceeding.")
    print("=" * 70)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
