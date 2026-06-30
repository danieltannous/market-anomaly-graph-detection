"""
src/verify_stage2.py
====================
Verification script for Stage 2 outputs.

Run this AFTER stage2_network_construction.py to confirm all networks
were constructed correctly and are ready for Stage 3 (Feature Extraction).

Checks performed:
    1. All expected output files exist
    2. MST properties: correct number of edges (N-1), connected, acyclic
    3. Threshold network properties: reasonable density variation
    4. Correlation summaries: values in expected ranges
    5. Window coverage: no large gaps in the time series
    6. Crisis period check: mean correlation spikes during known crises
    7. Cross-market consistency: both markets have valid outputs

Usage:
    python -m src.verify_stage2
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    NETWORKS_DIR, PROCESSED_DIR,
    SP500_WINDOW_SIZE, CRYPTO_WINDOW_SIZE,
    WINDOW_STEP, CORRELATION_THRESHOLD,
)


def check(condition: bool, message: str, critical: bool = True) -> bool:
    """Print a check result."""
    symbol = "+" if condition else "X"
    status = "PASS" if condition else "FAIL"
    print(f"  [{symbol}] {status}: {message}")
    if not condition and critical:
        print(f"       -> Critical failure. Fix before proceeding to Stage 3.")
    return condition


def verify_market_networks(market_name: str, network_dir: Path, window_size: int) -> bool:
    """Run all verification checks for a single market's network outputs."""
    print(f"\n{'─' * 50}")
    print(f"  {market_name} Network Verification")
    print(f"{'─' * 50}")
    all_passed = True

    # File existence
    required_files = [
        "mst_edges.parquet",
        "threshold_edges.parquet",
        "correlation_summaries.parquet",
        "construction_log.csv",
    ]
    for fname in required_files:
        path = network_dir / fname
        all_passed &= check(path.exists(), f"{fname} exists")

    if not all([( network_dir / f).exists() for f in required_files]):
        print(f"  [X] Cannot proceed with {market_name} checks — files missing.")
        return False

    # Load data
    mst_edges = pd.read_parquet(network_dir / "mst_edges.parquet")
    thresh_edges = pd.read_parquet(network_dir / "threshold_edges.parquet")
    corr_summaries = pd.read_parquet(network_dir / "correlation_summaries.parquet")
    construction_log = pd.read_csv(network_dir / "construction_log.csv")

    n_windows = len(construction_log)

    # Window count
    all_passed &= check(
        n_windows >= 50,
        f"Sufficient windows constructed: {n_windows} (need >= 50)"
    )

    # MST edge count per window
    # MST should have exactly N-1 edges for N nodes
    print(f"\n  MST Checks:")
    mst_per_window = mst_edges.groupby("window_id").size()
    expected_edges = construction_log.set_index("window_id")["mst_n_edges"]

    # Check a sample window: reconstruct MST and verify properties
    sample_wid = construction_log["window_id"].iloc[n_windows // 2]
    sample_mst_edges = mst_edges[mst_edges["window_id"] == sample_wid]
    sample_n_nodes = construction_log[
        construction_log["window_id"] == sample_wid
    ]["mst_n_nodes"].iloc[0]

    all_passed &= check(
        len(sample_mst_edges) == sample_n_nodes - 1,
        f"Sample MST has N-1 edges: {len(sample_mst_edges)} edges for "
        f"{sample_n_nodes} nodes"
    )

    # Reconstruct and verify it's a tree (connected + acyclic)
    G_sample = nx.Graph()
    for _, row in sample_mst_edges.iterrows():
        G_sample.add_edge(row["source"], row["target"], weight=row["weight"])

    all_passed &= check(
        nx.is_connected(G_sample),
        f"Sample MST is connected"
    )
    all_passed &= check(
        nx.is_tree(G_sample),
        f"Sample MST is a tree (connected + acyclic)"
    )

    # MST edge weights should be positive (distances)
    all_passed &= check(
        (mst_edges["weight"] > 0).all(),
        "All MST edge weights are positive (valid distances)"
    )
    all_passed &= check(
        (mst_edges["weight"] <= 2.0 + 1e-6).all(),
        f"All MST edge weights <= 2.0 (max Mantegna distance)"
    )

    # Threshold network checks
    print(f"\n  Threshold Network Checks:")
    thresh_per_window = thresh_edges.groupby("window_id").size()

    all_passed &= check(
        len(thresh_per_window) > 0,
        f"Threshold networks have edges in at least some windows"
    )

    # Density should vary across windows (key signal for anomaly detection)
    densities = construction_log["threshold_density"]
    density_range = densities.max() - densities.min()
    all_passed &= check(
        density_range > 0.01,
        f"Threshold density varies across windows: "
        f"range = {density_range:.4f} (min={densities.min():.4f}, max={densities.max():.4f})"
    )

    # Correlation values should be in valid range
    if len(thresh_edges) > 0:
        all_passed &= check(
            (thresh_edges["correlation"].abs() > CORRELATION_THRESHOLD - 0.001).all(),
            f"All threshold edges exceed correlation threshold ({CORRELATION_THRESHOLD})"
        )

    # Correlation summary checks
    print(f"\n  Correlation Summary Checks:")
    all_passed &= check(
        len(corr_summaries) == n_windows,
        f"One correlation summary per window: {len(corr_summaries)} == {n_windows}"
    )

    mean_corrs = corr_summaries["mean_correlation"]
    all_passed &= check(
        mean_corrs.notna().all(),
        "No NaN values in mean correlations"
    )
    all_passed &= check(
        (-1.0 <= mean_corrs.min()) and (mean_corrs.max() <= 1.0),
        f"Mean correlations in valid range: [{mean_corrs.min():.3f}, {mean_corrs.max():.3f}]"
    )

    # Largest eigenvalue should be positive and vary
    largest_eig = corr_summaries["largest_eigenvalue"]
    n_valid_eig = largest_eig.notna().sum()
    n_positive_eig = (largest_eig > 0).sum()
    all_passed &= check(
        n_positive_eig == n_valid_eig,
        f"All valid largest eigenvalues positive: {n_positive_eig}/{n_valid_eig} "
        f"({largest_eig.isna().sum()} NaN, min = {largest_eig.min():.2f})"
    )

    # Time coverage check
    print(f"\n  Time Coverage Checks:")
    dates = pd.to_datetime(construction_log["center_date"])
    date_gaps = dates.diff().dt.days.dropna()
    max_gap = date_gaps.max()
    all_passed &= check(
        max_gap <= 15,
        f"No large time gaps between windows: max gap = {max_gap} days (limit: 15)"
    )

    first_date = dates.iloc[0]
    last_date = dates.iloc[-1]
    print(f"  Date coverage: {first_date.date()} to {last_date.date()}")

    # Crisis period sanity check
    print(f"\n  Crisis Period Sanity Check:")
    corr_with_dates = corr_summaries.copy()
    corr_with_dates["center_date"] = pd.to_datetime(corr_with_dates["center_date"])

    # Check if GFC period (2008-09 to 2009-03) shows elevated correlations
    # Only applicable for S&P 500 (crypto data starts 2018)
    if first_date.year <= 2008:
        gfc_mask = (
            (corr_with_dates["center_date"] >= "2008-09-01") &
            (corr_with_dates["center_date"] <= "2009-03-31")
        )
        normal_mask = (
            (corr_with_dates["center_date"] >= "2006-01-01") &
            (corr_with_dates["center_date"] <= "2007-06-30")
        )

        if gfc_mask.any() and normal_mask.any():
            gfc_mean = corr_with_dates.loc[gfc_mask, "mean_correlation"].mean()
            normal_mean = corr_with_dates.loc[normal_mask, "mean_correlation"].mean()
            all_passed &= check(
                gfc_mean > normal_mean,
                f"GFC period shows higher correlation than normal: "
                f"GFC={gfc_mean:.3f} vs Normal={normal_mean:.3f}"
            )
    else:
        # For crypto, check COVID period
        covid_mask = (
            (corr_with_dates["center_date"] >= "2020-03-01") &
            (corr_with_dates["center_date"] <= "2020-06-30")
        )
        pre_covid_mask = (
            (corr_with_dates["center_date"] >= "2019-06-01") &
            (corr_with_dates["center_date"] <= "2019-12-31")
        )

        if covid_mask.any() and pre_covid_mask.any():
            covid_mean = corr_with_dates.loc[covid_mask, "mean_correlation"].mean()
            pre_covid_mean = corr_with_dates.loc[pre_covid_mask, "mean_correlation"].mean()
            all_passed &= check(
                covid_mean > pre_covid_mean,
                f"COVID period shows higher correlation: "
                f"COVID={covid_mean:.3f} vs Pre-COVID={pre_covid_mean:.3f}"
            )

    # Summary statistics
    print(f"\n  Summary Statistics:")
    print(f"    Windows: {n_windows}")
    print(f"    MST edges (total): {len(mst_edges):,}")
    print(f"    Threshold edges (total): {len(thresh_edges):,}")
    print(f"    Mean correlation: {mean_corrs.mean():.3f} (std={mean_corrs.std():.3f})")
    print(f"    Largest eigenvalue: {largest_eig.mean():.2f} (std={largest_eig.std():.2f})")
    print(f"    Threshold density: {densities.mean():.4f} (std={densities.std():.4f})")
    print(f"    Avg computation time: {construction_log['computation_time_s'].mean():.3f}s per window")

    return all_passed


def main():
    print("=" * 70)
    print("STAGE 2 VERIFICATION")
    print("=" * 70)
    all_passed = True

    # S&P 500
    sp500_dir = NETWORKS_DIR / "sp500"
    if sp500_dir.exists():
        all_passed &= verify_market_networks(
            "S&P 500", sp500_dir, SP500_WINDOW_SIZE
        )
    else:
        print(f"\n  [X] S&P 500 network directory not found: {sp500_dir}")
        all_passed = False

    # Crypto
    crypto_dir = NETWORKS_DIR / "crypto"
    if crypto_dir.exists():
        all_passed &= verify_market_networks(
            "Cryptocurrency", crypto_dir, CRYPTO_WINDOW_SIZE
        )
    else:
        print(f"\n  [X] Crypto network directory not found: {crypto_dir}")
        all_passed = False

    # Final Verdict
    print("\n" + "=" * 70)
    if all_passed:
        print("ALL CHECKS PASSED — Stage 2 networks are ready for Stage 3.")
        print("You can proceed to feature extraction.")
    else:
        print("SOME CHECKS FAILED — Review the failures above before proceeding.")
    print("=" * 70)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
