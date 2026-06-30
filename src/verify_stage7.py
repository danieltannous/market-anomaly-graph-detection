"""
src/verify_stage7.py
====================
Verification script for Stage 7 outputs.

Checks that all 21 figures exist and have reasonable file sizes.

Usage:
    python -m src.verify_stage7
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import FIGURES_DIR


def check(condition: bool, message: str, critical: bool = True) -> bool:
    symbol = "+" if condition else "X"
    status = "PASS" if condition else "FAIL"
    print(f"  [{symbol}] {status}: {message}")
    if not condition and critical:
        print(f"       -> Fix before dissertation submission.")
    return condition


def main():
    print("=" * 70)
    print("STAGE 7 VERIFICATION — COMPLETE FIGURE SET")
    print("=" * 70)
    all_passed = True

    # All figures that should exist for the dissertation
    figures = {
        # Stage 7 (new)
        "pipeline_diagram.png": "Pipeline diagram",
        "mst_normal_vs_crisis.png": "MST normal vs crisis",
        "correlation_heatmap_comparison.png": "Correlation heatmaps",
        "anomaly_scores_overlay.png": "Anomaly scores overlay",
        "cross_market_covid_comparison.png": "Cross-market COVID",
        "eigenvalue_distribution.png": "Eigenvalue distribution",
        "lead_time_analysis.png": "Lead time analysis",
        # Stage 3
        "sp500_metric_timeseries.png": "S&P metric time series",
        "crypto_metric_timeseries.png": "Crypto metric time series",
        "sp500_feature_correlations.png": "S&P feature correlations",
        "crypto_feature_correlations.png": "Crypto feature correlations",
        # Stage 5
        "sp500_method_comparison.png": "S&P method comparison",
        "sp500_event_detection_heatmap.png": "S&P event heatmap",
        "crypto_method_comparison.png": "Crypto method comparison",
        "crypto_event_detection_heatmap.png": "Crypto event heatmap",
        # Stage 6
        "sp500_contamination_sensitivity.png": "S&P contamination sensitivity",
        "sp500_detection_window_sensitivity.png": "S&P window sensitivity",
        "sp500_feature_set_ablation.png": "S&P feature ablation",
        "crypto_contamination_sensitivity.png": "Crypto contamination sensitivity",
        "crypto_detection_window_sensitivity.png": "Crypto window sensitivity",
        "crypto_feature_set_ablation.png": "Crypto feature ablation",
    }

    print(f"\n  Checking {len(figures)} dissertation figures:")

    existing = 0
    total_size = 0

    # Group by source
    groups = {
        "Stage 7 (new figures)": [
            "pipeline_diagram.png", "mst_normal_vs_crisis.png",
            "correlation_heatmap_comparison.png", "anomaly_scores_overlay.png",
            "cross_market_covid_comparison.png", "eigenvalue_distribution.png",
            "lead_time_analysis.png",
        ],
        "Stage 3 (metric time series & correlations)": [
            "sp500_metric_timeseries.png", "crypto_metric_timeseries.png",
            "sp500_feature_correlations.png", "crypto_feature_correlations.png",
        ],
        "Stage 5 (evaluation)": [
            "sp500_method_comparison.png", "sp500_event_detection_heatmap.png",
            "crypto_method_comparison.png", "crypto_event_detection_heatmap.png",
        ],
        "Stage 6 (robustness)": [
            "sp500_contamination_sensitivity.png", "sp500_detection_window_sensitivity.png",
            "sp500_feature_set_ablation.png", "crypto_contamination_sensitivity.png",
            "crypto_detection_window_sensitivity.png", "crypto_feature_set_ablation.png",
        ],
    }

    for group_name, filenames in groups.items():
        print(f"\n  {group_name}:")
        for filename in filenames:
            path = FIGURES_DIR / filename
            description = figures[filename]
            exists = path.exists()

            if exists:
                size_kb = path.stat().st_size / 1000
                total_size += path.stat().st_size
                existing += 1
                all_passed &= check(True, f"{description}: {filename} ({size_kb:.0f} KB)")

                # Check file isn't suspiciously small (likely empty/corrupt)
                if size_kb < 5:
                    all_passed &= check(False, f"  WARNING: {filename} is very small ({size_kb:.1f} KB)")
            else:
                all_passed &= check(False, f"{description}: {filename} MISSING")

    # Summary
    print(f"\n  Summary:")
    print(f"    Figures found: {existing}/{len(figures)}")
    print(f"    Total size: {total_size / 1_000_000:.1f} MB")
    print(f"    Average size: {total_size / max(existing, 1) / 1000:.0f} KB")

    print("\n" + "=" * 70)
    if all_passed:
        print("ALL CHECKS PASSED — Complete figure set ready.")
        print("All 7 stages of the computational pipeline are complete.")
    else:
        print("SOME CHECKS FAILED — Review missing figures above.")
    print("=" * 70)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
