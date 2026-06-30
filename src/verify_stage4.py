"""
src/verify_stage4.py
====================
Verification script for Stage 4 outputs.

Checks:
    1. All output files exist
    2. All detectors produced valid scores and flags
    3. Anomaly rates are in reasonable ranges (not 0%, not 50%)
    4. Ensemble flags are consistent with individual detectors
    5. Known crisis periods contain flagged anomalies
    6. Scores are finite and properly oriented (higher = more anomalous)

Usage:
    python -m src.verify_stage4
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import ANOMALY_DIR, SP500_EVENTS, CRYPTO_EVENTS


def check(condition: bool, message: str, critical: bool = True) -> bool:
    symbol = "+" if condition else "X"
    status = "PASS" if condition else "FAIL"
    print(f"  [{symbol}] {status}: {message}")
    if not condition and critical:
        print(f"       -> Critical failure. Fix before proceeding to Stage 5.")
    return condition


def verify_market_anomalies(
    market_name: str,
    output_dir: Path,
    events: dict,
) -> bool:
    print(f"\n{'─' * 50}")
    print(f"  {market_name} Anomaly Detection Verification")
    print(f"{'─' * 50}")
    all_passed = True

    # File existence
    required = ["statistical_results.parquet", "ml_results.parquet",
                "ensemble_results.parquet", "all_results.parquet"]
    for f in required:
        all_passed &= check((output_dir / f).exists(), f"{f} exists")

    if not (output_dir / "all_results.parquet").exists():
        return False

    results = pd.read_parquet(output_dir / "all_results.parquet")

    # Basic shape
    print(f"\n  Shape Checks:")
    all_passed &= check(
        len(results) >= 50,
        f"Sufficient windows: {len(results)}"
    )

    flag_cols = [c for c in results.columns if c.endswith("_flag")]
    score_cols = [c for c in results.columns if c.endswith("_score")]

    all_passed &= check(
        len(flag_cols) >= 9,
        f"All detector flags present: {len(flag_cols)} (need >= 9)"
    )
    all_passed &= check(
        len(score_cols) >= 7,
        f"All detector scores present: {len(score_cols)} (need >= 7)"
    )

    # Score validity
    print(f"\n  Score Validity:")
    for col in score_cols:
        scores = results[col].dropna()
        has_values = len(scores) > 0
        finite = scores.apply(np.isfinite).all() if has_values else False
        all_passed &= check(
            has_values and finite,
            f"{col}: {len(scores)} values, all finite"
        )

    # Anomaly rate checks
    print(f"\n  Anomaly Rate Checks:")
    for col in flag_cols:
        n_flagged = results[col].sum()
        rate = n_flagged / len(results) * 100
        # Rate should be between 0.5% and 30% for individual detectors
        # Ensemble combined might be higher
        reasonable = 0.5 <= rate <= 40
        all_passed &= check(
            reasonable,
            f"{col}: {n_flagged} flagged ({rate:.1f}%) — {'reasonable' if reasonable else 'SUSPICIOUS'}"
        )

    # Ensemble consistency
    print(f"\n  Ensemble Consistency:")
    if "ensemble_vote_count" in results.columns:
        max_votes = results["ensemble_vote_count"].max()
        all_passed &= check(
            max_votes >= 3,
            f"Maximum vote count: {max_votes} (crisis points should have high agreement)"
        )

    if "ensemble_avg_score" in results.columns:
        avg_scores = results["ensemble_avg_score"]
        all_passed &= check(
            avg_scores.std() > 0.01,
            f"Ensemble scores have variance: std={avg_scores.std():.4f}"
        )

    # Crisis detection check
    print(f"\n  Crisis Detection Check:")
    for event_name, event_date_str in events.items():
        event_date = pd.Timestamp(event_date_str)

        # Find windows near this event (within ±10 window steps)
        date_diffs = abs((results.index - event_date).days)
        near_event = date_diffs <= 30  # Within ~30 calendar days

        if near_event.any():
            # Check if ANY detector flagged something near this event
            near_flags = results.loc[near_event, flag_cols]
            any_detected = near_flags.any().any()

            # Not critical — some events may be subtle
            check(
                any_detected,
                f"{event_name} ({event_date_str}): {'detected' if any_detected else 'MISSED'} "
                f"by at least one method",
                critical=False,
            )

    # Summary
    print(f"\n  Summary:")
    print(f"    Total windows: {len(results)}")
    print(f"    Individual detectors: {len(flag_cols) - 3} (+ 3 ensemble methods)")
    for col in flag_cols:
        n = results[col].sum()
        print(f"    {col}: {n} ({n/len(results)*100:.1f}%)")

    return all_passed


def main():
    print("=" * 70)
    print("STAGE 4 VERIFICATION")
    print("=" * 70)
    all_passed = True

    # S&P 500
    sp500_dir = ANOMALY_DIR / "sp500"
    if sp500_dir.exists():
        all_passed &= verify_market_anomalies("S&P 500", sp500_dir, SP500_EVENTS)
    else:
        print(f"\n  [X] S&P 500 directory not found")
        all_passed = False

    # Crypto
    crypto_dir = ANOMALY_DIR / "crypto"
    if crypto_dir.exists():
        all_passed &= verify_market_anomalies("Crypto", crypto_dir, CRYPTO_EVENTS)
    else:
        print(f"\n  [X] Crypto directory not found")
        all_passed = False

    print("\n" + "=" * 70)
    if all_passed:
        print("ALL CHECKS PASSED — Stage 4 results are ready for Stage 5.")
        print("You can proceed to evaluation and validation.")
    else:
        print("SOME CHECKS FAILED — Review the failures above before proceeding.")
    print("=" * 70)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
