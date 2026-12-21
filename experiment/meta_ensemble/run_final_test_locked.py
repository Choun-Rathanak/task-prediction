"""LOCKED One-Time Final Evaluation Gate for taco_test.csv.

HARD GUARDRAIL:
This script REFUSES to touch ``taco_test.csv`` until ALL three conditions are satisfied:
1. A full 5-fold Branch A OOF artifact exists in ``experiment/branch_a_transformer/outputs/``.
2. ``experiment/meta_ensemble/outputs/meta_ensemble_results.json`` confirms 5-fold Nested-CV
   Macro F1 strictly exceeds the Stage-3 reference (0.6940).
3. The user explicitly passes ``--unlock-one-time-test-eval`` on the command line.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
META_RESULTS = EXPERIMENT_ROOT / "meta_ensemble" / "outputs" / "meta_ensemble_results.json"
STAGE3_CV_REF = 0.693998


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--unlock-one-time-test-eval",
        action="store_true",
        help="Explicit lock release flag. Never set during CV development.",
    )
    args = ap.parse_args()

    if not META_RESULTS.exists():
        sys.exit("BLOCKED: Run experiment/meta_ensemble/run_meta_ensemble.py first.")

    meta = json.loads(META_RESULTS.read_text(encoding="utf-8"))
    has_branch_a = bool(meta.get("has_full_5fold_branch_a", False))
    best_cv = float(meta.get("best_cv_macro_f1", 0.0))

    print(f"Gate check -> has_full_5fold_branch_a={has_branch_a} | best_cv_macro_f1={best_cv:.5f} (ref={STAGE3_CV_REF:.5f})")
    if not has_branch_a:
        sys.exit("BLOCKED: Full 5-fold Branch A OOF artifact not yet integrated. taco_test.csv remains UNTOUCHED.")
    if best_cv <= STAGE3_CV_REF:
        sys.exit(f"BLOCKED: Nested-CV Macro F1 ({best_cv:.5f}) does not beat Stage-3 reference ({STAGE3_CV_REF:.5f}).")
    if not args.unlock_one_time_test_eval:
        sys.exit("BLOCKED: Pass --unlock-one-time-test-eval only when you are ready for the single final test evaluation.")

    print("ALL GATES CLEARED. Ready to wire 5-fold test inference & locked one-time evaluation.")


if __name__ == "__main__":
    main()
