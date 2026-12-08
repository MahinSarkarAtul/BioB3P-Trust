#!/usr/bin/env python3
"""
BioB3P-Trust — permanent predictive-tuning closure v1.0

This stage is intentionally non-predictive. It does not fit, score, recalibrate,
reselect, or change the frozen BioB3P-Trust predictor.

It records:
  1) the official one-time protected 85+85 result;
  2) the single post-hoc threshold oracle as DIAGNOSTIC ONLY;
  3) a permanent prohibition on further predictive tuning for the current paper;
  4) that XAI/faithfulness is allowed only as interpretation/analysis and must not
     alter model, features, threshold, calibration, seeds, ensemble weights, or data.

Outputs
-------
locks/attempt5_predictive_tuning_closure_v1/
  ATTEMPT5_PREDICTIVE_TUNING_CLOSURE_LOCK_v1.0.json
audits/attempt5_predictive_tuning_closure_v1/
  ATTEMPT5_PREDICTIVE_TUNING_CLOSURE_AUDIT_v1.0.json
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path.home() / "BioB3P_Trust"

FINAL_LOCK = ROOT / (
    "locks/attempt5_final_preprotected_freeze_v1/"
    "ATTEMPT5_FINAL_PREPROTECTED_FREEZE_LOCK_v1.0.json"
)
METRICS = ROOT / (
    "results/attempt5_protected_85x85_once_v1/"
    "PROTECTED_85X85_METRICS.json"
)
PRED_AUDIT = ROOT / (
    "results/attempt5_protected_85x85_once_v1/"
    "PROTECTED_85X85_PREDICTION_AUDIT.json"
)
PRED_CSV = ROOT / (
    "results/attempt5_protected_85x85_once_v1/"
    "PROTECTED_85X85_FROZEN_PREDICTIONS.csv"
)
ORACLE_SUMMARY = ROOT / (
    "reports/attempt5_posthoc_protected_threshold_oracle_v1/"
    "POSTHOC_THRESHOLD_ORACLE_SUMMARY.json"
)
ORACLE_CURVE = ROOT / (
    "reports/attempt5_posthoc_protected_threshold_oracle_v1/"
    "POSTHOC_THRESHOLD_ORACLE_CURVE.csv"
)
ORACLE_CODE = ROOT / "code/139_attempt5_posthoc_protected_threshold_oracle_diagnostic_v1.py"

LOCK_DIR = ROOT / "locks/attempt5_predictive_tuning_closure_v1"
AUDIT_DIR = ROOT / "audits/attempt5_predictive_tuning_closure_v1"
OUT_LOCK = LOCK_DIR / "ATTEMPT5_PREDICTIVE_TUNING_CLOSURE_LOCK_v1.0.json"
OUT_AUDIT = AUDIT_DIR / "ATTEMPT5_PREDICTIVE_TUNING_CLOSURE_AUDIT_v1.0.json"

EXPECTED_FINAL_LOCK_SHA = "6f9fb27fd988cc5eb772e68a505589f41d09fcd367c73cd329a57cd74cf75051"
EXPECTED_PRED_SHA = "d9f0db67c890988e60ad908be9552eb45f3990ce8602319d5c6b7fd3a459aae2"
EXPECTED_THRESHOLD = 0.050780270248651505
EXPECTED_THRESHOLD_HEX = "0x1.9ffdf20000000p-5"
EXPECTED_MCC = 0.7778174593052023
EXPECTED_AUROC = 0.9516955017301038
EXPECTED_AUPRC = 0.9598458637081576
EXPECTED_ORACLE_THRESHOLD = 0.04614919126033775
EXPECTED_ORACLE_MCC = 0.800499
EXPECTED_ORACLE_CHANGED = 2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_payload_sha256(d: dict, self_field: str = "lock_payload_sha256") -> str:
    obj = dict(d)
    obj.pop(self_field, None)
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def require(cond: bool, msg: str):
    if not cond:
        raise RuntimeError(msg)


def close(a: float, b: float, tol: float = 1e-12) -> bool:
    return abs(float(a) - float(b)) <= tol


def main():
    for p in [FINAL_LOCK, METRICS, PRED_AUDIT, PRED_CSV, ORACLE_SUMMARY, ORACLE_CURVE, ORACLE_CODE]:
        require(p.is_file(), f"Missing required artifact: {p}")

    final_lock = json.loads(FINAL_LOCK.read_text())
    metrics = json.loads(METRICS.read_text())
    pred_audit = json.loads(PRED_AUDIT.read_text())
    oracle = json.loads(ORACLE_SUMMARY.read_text())

    # ---- Verify final frozen protected event --------------------------------
    require(final_lock["status"] == "FINAL_PREPROTECTED_FREEZE_LOCKED",
            "Final pre-protected lock status drift.")
    require(final_lock["lock_payload_sha256"] == EXPECTED_FINAL_LOCK_SHA,
            "Final pre-protected lock SHA drift.")
    require(canonical_payload_sha256(final_lock) == EXPECTED_FINAL_LOCK_SHA,
            "Final pre-protected lock self-hash failed.")

    require(metrics["status"] == "PASS", "Protected metrics status is not PASS.")
    require(metrics["scientific_decision"] == "PROTECTED_85X85_ONE_TIME_EVALUATION_COMPLETE",
            "Protected scientific decision drift.")
    require(metrics["n"] == 170 and metrics["positive"] == 85 and metrics["negative"] == 85,
            "Protected cohort counts drift.")
    require(metrics["decision_rules"]["no_protected_tuning"] is True,
            "Protected no-tuning rule missing.")
    require(metrics["decision_rules"]["no_post_result_model_change"] is True,
            "Protected no-post-result-change rule missing.")

    require(close(metrics["frozen_threshold"], EXPECTED_THRESHOLD),
            "Frozen threshold drift.")
    require(metrics["frozen_threshold_hex"] == EXPECTED_THRESHOLD_HEX,
            "Frozen threshold hex drift.")
    require(close(metrics["point_metrics"]["mcc"], EXPECTED_MCC),
            "Official protected MCC drift.")
    require(close(metrics["point_metrics"]["auroc"], EXPECTED_AUROC),
            "Official protected AUROC drift.")
    require(close(metrics["point_metrics"]["auprc"], EXPECTED_AUPRC),
            "Official protected AUPRC drift.")

    require(sha256_file(PRED_CSV) == EXPECTED_PRED_SHA,
            "Frozen protected prediction CSV SHA drift.")
    require(pred_audit["prediction_csv_sha256"] == EXPECTED_PRED_SHA,
            "Prediction audit does not bind expected prediction CSV.")
    require(pred_audit["protected_prediction_event"] == "ONE_TIME_FROZEN_EVENT",
            "Protected prediction event is not the one-time frozen event.")
    require(pred_audit["protected_tuning_performed"] is False,
            "Prediction audit indicates protected tuning.")
    require(pred_audit["post_result_model_change_allowed"] is False,
            "Prediction audit allows post-result model change.")

    # ---- Verify single post-hoc oracle diagnostic ---------------------------
    require(oracle["status"] == "PASS", "Post-hoc oracle status is not PASS.")
    require(
        oracle["scientific_status"] ==
        "POSTHOC_DIAGNOSTIC_ONLY_NOT_VALID_PROTECTED_TUNING",
        "Oracle diagnostic status drift."
    )
    official = oracle["official_frozen_result"]
    posthoc = oracle["posthoc_oracle_result"]
    delta = oracle["diagnostic_deltas"]

    require(close(official["threshold"], EXPECTED_THRESHOLD),
            "Oracle file's official threshold drift.")
    require(close(official["mcc"], EXPECTED_MCC),
            "Oracle file's official MCC drift.")
    require(close(posthoc["threshold"], EXPECTED_ORACLE_THRESHOLD),
            "Oracle threshold drift.")
    # Console rounded to 0.800499; allow exact stored value around this number.
    require(abs(float(posthoc["mcc"]) - EXPECTED_ORACLE_MCC) < 5e-7,
            "Oracle MCC drift.")
    require(int(delta["predictions_changed"]) == EXPECTED_ORACLE_CHANGED,
            "Oracle changed-predictions count drift.")

    # ---- Bind all relevant artifacts ----------------------------------------
    bound = {}
    for p in [FINAL_LOCK, METRICS, PRED_AUDIT, PRED_CSV,
              ORACLE_SUMMARY, ORACLE_CURVE, ORACLE_CODE]:
        bound[str(p.relative_to(ROOT))] = sha256_file(p)

    now = datetime.now(ZoneInfo("Asia/Dhaka")).isoformat()

    closure = {
        "stage": "attempt5_predictive_tuning_closure_v1",
        "version": "1.0.0",
        "status": "PREDICTIVE_TUNING_CLOSED_PERMANENTLY_FOR_CURRENT_PAPER",
        "created_local": now,
        "scientific_scope": (
            "BioB3P-Trust current manuscript using the released B3BPFN 85+85 "
            "protected benchmark."
        ),
        "official_protected_result": {
            "threshold": EXPECTED_THRESHOLD,
            "threshold_hex": EXPECTED_THRESHOLD_HEX,
            "mcc": metrics["point_metrics"]["mcc"],
            "auroc": metrics["point_metrics"]["auroc"],
            "auprc": metrics["point_metrics"]["auprc"],
            "balanced_accuracy": metrics["point_metrics"]["balanced_accuracy"],
            "sensitivity": metrics["point_metrics"]["sensitivity"],
            "specificity": metrics["point_metrics"]["specificity"],
            "precision": metrics["point_metrics"]["precision"],
            "f1": metrics["point_metrics"]["f1"],
            "tn": metrics["point_metrics"]["tn"],
            "fp": metrics["point_metrics"]["fp"],
            "fn": metrics["point_metrics"]["fn"],
            "tp": metrics["point_metrics"]["tp"],
            "prediction_csv_sha256": EXPECTED_PRED_SHA,
            "event": "ONE_TIME_FROZEN_EVENT",
        },
        "single_posthoc_threshold_diagnostic": {
            "status": "DIAGNOSTIC_ONLY_NOT_A_VALID_PROTECTED_RESULT",
            "threshold": posthoc["threshold"],
            "mcc": posthoc["mcc"],
            "mcc_delta_vs_official": delta["mcc_oracle_minus_frozen"],
            "predictions_changed": int(delta["predictions_changed"]),
            "may_replace_official_result": False,
            "may_update_deployment_threshold": False,
        },
        "permanently_forbidden_for_current_paper": [
            "protected-label-informed threshold tuning",
            "new threshold objectives or operating-point searches",
            "post-protected calibration or recalibration",
            "new feature selection or changing MI K because of protected outcomes",
            "new architecture/model selection because of protected outcomes",
            "new hyperparameter search because of protected outcomes",
            "ensemble seed subset selection or seed weighting using protected outcomes",
            "post-protected probability fusion or reliability-gate optimization",
            "retraining/reselection intended to improve the current 85+85 score",
            "promotion of the post-hoc oracle MCC as the official protected result",
        ],
        "allowed_non_predictive_work": [
            "XAI and explanation-faithfulness analysis on the frozen predictor",
            "feature-attribution stability analysis",
            "perturbation/faithfulness diagnostics that do not alter the predictor",
            "figures and tables from already-saved predictions/evidence",
            "error analysis and descriptive subgroup analysis",
            "literature and novelty verification",
            "manuscript and supplement preparation",
            "reproducibility/evidence-pack auditing",
        ],
        "xai_boundary": {
            "xai_is_next_scientific_stage": True,
            "xai_must_not_change_model": True,
            "xai_must_not_change_features": True,
            "xai_must_not_change_threshold": True,
            "xai_must_not_change_calibration": True,
            "xai_must_not_select_seed_or_ensemble_weight": True,
            "xai_results_are_interpretive_not_model_selection": True,
        },
        "bound_artifact_sha256": bound,
        "final_preprotected_lock_payload_sha256": EXPECTED_FINAL_LOCK_SHA,
        "lock_payload_sha256": None,
    }
    closure["lock_payload_sha256"] = canonical_payload_sha256(closure)

    audit = {
        "stage": "attempt5_predictive_tuning_closure_v1",
        "status": "PASS",
        "created_local": now,
        "checks": {
            "final_preprotected_lock_verified": True,
            "one_time_protected_prediction_verified": True,
            "official_metrics_verified": True,
            "prediction_csv_verified": True,
            "single_posthoc_oracle_verified": True,
            "oracle_retained_as_diagnostic_only": True,
            "further_predictive_tuning_closed": True,
            "xai_allowed_as_analysis_only": True,
        },
        "official_mcc": metrics["point_metrics"]["mcc"],
        "official_auroc": metrics["point_metrics"]["auroc"],
        "official_auprc": metrics["point_metrics"]["auprc"],
        "posthoc_oracle_mcc": posthoc["mcc"],
        "posthoc_predictions_changed": int(delta["predictions_changed"]),
        "closure_lock_payload_sha256": closure["lock_payload_sha256"],
    }

    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    OUT_LOCK.write_text(json.dumps(closure, indent=2, sort_keys=True) + "\n")
    OUT_AUDIT.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")

    # Re-read and self-check persisted lock.
    persisted = json.loads(OUT_LOCK.read_text())
    require(
        canonical_payload_sha256(persisted) == persisted["lock_payload_sha256"],
        "Persisted closure lock self-hash failed."
    )

    print()
    print("ATTEMPT5 PREDICTIVE TUNING CLOSURE: PASS")
    print()
    print("Scientific status       : PREDICTIVE_TUNING_CLOSED_PERMANENTLY_FOR_CURRENT_PAPER")
    print(f"Official MCC            : {metrics['point_metrics']['mcc']:.6f}")
    print(f"Official AUROC          : {metrics['point_metrics']['auroc']:.6f}")
    print(f"Official AUPRC          : {metrics['point_metrics']['auprc']:.6f}")
    print(f"Frozen threshold        : {EXPECTED_THRESHOLD:.17g}")
    print(f"Post-hoc oracle MCC     : {float(posthoc['mcc']):.6f}  [DIAGNOSTIC ONLY]")
    print(f"Oracle decisions changed: {int(delta['predictions_changed'])}/170")
    print("Further predictive tuning: FORBIDDEN")
    print("Next scientific stage   : XAI / FAITHFULNESS")
    print(f"Closure lock SHA256     : {closure['lock_payload_sha256']}")
    print()
    print(f"Lock  : {OUT_LOCK}")
    print(f"Audit : {OUT_AUDIT}")


if __name__ == "__main__":
    main()
