#!/usr/bin/env python3
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from stage5a_common_v1 import ensure_dirs, sha256_file
import stage5a3_exact_control_runtime_v1_1 as rt


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(row, key):
    v = row.get(key, "")
    if v in (None, ""):
        return None
    return float(v)


def main():
    ensure_dirs(); rt.ensure_runtime_dirs()
    if not rt.EXECUTION_LOCK.exists(): raise RuntimeError("Missing Stage 5A-3 execution lock")
    lock = rt.read_json(rt.EXECUTION_LOCK)
    reporter_sha = sha256_file(Path(__file__).resolve())
    if lock.get("reporter_sha256") != reporter_sha:
        raise RuntimeError("Attribution-report code hash differs from the pre-result execution lock")
    if lock.get("protected_test_loaded") is not False: raise RuntimeError("Stage 5A-3 lock protected-test audit failed")
    if not rt.OUTER_METRICS_CSV.exists(): raise RuntimeError("Stage 5A-3 outer metrics missing; finish --run first")

    current = read_csv(rt.OUTER_METRICS_CSV); historical = read_csv(rt.STAGE5A1_OUTER)
    if len(current) != 10:
        raise RuntimeError(f"Expected exactly 10 Stage 5A-3 outer evaluations, found {len(current)}")
    cur_keys = {(r["backbone"], int(r["seed"]), int(r["fold"])) for r in current}
    expected = {(b, 101, f) for b in rt.SCIENTIFIC_SPEC["backbones"] for f in range(1, 6)}
    if cur_keys != expected:
        raise RuntimeError(f"Stage 5A-3 result key-set mismatch: got={sorted(cur_keys)} expected={sorted(expected)}")
    if any(r.get("control") != "EXACT_LIVE_NO_LORA" or r.get("protected_test_loaded") not in ("False", "false", False) for r in current):
        raise RuntimeError("Stage 5A-3 result control/protected-test audit drift")

    hist = {(r["backbone"], int(r["seed"]), int(r["fold"])): r for r in historical}
    paired = []
    core_metrics = ["mcc", "auprc", "auroc", "sensitivity", "specificity"]
    optional_metrics = ["brier"]
    for r in sorted(current, key=lambda z: (z["backbone"], int(z["fold"]))):
        key = (r["backbone"], int(r["seed"]), int(r["fold"]))
        if key not in hist: raise RuntimeError(f"Missing matched Stage 5A-1 row: {key}")
        h = hist[key]; row = {"backbone": key[0], "seed": key[1], "fold": key[2]}
        for m in core_metrics + optional_metrics:
            hv, cv = fnum(h, m), fnum(r, m)
            if hv is not None and cv is not None:
                row[f"historical_{m}"] = hv; row[f"exact_nolora_{m}"] = cv; row[f"delta_{m}"] = cv - hv
        hv, cv = fnum(h, "threshold"), fnum(r, "threshold")
        if hv is not None and cv is not None:
            row["historical_threshold"] = hv; row["exact_nolora_threshold"] = cv; row["delta_threshold"] = cv - hv
        paired.append(row)
    rt.write_csv(rt.REPORT_CSV, paired)

    # Primary attribution: exact Stage5A2-v1.1 no-LoRA protocol vs historical Stage5A1 frozen protocol.
    by_backbone = {}; protocol_flags = []
    for b in rt.SCIENTIFIC_SPEC["backbones"]:
        br = [r for r in paired if r["backbone"] == b]
        out = {"n_folds": len(br)}
        for m in core_metrics + optional_metrics + ["threshold"]:
            vals = [r.get(f"delta_{m}") for r in br if r.get(f"delta_{m}") is not None]
            if vals:
                x = np.asarray(vals, dtype=float)
                out[f"delta_{m}_mean"] = float(x.mean())
                out[f"delta_{m}_sd"] = float(x.std(ddof=1)) if len(x) > 1 else None
        out["mcc_losses"] = int(sum(float(r["delta_mcc"]) < 0 for r in br))
        out["auprc_losses"] = int(sum(float(r["delta_auprc"]) < 0 for r in br))
        out["auroc_losses"] = int(sum(float(r["delta_auroc"]) < 0 for r in br))
        # Descriptive decision aid, frozen in this report code before Stage5A3 results.
        # It is NOT a p-value or a formal causal test.
        out["consistent_protocol_degradation_pattern"] = bool(
            out["mcc_losses"] >= 4
            and out.get("delta_mcc_mean", 0.0) < 0
            and out.get("delta_auprc_mean", 0.0) < 0
            and out.get("delta_auroc_mean", 0.0) < 0
        )
        protocol_flags.append(out["consistent_protocol_degradation_pattern"])
        by_backbone[b] = out

    # Secondary attribution: partial, early-terminated PEFT vs exact no-LoRA on the SAME
    # backbone/seed/fold under the Stage5A2-v1.1 protocol.  Never aggregate this as a completed factorial.
    control_map = {(r["backbone"], int(r["seed"]), int(r["fold"])): r for r in current}
    early = rt.read_json(rt.STAGE5A2_EARLY_CLOSE_LOCK)
    stage5a2_lock_sha = early["execution_lock_sha256"]
    peft_rows = []
    if rt.STAGE5A2_TASK_DIR.exists():
        for jp in sorted(rt.STAGE5A2_TASK_DIR.glob("screen_seed101_fold*_E2_*_r*_d*.json")):
            if jp.name.endswith("_OUTER_TRAIN_HISTORY.json"): continue
            d = rt.read_json(jp)
            if d.get("execution_lock_sha256") != stage5a2_lock_sha:
                raise RuntimeError(f"Partial PEFT result does not bind early-terminated execution lock: {jp}")
            if d.get("protected_test_loaded") is not False or d.get("mode") != "screen":
                raise RuntimeError(f"Partial PEFT result provenance invalid: {jp}")
            key = (str(d["backbone"]), int(d["seed"]), int(d["fold"]))
            if key not in control_map:
                continue
            c = control_map[key]
            row = {
                "configuration_key": d.get("configuration_key"), "backbone": key[0],
                "rank": int(d["rank"]), "depth": int(d["depth"]), "seed": key[1], "fold": key[2],
                "evidence_status": "EARLY_TERMINATED_PARTIAL_MATCH_ONLY_DO_NOT_TREAT_AS_FACTORIAL",
            }
            for m in core_metrics + optional_metrics + ["threshold"]:
                pv, cv = fnum(d, m), fnum(c, m)
                if pv is not None and cv is not None:
                    row[f"exact_nolora_{m}"] = cv; row[f"peft_{m}"] = pv; row[f"delta_peft_minus_nolora_{m}"] = pv - cv
            peft_rows.append(row)
    rt.write_csv(rt.PEFT_CONTROL_CSV, peft_rows)

    peft_by_config = {}
    grouped = defaultdict(list)
    for r in peft_rows: grouped[r["configuration_key"]].append(r)
    for key, rr in sorted(grouped.items()):
        out = {"matched_rows": len(rr)}
        for m in core_metrics:
            vals = [x.get(f"delta_peft_minus_nolora_{m}") for x in rr if x.get(f"delta_peft_minus_nolora_{m}") is not None]
            if vals: out[f"delta_{m}_mean_over_available_matches"] = float(np.mean(vals))
        peft_by_config[key] = out

    if all(protocol_flags):
        verdict = "STAGE5A2_V1_1_TRAINING_PROTOCOL_LIKELY_MATERIAL_CONTRIBUTOR"
        next_action = (
            "Do not attribute the early PEFT failure to LoRA alone. Close Stage5A2 v1.1 as early-terminated, "
            "repair the sequence training protocol in a new version before positive-recovery optimization, and keep T4 unchanged."
        )
    elif not any(protocol_flags):
        verdict = "STAGE5A2_V1_1_TRAINING_PROTOCOL_NOT_PRIMARY_EXPLANATION"
        next_action = (
            "The exact no-LoRA control remains broadly competitive with the historical frozen sequence baseline; "
            "treat PEFT as the likely weak component, keep the best frozen sequence expert, perform the one targeted "
            "multi-layer ESM2 representation audit, then proceed to the bounded positive-recovery stage."
        )
    else:
        verdict = "BACKBONE_DEPENDENT_OR_AMBIGUOUS_PROTOCOL_EFFECT"
        next_action = (
            "Do not make a broad attribution. Inspect the paired fold deltas and PEFT-vs-no-LoRA matched rows, then "
            "freeze one versioned repair or closure decision before any new sequence optimization."
        )

    obj = {
        "stage": "5A-3", "status": "COMPLETE", "control": "EXACT_LIVE_NO_LORA",
        "verdict": verdict, "next_action": next_action,
        "primary_comparison": (
            "Stage5A3 exact live no-LoRA Stage5A2-v1.1 protocol minus Stage5A1 historical frozen protocol "
            "on identical backbone/seed/fold"
        ),
        "primary_comparison_caveat": (
            "This estimates the effect of the Stage5A2-v1.1 training path as a package relative to the historical "
            "Stage5A1 frozen-cache path; it is diagnostic attribution evidence, not a randomized causal experiment."
        ),
        "by_backbone": by_backbone,
        "secondary_comparison": (
            "Early-terminated Stage5A2 PEFT minus exact live no-LoRA control on matched backbone/seed/fold only"
        ),
        "secondary_evidence_status": "INCOMPLETE_PARTIAL_STAGE5A2_DO_NOT_AGGREGATE_AS_COMPLETED_FACTORIAL",
        "peft_vs_exact_nolora_by_available_configuration": peft_by_config,
        "partial_peft_matched_rows": len(peft_rows),
        "execution_lock_sha256": sha256_file(rt.EXECUTION_LOCK),
        "reporter_sha256": reporter_sha,
        "stage5a1_outer_sha256": sha256_file(rt.STAGE5A1_OUTER),
        "stage5a2_early_snapshot_sha256": sha256_file(rt.STAGE5A2_EARLY_CLOSE_LOCK),
        "paired_delta_csv_sha256": sha256_file(rt.REPORT_CSV),
        "peft_control_csv_sha256": sha256_file(rt.PEFT_CONTROL_CSV),
        "protected_test_loaded": False,
    }
    rt.atomic_json(rt.REPORT_JSON, obj)

    print("=" * 116); print("STAGE 5A-3 PROTOCOL ATTRIBUTION REPORT: COMPLETE"); print("=" * 116)
    for b, v in by_backbone.items():
        print(
            f"{b}: ΔMCC={v['delta_mcc_mean']:+.4f} ΔAUPRC={v['delta_auprc_mean']:+.4f} "
            f"ΔAUROC={v['delta_auroc_mean']:+.4f} MCC losses={v['mcc_losses']}/5 "
            f"protocol-degradation flag={v['consistent_protocol_degradation_pattern']}"
        )
    print("Matched partial PEFT-vs-no-LoRA rows:", len(peft_rows))
    for k, v in peft_by_config.items():
        dm = v.get("delta_mcc_mean_over_available_matches")
        if dm is not None: print(f"  {k}: available matched ΔMCC(PEFT-NO_LORA)={dm:+.4f} n={v['matched_rows']}")
    print("VERDICT:", verdict)
    print("NEXT:", next_action)
    print("Report:", rt.REPORT_JSON)
    print("Protected test: NOT LOADED / SEALED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
