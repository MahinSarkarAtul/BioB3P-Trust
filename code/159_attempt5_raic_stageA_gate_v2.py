#!/usr/bin/env python3
"""RAIC v2 Stage A — efficient, resumable retrieval-relevance gate.

Primary execution: Seed 101 x five outer folds. Each development peptide is held
out once. Only nearest-balanced 16+16 vs deterministic random-balanced 16+16 is
run. No inner OOF, no R2, no threshold search.
"""
from __future__ import annotations

# Parse CPU guard before importing numpy-heavy project modules.
import argparse, os, signal, sys, time
from pathlib import Path

def _preparse():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--cpu-threads", type=int, default=8)
    return p.parse_known_args()[0]
_PRE = _preparse()
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = str(_PRE.cpu_threads)

from datetime import datetime
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
import attempt5_raic_next_v2 as V

_STOP = False

def _request_stop(signum, frame):
    global _STOP
    _STOP = True
    print("\nPause requested. The current completed chunk will be checkpointed; no finalized evidence will be overwritten.", flush=True)


def run_fold(root: Path, lock: dict, bio, b, ckpt: Path, seed: int, fold: int) -> dict:
    old = V.verify_final_fold(root, lock, seed, fold)
    if old is not None:
        print(f"[seed {seed} fold {fold}/5] FINAL PASS exists — hash-verified reuse", flush=True)
        return old

    pth = V.stagea_paths(root, seed, fold); pth["dir"].mkdir(parents=True, exist_ok=True)
    tr, va = V.fold_rows(b, seed, fold)
    mi_seed = V.R1.stable_seed(seed, fold, 7701)
    prep = V.R1.prepare_retrieval_views(bio, b, tr, va, mi_seed)
    cfg = V.state_config_hash(lock["lock_payload_sha256"], seed, fold, tr, va, mi_seed, prep.mi_selected_global)
    state = V.load_or_init_state(pth["state"], len(va), cfg)
    done = state["done"].astype(bool)
    if done.all():
        print(f"[seed {seed} fold {fold}/5] resume state already 100%; finalizing", flush=True)

    model_seed = V.R1.stable_seed(seed, fold, 9901)
    model, fn, model_params = V.make_persistent_local_model(bio, ckpt, model_seed)
    n_chunks = (len(va) + V.STAGEA_CHUNK_SIZE - 1) // V.STAGEA_CHUNK_SIZE
    t0 = time.time()
    session_saved = 0

    for ci, start in enumerate(range(0, len(va), V.STAGEA_CHUNK_SIZE), 1):
        end = min(len(va), start + V.STAGEA_CHUNK_SIZE)
        if np.all(state["done"][start:end] == 1):
            print(f"[seed {seed} fold {fold}/5 chunk {ci}/{n_chunks}] checkpoint reuse {end-start} queries", flush=True)
            continue
        if np.any(state["done"][start:end] == 1):
            raise V.V2Error("Partial chunk completion detected; chunk checkpoint invariant broken")
        if _STOP:
            raise KeyboardInterrupt

        qrows = va[start:end]
        cprep = V.slice_prepared(prep, start, end)
        pos, neg, stats = V.R1.retrieve_balanced(cprep, b.y[tr], tr, qrows, k=V.K_PER_CLASS)
        rpos, rneg = V.R1.deterministic_random_balanced(b.y[tr], qrows, seed, fold, 99, k=V.K_PER_CLASS)

        x1, y1, q1 = V.R1.build_contexts(cprep.mi_train, b.y[tr], cprep.mi_query, pos, neg, qrows, seed, fold, 99)
        xr, yr, qr = V.R1.build_contexts(cprep.mi_train, b.y[tr], cprep.mi_query, rpos, rneg, qrows, seed, fold, 199)
        joint = V.predict_with_persistent_model(fn, x1 + xr, y1 + yr, q1 + qr, V.SCIENTIFIC_BATCH_SIZE)
        n = len(qrows); pr1 = joint[:n]; pr = joint[n:]

        state["r1_probability"][start:end] = pr1
        state["random_probability"][start:end] = pr
        state["positive_neighbor_global"][start:end] = tr[pos]
        state["negative_neighbor_global"][start:end] = tr[neg]
        state["random_positive_global"][start:end] = tr[rpos]
        state["random_negative_global"][start:end] = tr[rneg]
        state["stats"][start:end] = stats[V.STAT_COLUMNS].to_numpy(float)
        state["done"][start:end] = 1
        V.save_state(pth["state"], state)

        elapsed = time.time() - t0
        completed = int(state["done"].sum())
        session_saved += int(end - start)
        # On resume, estimate speed from work completed in THIS session only;
        # counting reused checkpoints would make the ETA artificially optimistic.
        rate = session_saved / elapsed if elapsed > 0 else float("nan")
        rem = (len(va) - completed) / rate / 60 if rate > 0 else float("nan")
        print(f"[seed {seed} fold {fold}/5 chunk {ci}/{n_chunks}] saved {completed}/{len(va)} queries | fold ETA ~{rem:.1f} min", flush=True)
        if _STOP:
            raise KeyboardInterrupt

    if not np.all(state["done"] == 1):
        raise V.V2Error("Fold state incomplete after chunk loop")
    y = b.y[va]
    r1p = np.asarray(state["r1_probability"], float); rndp = np.asarray(state["random_probability"], float)
    m1 = bio.metrics(y, r1p, V.FIXED_LOCAL_THRESHOLD)
    mr = bio.metrics(y, rndp, V.FIXED_LOCAL_THRESHOLD)

    manifest = b.manifest.set_index("row_index")
    pred = pd.DataFrame({
        "seed": seed, "outer_fold": fold, "row_index": va.astype(int),
        "row_id": [str(manifest.loc[int(i), "row_id"]) for i in va],
        "label": y.astype(int),
        "random_balanced_probability": rndp,
        "r1_balanced_nearest_probability": r1p,
        "fixed_local_threshold": V.FIXED_LOCAL_THRESHOLD,
        "random_balanced_prediction": (rndp >= V.FIXED_LOCAL_THRESHOLD).astype(np.int8),
        "r1_balanced_nearest_prediction": (r1p >= V.FIXED_LOCAL_THRESHOLD).astype(np.int8),
    })
    statsdf = pd.DataFrame(state["stats"], columns=V.STAT_COLUMNS)
    pred = pd.concat([pred, statsdf], axis=1)

    retr = pd.DataFrame({
        "seed": seed, "outer_fold": fold, "query_row_index": va.astype(int),
        "query_row_id": [str(manifest.loc[int(i), "row_id"]) for i in va],
        "positive_neighbor_row_indices": ["|".join(map(str, row)) for row in state["positive_neighbor_global"]],
        "negative_neighbor_row_indices": ["|".join(map(str, row)) for row in state["negative_neighbor_global"]],
        "random_positive_row_indices": ["|".join(map(str, row)) for row in state["random_positive_global"]],
        "random_negative_row_indices": ["|".join(map(str, row)) for row in state["random_negative_global"]],
    })
    retr = pd.concat([retr, statsdf], axis=1)

    V.atomic_csv(pth["pred"], pred); V.atomic_csv(pth["retrieval"], retr)
    audit = {
        "stage": "attempt5_raic_v2_stageA", "version": V.VERSION, "status": "PASS",
        "completed_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "v2_lock_payload_sha256": lock["lock_payload_sha256"],
        "protected_benchmark_accessed": False,
        "seed": seed, "outer_fold": fold,
        "train_n": int(len(tr)), "test_n": int(len(va)),
        "train_positive": int(np.sum(b.y[tr] == 1)), "train_negative": int(np.sum(b.y[tr] == 0)),
        "test_positive": int(np.sum(y == 1)), "test_negative": int(np.sum(y == 0)),
        "mi_seed": int(mi_seed), "mi_selected_global": prep.mi_selected_global.astype(int).tolist(),
        "retrieval": {"k_positive": V.K_PER_CLASS, "k_negative": V.K_PER_CLASS, "fusion": "equal percentile-rank ESM2 cosine + fold-local MI700 Euclidean"},
        "execution": {"chunk_size": V.STAGEA_CHUNK_SIZE, "batch_size": V.SCIENTIFIC_BATCH_SIZE, "cpu_threads": V.CPU_THREADS, "model_seed": int(model_seed), "model_params": {k:str(v) for k,v in model_params.items()}},
        "metrics": {"C_BALANCED_RANDOM_0p5": mr, "R1_BALANCED_NEAREST_0p5": m1},
        "primary_deltas": {"auprc_R1_minus_RANDOM": float(m1["auprc"]-mr["auprc"]), "auroc_R1_minus_RANDOM": float(m1["auroc"]-mr["auroc"])},
        "artifact_sha256": {
            str(pth["pred"].relative_to(root)): V.sha256_file(pth["pred"]),
            str(pth["retrieval"].relative_to(root)): V.sha256_file(pth["retrieval"]),
            str(pth["state"].relative_to(root)): V.sha256_file(pth["state"]),
        },
    }
    audit["audit_payload_sha256"] = V.canonical_hash(audit); V.atomic_json(pth["audit"], audit)
    print(f"[seed {seed} fold {fold}/5] PASS | ΔAUPRC={audit['primary_deltas']['auprc_R1_minus_RANDOM']:+.5f} | ΔAUROC={audit['primary_deltas']['auroc_R1_minus_RANDOM']:+.5f}", flush=True)
    return audit


def aggregate(root: Path, lock: dict, b, seed: int) -> dict:
    audits = [V.verify_final_fold(root, lock, seed, f) for f in range(1,6)]
    if any(a is None for a in audits): raise V.V2Error("Cannot aggregate incomplete Stage-A seed")
    rows=[]; preds=[]
    for a in audits:
        mr=a["metrics"]["C_BALANCED_RANDOM_0p5"]; m1=a["metrics"]["R1_BALANCED_NEAREST_0p5"]
        r={"seed":seed,"outer_fold":a["outer_fold"]}
        for k,v in mr.items(): r[f"RANDOM_{k}"]=v
        for k,v in m1.items(): r[f"R1_{k}"]=v
        r["delta_auprc_R1_minus_RANDOM"]=m1["auprc"]-mr["auprc"]
        r["delta_auroc_R1_minus_RANDOM"]=m1["auroc"]-mr["auroc"]
        r["delta_target_mcc_R1_minus_RANDOM"]=m1["target_mcc"]-mr["target_mcc"]
        rows.append(r)
        preds.append(pd.read_csv(V.stagea_paths(root,seed,int(a["outer_fold"]))["pred"]))
    fdf=pd.DataFrame(rows).sort_values("outer_fold")
    allp=pd.concat(preds,ignore_index=True).sort_values("row_index",kind="mergesort").reset_index(drop=True)
    if len(allp)!=V.R1.EXPECTED_ROWS or allp.row_index.duplicated().any() or set(allp.row_index.astype(int))!=set(range(V.R1.EXPECTED_ROWS)):
        raise V.V2Error("Seed-level OOF coverage failure")

    rep=root/V.STAGEA_REPORT_DIR; rep.mkdir(parents=True,exist_ok=True)
    V.atomic_csv(rep/f"TABLE_RAIC_STAGEA_SEED{seed}_FOLD_METRICS.csv",fdf)
    V.atomic_csv(rep/f"RAIC_STAGEA_SEED{seed}_OOF_PREDICTIONS.csv",allp)
    gate=V.gate_decision(fdf) if seed==V.SEED_PRIMARY else {"decision":"SEED202_CONFIRMATION_COMPLETED_NO_AUTOMATIC_RETUNING"}

    # Publication-ready summary table (gate-stage, not final manuscript performance).
    sm=[]
    for arm,prefix in [("Random-balanced 16+16","RANDOM"),("Nearest-balanced RAIC 16+16","R1")]:
        rr={"Arm":arm}
        for m in ["auprc","auroc","target_mcc","sensitivity","specificity","balanced_accuracy"]:
            rr[f"{m} mean"] = float(fdf[f"{prefix}_{m}"].mean()); rr[f"{m} SD"] = float(fdf[f"{prefix}_{m}"].std(ddof=1))
        sm.append(rr)
    sdf=pd.DataFrame(sm)
    V.atomic_csv(rep/f"TABLE_RAIC_STAGEA_SEED{seed}_Q1_SUMMARY.csv",sdf)
    V.dataframe_to_latex(sdf,rep/f"TABLE_RAIC_STAGEA_SEED{seed}_Q1_SUMMARY.tex",
        f"Development-only retrieval relevance gate for Seed {seed}. Values are mean and SD across five paired outer folds; local classification uses a fixed 0.5 threshold for secondary operating-point metrics.",
        f"tab:raic_stagea_seed{seed}")

    # Q1 figures.
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score, roc_auc_score
    V.configure_plot(); y=allp.label.to_numpy(int); pr=allp.random_balanced_probability.to_numpy(float); p1=allp.r1_balanced_nearest_probability.to_numpy(float)
    fig,ax=plt.subplots(figsize=(7.3,5.6))
    for name,p in [("Nearest-balanced RAIC",p1),("Random-balanced control",pr)]:
        prec,rec,_=precision_recall_curve(y,p); ap=average_precision_score(y,p); ax.plot(rec,prec,linewidth=1.8,label=f"{name} (AP={ap:.4f})")
    ax.axhline(float(y.mean()),linestyle="--",linewidth=1.0,label=f"Observed prevalence ({y.mean():.3f})")
    ax.set_xlabel("Recall");ax.set_ylabel("Precision");ax.set_title(f"Stage A — Precision–Recall curve (Seed {seed} OOF)");ax.legend(frameon=False);ax.grid(alpha=.2)
    V.save_figure(fig,root/V.STAGEA_FIG_DIR/f"FIG_RAIC_STAGEA_SEED{seed}_PR_CURVE");plt.close(fig)

    fig,ax=plt.subplots(figsize=(7.3,5.6))
    for name,p in [("Nearest-balanced RAIC",p1),("Random-balanced control",pr)]:
        fpr,tpr,_=roc_curve(y,p); au=roc_auc_score(y,p); ax.plot(fpr,tpr,linewidth=1.8,label=f"{name} (AUROC={au:.4f})")
    ax.plot([0,1],[0,1],linestyle="--",linewidth=1.0,label="Chance")
    ax.set_xlabel("False-positive rate");ax.set_ylabel("True-positive rate");ax.set_title(f"Stage A — ROC curve (Seed {seed} OOF)");ax.legend(frameon=False);ax.grid(alpha=.2)
    V.save_figure(fig,root/V.STAGEA_FIG_DIR/f"FIG_RAIC_STAGEA_SEED{seed}_ROC_CURVE");plt.close(fig)

    fig,ax=plt.subplots(figsize=(7.8,5.2)); x=np.arange(1,6)
    ax.axhline(0,linewidth=1.0);ax.plot(x,fdf.delta_auprc_R1_minus_RANDOM,marker="o",label="ΔAUPRC");ax.plot(x,fdf.delta_auroc_R1_minus_RANDOM,marker="s",label="ΔAUROC")
    ax.set_xticks(x);ax.set_xlabel("Outer fold");ax.set_ylabel("Nearest-balanced − random-balanced");ax.set_title(f"Stage A — Paired retrieval-relevance deltas (Seed {seed})");ax.legend(frameon=False);ax.grid(alpha=.2)
    V.save_figure(fig,root/V.STAGEA_FIG_DIR/f"FIG_RAIC_STAGEA_SEED{seed}_PAIRED_DELTAS");plt.close(fig)

    report={
        "stage":"attempt5_raic_v2_stageA","version":V.VERSION,"status":"PASS","seed":seed,
        "completed_local":datetime.now().astimezone().isoformat(timespec="seconds"),
        "v2_lock_payload_sha256":lock["lock_payload_sha256"],"protected_benchmark_accessed":False,
        "queries":int(len(allp)),"outer_folds":5,"gate":gate,
        "pooled_oof_descriptive":{
            "RANDOM_auprc":float(average_precision_score(y,pr)),
            "R1_auprc":float(average_precision_score(y,p1)),
            "RANDOM_auroc":float(roc_auc_score(y,pr)),
            "R1_auroc":float(roc_auc_score(y,p1)),
        },
        "note":"Pooled OOF metrics are descriptive; the predeclared gate uses paired outer-fold means/directions.",
    }
    report["report_payload_sha256"]=V.canonical_hash(report); V.atomic_json(rep/f"ATTEMPT5_RAIC_STAGEA_SEED{seed}_GATE.json",report)
    return report


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=V.ROOT_DEFAULT)
    ap.add_argument("--seed",type=int,default=V.SEED_PRIMARY,choices=[V.SEED_PRIMARY,V.SEED_BORDERLINE_CONFIRM])
    ap.add_argument("--cpu-threads",type=int,default=V.CPU_THREADS)
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args()
    if a.self_test: V.pure_self_test(); print("ATTEMPT5 RAIC V2 STAGEA SELF-TEST: PASS"); return 0
    if int(a.cpu_threads)!=V.CPU_THREADS: raise V.V2Error(f"cpu_threads frozen at {V.CPU_THREADS}")
    root=a.root.expanduser().resolve(); lock=V.load_v2_lock(root)
    # Stage 0 must exist first; it costs no new inference and records the prior-only comparator.
    s0=V.require(root/V.STAGE0_REPORT_DIR/"ATTEMPT5_RAIC_V2_STAGE0_REPORT.json","Stage0 report")
    if V.read_json(s0).get("status")!="PASS": raise V.V2Error("Stage0 prior diagnostic not PASS")
    if a.seed==V.SEED_BORDERLINE_CONFIRM:
        g=V.require(root/V.STAGEA_REPORT_DIR/f"ATTEMPT5_RAIC_STAGEA_SEED{V.SEED_PRIMARY}_GATE.json","Seed101 gate")
        dec=V.read_json(g).get("gate",{}).get("decision")
        if dec!="BORDERLINE_RUN_SEED202_CONFIRMATION_ONLY":
            raise V.V2Error(f"Seed202 is allowed only after BORDERLINE Seed101; current decision={dec}")

    thermal=V.apply_cpu_guard(a.cpu_threads)
    signal.signal(signal.SIGINT,_request_stop); signal.signal(signal.SIGTERM,_request_stop)
    bio,b,env,ckpt=V.load_project(root)
    print("="*100);print(f"RAIC V2 STAGE A — Seed {a.seed}, 5 outer folds")
    print(f"CPU guard: {thermal}");print("Pause/resume: Ctrl+C is safe; completed chunks/folds are reused.")
    print("Scientific work: nearest-balanced 16+16 vs random-balanced 16+16 ONLY. No R2. No protected data.")
    try:
        with threadpool_limits(limits=V.CPU_THREADS):
            for fold in range(1,6):
                run_fold(root,lock,bio,b,ckpt,a.seed,fold)
        report=aggregate(root,lock,b,a.seed)
    except KeyboardInterrupt:
        print("\nRAIC V2 STAGE A PAUSED SAFELY. Re-run the identical command to resume from the last completed chunk.",flush=True)
        return 130
    print("="*100); print("ATTEMPT5 RAIC V2 STAGE A: PASS")
    if a.seed==V.SEED_PRIMARY:
        print("DECISION:",report["gate"]["decision"])
        print("mean ΔAUPRC:",report["gate"]["mean_delta_auprc_R1_minus_RANDOM"])
        print("mean ΔAUROC:",report["gate"]["mean_delta_auroc_R1_minus_RANDOM"])
        print("AUPRC fold wins:",report["gate"]["auprc_fold_wins"],"/ 5")
        if report["gate"]["decision"]=="BORDERLINE_RUN_SEED202_CONFIRMATION_ONLY":
            print("Only then run: python code/159_attempt5_raic_stageA_gate_v2.py --seed 202")
        elif report["gate"]["decision"]=="CLEAR_FAIL_STOP_RAIC":
            print("STOP RAIC. Do not run Stage B/C.")
        else:
            print("Stage A earned Stage B controls. STOP here and review the outputs before coding/running Stage B.")
    return 0

if __name__=="__main__": raise SystemExit(main())
