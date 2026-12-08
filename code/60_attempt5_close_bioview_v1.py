#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from datetime import datetime
from pathlib import Path
import numpy as np,pandas as pd
from attempt5_biofusion_common_v1 import StageError,atomic_csv,atomic_json,canonical_hash,configure_plot,bold_ticks,save_fig,sha256_file
EXPECTED_SCI="42d24c6ec5c0de9e278ea1c14697008fba3e2deae96dc5b340b547fd9afa5d40"
EXPECTED_RUNNER="c1266f938c8499e7a3f31202fe31fb5bfe7af786684dbe4f630ad73000233462"
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=Path.home()/"BioB3P_Trust");ap.add_argument("--confirm-nonconvergence-870000",action="store_true");a=ap.parse_args()
 if not a.confirm_nonconvergence_870000:raise SystemExit("Rerun with --confirm-nonconvergence-870000 only if you actually observed the 870000-iteration fail-closed traceback.")
 root=a.root.expanduser().resolve();res=root/"results/attempt5_bioview_expert_repr_v1";ld=root/"locks/attempt5_bioview_expert_repr_v1"
 sci=ld/"ATTEMPT5_BIOVIEW_EXPERT_REPR_LOCK_v1.0.json";tech=ld/"ATTEMPT5_BIOVIEW_TECHNICAL_HARDENING_v1.0.2.json";runner=root/"code/51_attempt5_bioview_expert_repr_v1.py"
 for p in (sci,tech,runner):
  if not p.is_file():raise FileNotFoundError(p)
 o=json.loads(sci.read_text());stored=o.get("lock_payload_sha256");body=dict(o);body.pop("lock_payload_sha256",None)
 if stored!=canonical_hash(body) or stored!=EXPECTED_SCI:raise StageError("Original BioView scientific lock mismatch")
 if sha256_file(runner)!=EXPECTED_RUNNER:raise StageError("Current v1.0.2 runner hash mismatch")
 rows=[]
 for p in sorted(res.rglob("FOLD_FINAL.json")):
  z=json.loads(p.read_text())
  if z.get("status")!="PASS":continue
  r={"seed":int(z["seed"]),"outer_fold":int(z["outer_fold"])}
  for b in ("P0","P1","P2"):
   for k in ("target_mcc","auroc","target_auprc","sensitivity","specificity","threshold"):r[f"{b}_{k}"]=float(z["metrics"][b][k])
  rows.append(r)
 df=pd.DataFrame(rows).sort_values(["seed","outer_fold"]).reset_index(drop=True)
 if len(df)<21 or df.duplicated(["seed","outer_fold"]).any():raise StageError(f"Expected >=21 unique PASS folds, found {len(df)}")
 wins=int((df.P2_target_mcc>df.P0_target_mcc).sum());remaining=25-len(df);maxwins=wins+remaining
 if maxwins>=15:raise StageError(f"Promotion gate still mathematically reachable: {wins}+{remaining}={maxwins}")
 if (res/"checkpoints/seed_0505/fold_02/FOLD_FINAL.json").exists():raise StageError("505/fold2 now completed; closure assumptions changed")
 out=root/"audits/attempt5_bioview_closure_v1";rep=root/"reports/attempt5_bioview_closure_v1";out.mkdir(parents=True,exist_ok=True);rep.mkdir(parents=True,exist_ok=True)
 atomic_csv(out/"TABLE_BIOVIEW_COMPLETED_FOLDS.csv",df)
 cl={"status":"CLOSED_NOT_PROMOTED","original_phase_status":"INCOMPLETE_FAIL_CLOSED","decision":"DO_NOT_PROMOTE_P2_BIOVIEW_FUSION","completed_outer_folds":len(df),"P2_vs_P0_completed_fold_wins":wins,"remaining_folds":remaining,"max_possible_final_fold_wins":maxwins,"required_fold_wins":15,"promotion_gate_mathematically_reachable":False,"operator_attestation":{"type":"operator_attested_terminal_event_not_machine_captured","confirmed":True,"event":"SAGA failed to converge after deterministic warm continuation","total_iteration_budget":870000,"scientific_settings_relaxed":False},"scientific_lock_payload_sha256":stored,"scientific_lock_file_sha256":sha256_file(sci),"technical_hardening_v102_sha256":sha256_file(tech),"runner_v102_sha256":sha256_file(runner),"protected_benchmark_used_for_selection":False,"claim_boundary":"The original Phase-2 remains incomplete; this closure preserves valid partial negative evidence and does not pretend a 25-fold PASS.","created_local":datetime.now().astimezone().isoformat(timespec="seconds")}
 atomic_json(out/"ATTEMPT5_BIOVIEW_CLOSURE.json",cl)
 configure_plot();import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(11,6.4));x=np.arange(1,len(df)+1)
 for b,l in [("P0","T4+D1 (P0)"),("P1","BioView (P1)"),("P2","Fusion (P2)")]:ax.plot(x,df[f"{b}_target_mcc"],marker="o",linewidth=2,label=l)
 ax.set_title(f"Attempt-5 BioView Closure — {len(df)} Valid Completed Folds");ax.set_xlabel("Completed matched outer-fold evaluation");ax.set_ylabel("Target-prior MCC (π = 0.50)");ax.legend(frameon=False);ax.grid(alpha=.25);bold_ticks(ax);save_fig(fig,rep/"FIG_Q1_BIOVIEW_CLOSURE_COMPLETED_FOLDS");plt.close(fig)
 (rep/"ATTEMPT5_BIOVIEW_CLOSURE_REPORT.txt").write_text(f"Status: CLOSED_NOT_PROMOTED\nCompleted folds: {len(df)}/25\nP2 wins: {wins}/{len(df)}\nRemaining: {remaining}\nMaximum final wins: {maxwins}/25 < required 15/25\nOperator-attested SAGA failure budget: 870000\nProtected benchmark used for selection: False\nOriginal phase remains incomplete/fail-closed.\n")
 print("ATTEMPT5 BIOVIEW FORMAL CLOSURE: PASS");print(f"Completed folds : {len(df)}/25");print(f"P2 wins         : {wins}/{len(df)}");print(f"Max final wins  : {maxwins}/25 < 15/25");print("Decision        : DO_NOT_PROMOTE_P2_BIOVIEW_FUSION");return 0
if __name__=="__main__":raise SystemExit(main())
