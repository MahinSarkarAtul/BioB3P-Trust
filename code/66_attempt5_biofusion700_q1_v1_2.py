#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from attempt5_biofusion_common_v1_2 import atomic_csv,bold_ticks,configure_plot,save_fig,sha256_file
LABEL={"HIST":"Historical T4 + D1","M0":"Matched T4-style refit","M1":"BioFusion700"}
def texesc(x):return str(x).replace("_",r"\_").replace("%",r"\%")
def tex(path,cols,rows,caption,label):
 lines=[r"\begin{table}[t]",r"\centering",r"\small",rf"\caption{{{caption}}}",rf"\label{{{label}}}",r"\begin{tabular}{lrrrrr}",r"\toprule"," & ".join(cols)+r" \\",r"\midrule"]
 lines+=[" & ".join(texesc(v) for v in r)+r" \\" for r in rows];lines += [r"\bottomrule",r"\end{tabular}",r"\end{table}"];path.write_text("\n".join(lines)+"\n")
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=Path.home()/"BioB3P_Trust");a=ap.parse_args();root=a.root.expanduser().resolve();r=root/"results/attempt5_biofusion700_v1_2";ad=root/"audits/attempt5_biofusion700_v1_2"
 s=json.loads((ad/"ATTEMPT5_BIOFUSION700_AUDIT_SUMMARY.json").read_text())
 if s.get("status")!="PASS" or s.get("fold_evaluations")!=25:raise RuntimeError("Q1 assets require complete 25-fold PASS")
 pair=pd.read_csv(r/"TABLE_BIOFUSION_PAIRED_OUTER.csv");primary=pd.read_csv(r/"TABLE_BIOFUSION_PRIMARY_SUMMARY.csv");seed=pd.read_csv(r/"TABLE_BIOFUSION_SEED_SUMMARY.csv");freq=pd.read_csv(r/"TABLE_BIOFUSION_M1_FEATURE_STABILITY.csv");can=pd.read_csv(ad/"TABLE_TABPFN_ROW_ORDER_CANARY.csv")
 out=root/"reports/attempt5_biofusion700_v1_2";tab=out/"tables";figs=out/"figures";tab.mkdir(parents=True,exist_ok=True);figs.mkdir(parents=True,exist_ok=True)
 for n,d in [("TABLE_Q1_BIOFUSION_PRIMARY.csv",primary),("TABLE_Q1_BIOFUSION_SEEDS.csv",seed),("TABLE_Q1_BIOFUSION_FEATURE_STABILITY.csv",freq),("TABLE_Q1_TABPFN_ROW_ORDER_CANARY.csv",can)]:
  p=tab/n
  if p.exists():p.unlink()
  atomic_csv(p,d)
 delta=pair[["seed","outer_fold"]].copy()
 for ref in ("M0","HIST"):
  for k in ("target_mcc","auroc","target_auprc"):delta[f"M1_minus_{ref}_{k}"]=pair[f"M1_{k}"]-pair[f"{ref}_{k}"]
 p=tab/"TABLE_Q1_BIOFUSION_PAIRED_DELTAS.csv"
 if p.exists():p.unlink()
 atomic_csv(p,delta)
 P=primary.set_index("branch");rows=[]
 for b in ("HIST","M0","M1"):rows.append([LABEL[b],f"{P.loc[b,'target_mcc_mean']:.4f} ± {P.loc[b,'target_mcc_sd']:.4f}",f"{P.loc[b,'auroc_mean']:.4f} ± {P.loc[b,'auroc_sd']:.4f}",f"{P.loc[b,'target_auprc_mean']:.4f} ± {P.loc[b,'target_auprc_sd']:.4f}",f"{P.loc[b,'sensitivity_mean']:.4f}",f"{P.loc[b,'specificity_mean']:.4f}"])
 tex(tab/"TABLE_Q1_BIOFUSION_PRIMARY.tex",["Branch","Target MCC","AUROC","Target AUPRC","Sensitivity","Specificity"],rows,"Development-only matched BioFusion700 results. Across 25 repeated outer-fold evaluations, mean ± SD is descriptive rather than an independent-sample confidence interval.","tab:a5_biofusion_primary")
 configure_plot();import matplotlib.pyplot as plt
 # 1
 fig,ax=plt.subplots(figsize=(11.4,6.4));x=np.arange(1,26)
 for b in ("HIST","M0","M1"):ax.plot(x,pair[f"{b}_target_mcc"],marker="o",linewidth=2,label=LABEL[b])
 ax.set_title("Matched Outer-Fold Target-Prior MCC");ax.set_xlabel("Matched outer-fold evaluation");ax.set_ylabel("Target-prior MCC (π = 0.50)");ax.legend(frameon=False);ax.grid(alpha=.25);bold_ticks(ax);save_fig(fig,figs/"FIG_Q1_BIOFUSION_PAIRED_TARGET_MCC");plt.close(fig)
 # 2
 fig,ax=plt.subplots(figsize=(10.8,6.3));xx=np.arange(3);w=.23
 for j,(col,lab) in enumerate([("target_mcc_mean","Target MCC"),("auroc_mean","AUROC"),("target_auprc_mean","Target AUPRC")]):
  vals=P.loc[["HIST","M0","M1"],col].to_numpy();bars=ax.bar(xx+(j-1)*w,vals,w,label=lab)
  for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+.004,f"{v:.3f}",ha="center",fontweight="bold",fontsize=11)
 ax.set_xticks(xx,[LABEL[b] for b in ("HIST","M0","M1")]);ax.set_ylabel("Metric value");ax.set_title("BioFusion700 Primary Development Metrics");ax.legend(frameon=False);ax.grid(axis="y",alpha=.25);bold_ticks(ax);save_fig(fig,figs/"FIG_Q1_BIOFUSION_PRIMARY_METRICS");plt.close(fig)
 # 3
 fig,ax=plt.subplots(figsize=(11,6));d0=(pair.M1_target_mcc-pair.M0_target_mcc).to_numpy();dh=(pair.M1_target_mcc-pair.HIST_target_mcc).to_numpy();x=np.arange(1,26);w=.38;ax.bar(x-w/2,d0,w,label="M1 − matched M0");ax.bar(x+w/2,dh,w,label="M1 − historical T4+D1");ax.axhline(0,linewidth=1.2);ax.set_xlabel("Matched outer-fold evaluation");ax.set_ylabel("Δ target-prior MCC");ax.set_title("BioFusion700 Paired Effect");ax.legend(frameon=False);ax.grid(axis="y",alpha=.25);bold_ticks(ax);save_fig(fig,figs/"FIG_Q1_BIOFUSION_PAIRED_DELTAS");plt.close(fig)
 # 4
 fig,ax=plt.subplots(figsize=(10.5,6));x=np.arange(3);w=.34;se=P.loc[["HIST","M0","M1"],"sensitivity_mean"].to_numpy();sp=P.loc[["HIST","M0","M1"],"specificity_mean"].to_numpy();b1=ax.bar(x-w/2,se,w,label="Sensitivity");b2=ax.bar(x+w/2,sp,w,label="Specificity")
 for bars,vals in ((b1,se),(b2,sp)):
  for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+.008,f"{v:.3f}",ha="center",fontweight="bold")
 ax.set_xticks(x,[LABEL[b] for b in ("HIST","M0","M1")]);ax.set_ylim(0,1.08);ax.set_ylabel("Rate");ax.set_title("Target-Prior Operating Point");ax.legend(frameon=False);ax.grid(axis="y",alpha=.25);bold_ticks(ax);save_fig(fig,figs/"FIG_Q1_BIOFUSION_SENS_SPEC");plt.close(fig)
 # 5
 fig,ax=plt.subplots(figsize=(10.5,6));ax.boxplot([pair[f"{b}_threshold"] for b in ("HIST","M0","M1")],labels=[LABEL[b] for b in ("HIST","M0","M1")],showmeans=True);ax.set_ylabel("Nested target-prior threshold");ax.set_title("Decision-Threshold Stability");ax.grid(axis="y",alpha=.25);bold_ticks(ax);save_fig(fig,figs/"FIG_Q1_BIOFUSION_THRESHOLDS");plt.close(fig)
 # 6
 top=freq.head(20).iloc[::-1];fig,ax=plt.subplots(figsize=(11,8));yy=np.arange(len(top));ax.barh(yy,top.selected_folds);ax.set_yticks(yy,[f"{int(i)} | {n}" for i,n in zip(top.fusion_index,top.feature_name)]);ax.set_xlabel("Selected outer folds (of 25)");ax.set_title("Most Stable Residual Features in BioFusion700")
 for y,v in enumerate(top.selected_folds):ax.text(v+.2,y,str(int(v)),va="center",fontweight="bold")
 ax.grid(axis="x",alpha=.25);bold_ticks(ax);save_fig(fig,figs/"FIG_Q1_BIOFUSION_FEATURE_STABILITY");plt.close(fig)
 # 7
 fig,ax=plt.subplots(figsize=(9.6,5.8));vals=can.max_abs_probability_delta.to_numpy();x=np.arange(len(vals));bars=ax.bar(x,vals);ax.set_xticks(x,["Repeat","Mix-1","Mix-2","Mix-3"]);ax.set_ylabel("Maximum |Δ probability|");ax.set_title("TabPFN Row-Order Diagnostic")
 for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v,f"{v:.5f}",ha="center",va="bottom",fontweight="bold")
 ax.grid(axis="y",alpha=.25);bold_ticks(ax);save_fig(fig,figs/"FIG_Q1_TABPFN_ROW_ORDER_DIAGNOSTIC");plt.close(fig)
 manifest=[]
 for f in sorted(out.rglob("*")):
  if f.is_file():manifest.append({"path":str(f.relative_to(root)),"bytes":f.stat().st_size,"sha256":sha256_file(f)})
 p=out/"Q1_ASSET_MANIFEST.csv"
 if p.exists():p.unlink()
 atomic_csv(p,pd.DataFrame(manifest))
 print("ATTEMPT5 BIOFUSION700 Q1 ASSETS: PASS");print("PNG: 600 DPI | PDF/SVG: vector | typography: bold/readable");print("Decision:",s["decision"]);return 0
if __name__=="__main__":raise SystemExit(main())
