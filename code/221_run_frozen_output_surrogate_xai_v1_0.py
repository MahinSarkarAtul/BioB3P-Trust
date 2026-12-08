#!/usr/bin/env python3
from __future__ import annotations
from pathlib import Path
import argparse, json, time, sys, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import attempt5_final_frozen_surrogate_common_v1_0 as C

try:
    import xgboost as xgb
except Exception as e:
    raise RuntimeError("xgboost is required for the final frozen-output surrogate route.") from e

FAMILIES=["AAC","DPC","CTDC","CTDT","CTDD","PAAC","QSOrder","APAAC","GAAC","Moran","Geary","ESM2"]

def commit_fold(outdir, seed, fold, fingerprint, metrics, family_df, feature_df):
    stem=f"seed_{seed:04d}_fold_{fold:02d}"
    mpath=outdir/"checkpoints"/f"{stem}.json"
    fpath=outdir/"fold_family"/f"{stem}.csv"
    tpath=outdir/"fold_feature"/f"{stem}.csv"
    C.atomic_write_text(fpath, family_df.to_csv(index=False))
    C.atomic_write_text(tpath, feature_df.to_csv(index=False))
    record={
        "version":C.VERSION,
        "config_fingerprint":fingerprint,
        "seed":seed,"fold":fold,
        "metrics":metrics,
        "family_csv":str(fpath.name),
        "family_csv_sha256":C.sha256_file(fpath),
        "feature_csv":str(tpath.name),
        "feature_csv_sha256":C.sha256_file(tpath),
    }
    C.atomic_json(mpath,record)
    return mpath

def valid_checkpoint(outdir, seed, fold, fingerprint):
    stem=f"seed_{seed:04d}_fold_{fold:02d}"
    mpath=outdir/"checkpoints"/f"{stem}.json"
    fpath=outdir/"fold_family"/f"{stem}.csv"
    tpath=outdir/"fold_feature"/f"{stem}.csv"
    if not (mpath.exists() and fpath.exists() and tpath.exists()):
        return None
    obj=json.loads(mpath.read_text())
    if obj.get("config_fingerprint")!=fingerprint:
        raise C.FinalInterpError(f"Checkpoint fingerprint mismatch: {mpath}")
    if obj.get("family_csv_sha256")!=C.sha256_file(fpath):
        raise C.FinalInterpError(f"Checkpoint family CSV hash mismatch: {fpath}")
    if obj.get("feature_csv_sha256")!=C.sha256_file(tpath):
        raise C.FinalInterpError(f"Checkpoint feature CSV hash mismatch: {tpath}")
    return obj

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args=ap.parse_args()
    root=Path(args.root).expanduser().resolve()
    outdir=root/C.RESULT_REL
    outdir.mkdir(parents=True, exist_ok=True)
    for d in ("checkpoints","fold_family","fold_feature"):
        (outdir/d).mkdir(parents=True, exist_ok=True)
    if not (root/C.LOCK_REL).exists():
        raise C.FinalInterpError("Intervention-XAI closure lock missing. Run stage 220 first.")
    C.install_signal_handlers()
    fingerprint=C.config_fingerprint(root)
    X=np.load(root/C.FUSION_REL, mmap_mode="r")
    if X.ndim!=2 or X.shape[1]!=2121:
        raise C.FinalInterpError(f"Expected fused matrix Nx2121, got {X.shape}")
    N=X.shape[0]
    names=C.read_feature_names(root/C.FEATURE_NAMES_REL)
    print("="*120)
    print("ATTEMPT5 FINAL FROZEN-OUTPUT SURROGATE INTERPRETABILITY v1.0")
    print(f"Rows/features                  : {N}/2121")
    print("Teacher targets                : frozen T4 inner-OOF -> frozen T4 outer probabilities")
    print("No TabPFN refit                : TRUE")
    print("No protected access            : TRUE")
    print("Claim semantics                : surrogate approximation only; NOT exact TabPFN intervention XAI")
    print("Ctrl+C                         : current fold commits, then safe exit")
    print("="*120)
    done=0
    for seed in C.SEEDS:
        for fold in C.FOLDS:
            ck=valid_checkpoint(outdir,seed,fold,fingerprint)
            if ck:
                done+=1
                m=ck["metrics"]
                print(f"REUSE [{done:02d}/25] seed={seed} fold={fold} | R2={m['r2']:.4f} | Spearman={m['spearman']:.4f} | MAE={m['mae']:.5f}")
                continue
            d=C.locate_fold_dir(root,seed,fold)
            meta=json.loads((d/"T4.json").read_text())
            z=np.load(d/"T4.npz",allow_pickle=False)
            zs=np.load(d/"T4_STATE.npz",allow_pickle=False)
            val_idx=np.asarray(z["outer_val_indices"],dtype=np.int64)
            y_val=np.asarray(z["outer_probabilities"],dtype=np.float64)
            inner=np.asarray(zs["inner_oof"],dtype=np.float64)
            inner_done=np.asarray(zs["inner_done"])
            if not np.all(inner_done==1):
                raise C.FinalInterpError(f"Incomplete frozen inner OOF state for seed={seed} fold={fold}")
            mask=np.ones(N,dtype=bool); mask[val_idx]=False
            tr_idx=np.flatnonzero(mask)
            if len(tr_idx)!=len(inner):
                raise C.FinalInterpError(f"Train row count mismatch seed={seed} fold={fold}: complement={len(tr_idx)} inner_oof={len(inner)}")
            sel=np.asarray(meta["selected_source_indices"],dtype=np.int64)
            sel_names=[str(x) for x in meta["selected_feature_names"]]
            if len(sel)!=700 or len(sel_names)!=700:
                raise C.FinalInterpError(f"Expected 700 selected features seed={seed} fold={fold}")
            if not np.all(np.isfinite(inner)) or not np.all(np.isfinite(y_val)):
                raise C.FinalInterpError(f"Non-finite frozen teacher probabilities seed={seed} fold={fold}")
            Xtr=np.asarray(X[tr_idx][:,sel],dtype=np.float32)
            Xva=np.asarray(X[val_idx][:,sel],dtype=np.float32)
            rs=100000+seed*10+fold
            model=xgb.XGBRegressor(
                objective="reg:squarederror",
                n_estimators=220,max_depth=4,learning_rate=0.05,
                min_child_weight=1.0,subsample=1.0,colsample_bytree=1.0,
                reg_lambda=1.0,reg_alpha=0.0,tree_method="hist",
                n_jobs=1,random_state=rs,verbosity=0
            )
            t0=time.time()
            model.fit(Xtr,inner)
            pred=np.asarray(model.predict(Xva),dtype=np.float64)
            pred=np.clip(pred,0.0,1.0)
            mae=float(mean_absolute_error(y_val,pred))
            rmse=float(mean_squared_error(y_val,pred)**0.5)
            r2=float(r2_score(y_val,pred))
            sp=float(spearmanr(y_val,pred).statistic)
            pe=float(pearsonr(y_val,pred).statistic)
            maxabs=float(np.max(np.abs(y_val-pred)))
            # Native XGBoost SHAP contributions for the surrogate itself.
            contrib=model.get_booster().predict(xgb.DMatrix(Xva), pred_contribs=True)
            if contrib.shape!=(len(val_idx),701):
                raise C.FinalInterpError(f"Unexpected pred_contribs shape: {contrib.shape}")
            shap=contrib[:,:700]
            absmean=np.mean(np.abs(shap),axis=0)
            signedmean=np.mean(shap,axis=0)
            fams=[C.family_from_source_index(int(i),n) for i,n in zip(sel,sel_names)]
            feature_df=pd.DataFrame({
                "seed":seed,"fold":fold,
                "source_index":sel,
                "feature_name":sel_names,
                "family":fams,
                "selected":1,
                "surrogate_abs_shap_mean":absmean,
                "surrogate_signed_shap_mean":signedmean,
            })
            fam_df=(feature_df.groupby("family",as_index=False)
                    .agg(selected_features=("selected","sum"),
                         abs_shap_sum=("surrogate_abs_shap_mean","sum"),
                         signed_shap_sum=("surrogate_signed_shap_mean","sum")))
            fam_df["seed"]=seed; fam_df["fold"]=fold
            fam_df["abs_shap_share"]=fam_df["abs_shap_sum"]/fam_df["abs_shap_sum"].sum()
            # ensure every family appears
            fam_df=(pd.DataFrame({"family":FAMILIES}).merge(fam_df,on="family",how="left"))
            fam_df["seed"]=fam_df["seed"].fillna(seed).astype(int)
            fam_df["fold"]=fam_df["fold"].fillna(fold).astype(int)
            for col in ("selected_features","abs_shap_sum","signed_shap_sum","abs_shap_share"):
                fam_df[col]=fam_df[col].fillna(0)
            metrics={
                "mae":mae,"rmse":rmse,"r2":r2,"spearman":sp,"pearson":pe,
                "max_abs_error":maxabs,
                "train_rows":int(len(tr_idx)),"val_rows":int(len(val_idx)),
                "elapsed_seconds":float(time.time()-t0),
                "teacher":"frozen_inner_oof_to_frozen_outer_probability",
            }
            commit_fold(outdir,seed,fold,fingerprint,metrics,fam_df,feature_df)
            done+=1
            print(f"PASS  [{done:02d}/25] seed={seed} fold={fold} | R2={r2:.4f} | Spearman={sp:.4f} | MAE={mae:.5f} | {metrics['elapsed_seconds']/60:.1f} min", flush=True)
            if C.STOP_REQUESTED:
                print("="*120)
                print("SAFE STOP COMPLETE. Current fold committed. Rerun the same command to resume.")
                print("="*120)
                return 130
    print("="*120)
    print("ALL 25 FROZEN-OUTPUT SURROGATE FOLDS COMPLETE")
    print("Next: automatic Q1 analysis stage.")
    print("="*120)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
