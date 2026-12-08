#!/usr/bin/env python3
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np,pandas as pd
import attempt5_deployment_challenge_common_v1 as c
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=c.ROOT_DEFAULT);ap.add_argument("--input",type=Path,default=None);a=ap.parse_args();root=a.root.expanduser().resolve()
 inp=(a.input.expanduser().resolve() if a.input else root/c.CHALLENGE_INPUT_REL);df=pd.read_csv(c.require(inp,"challenge raw CSV"));c.validate_challenge_schema(df)
 lock=c.read_json(c.require(root/c.DEPLOY_LOCK_REL));c.verify_self_hash(lock,"lock_payload_sha256")
 _,_,_,b=c.load_parent(root)
 df=df.copy();df["canonical_sequence"]=df.sequence.astype(str).map(c.canonicalize);df["sequence_sha256"]=df.canonical_sequence.map(c.sequence_sha)
 df["length"]=df.canonical_sequence.str.len();df["canonical_aa"]=df.canonical_sequence.map(lambda s:set(s).issubset(set(c.AA20)))
 # Fail on conflicting evidence categories for identical sequences.
 conflicts=df.groupby("canonical_sequence").evidence_category.nunique()
 bad=conflicts[conflicts>1]
 if len(bad):raise c.StageError(f"Conflicting evidence categories for {len(bad)} duplicate sequence(s); resolve manually before lock")
 devset=set(b.manifest.canonical_sequence.astype(str));devmap=dict(zip(b.manifest.canonical_sequence.astype(str),b.manifest.row_id.astype(str)))
 df["exact_development_overlap"]=df.canonical_sequence.isin(devset);df["development_overlap_row_id"]=df.canonical_sequence.map(devmap).fillna("")
 # Provenance-family guardrail avoids intentionally re-predicting benchmark genealogy.
 src=(df.source_name.astype(str)+" "+df.source_reference.astype(str)).str.lower()
 df["forbidden_benchmark_lineage"]=src.map(lambda x:any(t in x for t in c.FORBIDDEN_SOURCE_TOKENS))
 # Validate evidence claims.
 for r in df.itertuples(index=False):
  cat=str(r.evidence_category);bb=str(r.bbbp_evidence_status).strip().upper();cp=str(r.cpp_evidence_status).strip().upper()
  if cat!="EXCLUDE" and (not str(r.source_reference).strip() or not str(r.evidence_basis).strip()):
   raise c.StageError(f"{r.challenge_id}: non-excluded row requires source_reference and evidence_basis")
  if cat=="HARD_NEGATIVE_CONFIRMED" and bb!="NEGATIVE_CONFIRMED":
   raise c.StageError(f"{r.challenge_id}: HARD_NEGATIVE_CONFIRMED requires bbbp_evidence_status=NEGATIVE_CONFIRMED")
  if cat=="CPP_CHALLENGE_ONLY" and cp not in {"CPP_CONFIRMED","CPP_REPORTED"}:
   raise c.StageError(f"{r.challenge_id}: CPP_CHALLENGE_ONLY requires CPP_CONFIRMED or CPP_REPORTED")
 # Effective exclusion rules.
 reasons=[];eff=[]
 for r in df.itertuples(index=False):
  why=[]
  if str(r.evidence_category)=="EXCLUDE":why.append(str(r.exclude_reason).strip() or "USER_CURATED_EXCLUDE")
  if not bool(r.canonical_aa):why.append("NONCANONICAL_RESIDUE")
  if not (5<=int(r.length)<=50):why.append("LENGTH_OUTSIDE_5_50")
  if bool(r.exact_development_overlap):why.append("EXACT_DEVELOPMENT_OVERLAP")
  if bool(r.forbidden_benchmark_lineage):why.append("FORBIDDEN_BENCHMARK_LINEAGE")
  eff.append("EXCLUDE" if why else str(r.evidence_category));reasons.append(";".join(why))
 df["effective_category"]=eff;df["effective_exclude_reason"]=reasons
 # Deterministic exact-duplicate representation among still eligible rows.
 df["analysis_representative"]=False;df["duplicate_group_size"]=df.groupby("sequence_sha256").challenge_id.transform("size").astype(int)
 for h,g in df[df.effective_category!="EXCLUDE"].groupby("sequence_sha256",sort=True):
  chosen=sorted(g.challenge_id.astype(str))[0];df.loc[df.challenge_id.astype(str)==chosen,"analysis_representative"]=True
  for ix in g.index:
   if str(df.loc[ix,"challenge_id"])!=chosen:
    df.loc[ix,"effective_category"]="EXCLUDE";df.loc[ix,"effective_exclude_reason"]="EXACT_CHALLENGE_DUPLICATE_NONREPRESENTATIVE"
 # Support is sequence-only and is allowed before prediction.
 eligible=df[df.analysis_representative & (df.effective_category!="EXCLUDE")].copy()
 if len(eligible)==0:raise c.StageError("No eligible challenge representatives")
 ni,sim=c.challenge_support(b.manifest.canonical_sequence.astype(str).to_numpy(),eligible.canonical_sequence.astype(str).to_numpy())
 q=lock["deployment_support"]
 eligible["nearest_development_row_index"]=ni;eligible["nearest_development_row_id"]=b.manifest.iloc[ni].row_id.astype(str).to_numpy()
 eligible["support_similarity"]=sim;eligible["deployment_support_stratum"]=[c.deployment_stratum(v,q) for v in sim]
 support_map=eligible.set_index("challenge_id")[["nearest_development_row_index","nearest_development_row_id","support_similarity","deployment_support_stratum"]]
 for col in support_map.columns:df[col]=df.challenge_id.map(support_map[col])
 analysis=df[df.analysis_representative & (df.effective_category!="EXCLUDE")].copy()
 c.atomic_csv(root/c.CHALLENGE_AUDITED_REL,df);c.atomic_csv(root/c.CHALLENGE_ANALYSIS_REL,analysis)
 audit={"stage":c.STAGE,"status":"PASS","created_local":datetime.now().astimezone().isoformat(timespec="seconds"),"raw_input_path":str(inp),"raw_input_sha256":c.sha256_file(inp),"rows_raw":len(df),"analysis_rows":len(analysis),"hard_negative_confirmed":int((analysis.effective_category=="HARD_NEGATIVE_CONFIRMED").sum()),"cpp_challenge_only":int((analysis.effective_category=="CPP_CHALLENGE_ONLY").sum()),"excluded_rows":int((df.effective_category=="EXCLUDE").sum()),"exact_development_overlap_rows":int(df.exact_development_overlap.sum()),"forbidden_benchmark_lineage_rows":int(df.forbidden_benchmark_lineage.sum()),"model_predictions_accessed":False,"protected_benchmark_accessed":False}
 c.atomic_json(root/c.CHALLENGE_CORPUS_AUDIT_REL,audit)
 print("ATTEMPT5 HARD-NEGATIVE/CPP CORPUS AUDIT: PASS")
 print(f"Raw rows                  : {len(df)}")
 print(f"Analysis representatives  : {len(analysis)}")
 print(f"HARD_NEGATIVE_CONFIRMED   : {audit['hard_negative_confirmed']}")
 print(f"CPP_CHALLENGE_ONLY        : {audit['cpp_challenge_only']}")
 print(f"Excluded                  : {audit['excluded_rows']}")
 print(f"Exact development overlap : {audit['exact_development_overlap_rows']} -> EXCLUDED")
 print("Model predictions         : NOT ACCESSED")
 print("Protected benchmark       : NOT ACCESSED")
if __name__=="__main__":main()
