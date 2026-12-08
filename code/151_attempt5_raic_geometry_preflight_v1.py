#!/usr/bin/env python3
"""Development-only retrieval geometry/integrity preflight; no predictive model scoring."""
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
import attempt5_raic_common_v1 as R


def deterministic_cohort(rows, y, n_per_class=32):
    rows=np.asarray(rows,int); y=np.asarray(y,int)
    out=[]
    for c in (1,0):
        cand=rows[y[rows]==c]
        keys=np.array([int(R.sha256_text(f'raic-geometry|{int(i)}')[:16],16) for i in cand],dtype=object)
        order=np.argsort(keys,kind='mergesort')[:min(n_per_class,len(cand))]
        out.extend(map(int,cand[order]))
    return np.asarray(out,int)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=R.ROOT_DEFAULT); ap.add_argument('--seed',type=int,default=101); ap.add_argument('--fold',type=int,default=1); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: R.pure_self_test(); print('ATTEMPT5 RAIC GEOMETRY SELF-TEST: PASS'); return 0
    root=a.root.expanduser().resolve(); protocol=R.load_protocol(root); bio,b,env,ckpt=R.load_bio(root)
    tr,va=R.fold_indices(b,a.seed,a.fold); q=deterministic_cohort(va,b.y,32)
    prep=R.prepare_retrieval_views(bio,b,tr,q,R.stable_seed(a.seed,a.fold,7701))
    pos,neg,stats=R.retrieve_balanced(prep,b.y[tr],tr,q)
    nat=R.natural_neighbor_diagnostic(prep,b.y[tr],tr,q)
    df=stats.merge(nat,on='query_row_index',validate='one_to_one')
    seq=b.manifest.canonical_sequence.astype(str).to_numpy(); sha=b.manifest.sequence_sha256.astype(str).to_numpy(); man=b.manifest.set_index('row_index')
    rec=[]
    exact_hash_overlap=0
    for j,qr in enumerate(map(int,q)):
        pg=tr[pos[j]]; ng=tr[neg[j]]; sel=np.r_[pg,ng]
        if any(sha[qr]==sha[i] for i in sel): exact_hash_overlap+=1
        sims=[R.normalized_edit_similarity(seq[qr],seq[int(i)]) for i in sel]
        ps=[R.normalized_edit_similarity(seq[qr],seq[int(i)]) for i in pg]
        ns=[R.normalized_edit_similarity(seq[qr],seq[int(i)]) for i in ng]
        rec.append({'query_row_index':qr,'row_id':str(man.loc[qr,'row_id']),'label':int(b.y[qr]),
                    'max_normalized_edit_similarity_selected':float(max(sims)),
                    'max_normalized_edit_similarity_positive':float(max(ps)),
                    'max_normalized_edit_similarity_negative':float(max(ns)),
                    'mean_normalized_edit_similarity_selected':float(np.mean(sims))})
    df=df.merge(pd.DataFrame(rec),on='query_row_index',validate='one_to_one')
    R.atomic_csv(root/R.GEOMETRY_CSV_REL,df)
    summary={
        'stage':R.STAGE,'version':R.VERSION,'status':'PASS','completed_local':datetime.now().astimezone().isoformat(timespec='seconds'),
        'protocol_lock_payload_sha256':protocol['lock_payload_sha256'],'protected_benchmark_accessed':False,
        'seed':int(a.seed),'outer_fold':int(a.fold),'query_n':int(len(q)),'query_positive':int(np.sum(b.y[q]==1)),'query_negative':int(np.sum(b.y[q]==0)),
        'exact_sequence_hash_overlap_selected_neighbors':int(exact_hash_overlap),
        'mean_natural_positive_fraction':float(df.natural_positive_fraction.mean()),
        'median_natural_positive_fraction':float(df.natural_positive_fraction.median()),
        'mean_positive_view_topk_jaccard':float(df.positive_view_topk_jaccard.mean()),
        'mean_negative_view_topk_jaccard':float(df.negative_view_topk_jaccard.mean()),
        'mean_mi_support_margin':float(df.mi_support_margin.mean()),'mean_esm_support_margin':float(df.esm_support_margin.mean()),
        'max_selected_normalized_edit_similarity':float(df.max_normalized_edit_similarity_selected.max()),
        'interpretation_guardrail':'normalized edit similarity is a diagnostic, not sequence identity and not a homology percentage',
        'scientific_performance_evaluated':False,
        'artifact_sha256':{str(R.GEOMETRY_CSV_REL):R.sha256_file(root/R.GEOMETRY_CSV_REL)},
    }
    if exact_hash_overlap!=0: raise R.RAICError('Exact-sequence retrieval leakage detected')
    summary['summary_payload_sha256']=R.canonical_hash(summary); R.atomic_json(root/R.GEOMETRY_AUDIT_REL,summary)
    print('='*100); print('ATTEMPT5 RAIC GEOMETRY PREFLIGHT: PASS'); print('queries:',len(q)); print('mean natural positive fraction:',summary['mean_natural_positive_fraction']); print('max normalized-edit diagnostic:',summary['max_selected_normalized_edit_similarity']); print('NO PREDICTIVE PERFORMANCE WAS USED'); return 0
if __name__=='__main__': raise SystemExit(main())
