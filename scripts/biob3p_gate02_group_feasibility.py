#!/usr/bin/env python3
"""CPU-only development grouping preflight; no model fitting or protected data access."""
import argparse, csv, hashlib, json, re, tempfile
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

MANIFEST = 'cache/stage4b1_richrep_v1_1/B_PRIMARY_DEVELOPMENT_MANIFEST.csv'
LOCK = 'cache/stage4b3b_esm650_v1/ESM650_CACHE_RUN_LOCK.json'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load_manifest(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader=csv.DictReader(f); rows=list(reader); fields=reader.fieldnames or []
    def choose(names):
        for n in names:
            for f in fields:
                if f.strip().lower()==n: return f
        raise ValueError(f'No recognized column among {names}; available columns: {fields}')
    seqcol=choose(['canonical_sequence','sequence','seq','peptide_sequence','sequence_canonical','canonical_seq','peptide'])
    labcol=choose(['label','y','target','class','binary_label','label_binary'])
    seq=[''.join(r[seqcol].split()).upper() for r in rows]
    def label(v):
        v=v.strip().lower()
        if v in ('1','1.0','positive','pos','bbbp','true'): return 1
        if v in ('0','0.0','negative','neg','non-bbbp','non_bbbp','false'): return 0
        raise ValueError(f'Unknown label: {v!r}')
    y=np.array([label(r[labcol]) for r in rows],dtype=np.int8)
    if len(seq)!=7121 or len(set(seq))!=7121 or Counter(y)!={0:6780,1:341}:
        raise ValueError(f'Development cohort mismatch: n={len(seq)}, unique={len(set(seq))}, classes={Counter(y)}')
    if any(not re.fullmatch('[ACDEFGHIKLMNPQRSTVWY]{5,50}',s) for s in seq): raise ValueError('Invalid canonical sequence')
    return seq,y,seqcol,labcol

def groups80(seq, align):
    n=len(seq); parent=list(range(n)); size=[1]*n; merges=checked=skipped=0
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    order=sorted(range(n),key=lambda i:(len(seq[i]),i))
    for k,i in enumerate(order):
        a=seq[i]; la=len(a)
        for j in order[k+1:]:
            b=seq[j]
            if 5*la < 4*len(b): break # upper bound on full-alignment identity
            u,v=find(i),find(j)
            if u==v: skipped+=1; continue
            matches,length=align(a,b); checked+=1
            if length<=0: raise ValueError('Invalid alignment length')
            if 5*matches>=4*length:
                if size[u]<size[v]: u,v=v,u
                parent[v]=u; size[u]+=size[v]; merges+=1
        if (k+1)%1000==0: print(f'Grouping: {k+1}/{n} sequences processed',flush=True)
    roots=[find(i) for i in range(n)]
    mapping={r:k for k,r in enumerate(sorted(set(roots)))}
    return np.array([mapping[r] for r in roots]),dict(alignments_evaluated=checked,same_component_pairs_skipped=skipped,component_merges=merges)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); a=p.parse_args(); root=a.root.resolve()
    seq,y,sc,lc=load_manifest(root/MANIFEST)
    mh=sha(root/MANIFEST); lock=json.loads((root/LOCK).read_text()); match=mh==lock.get('manifest_sha256')
    print(f'Development cohort: {len(y)}; positives={int(y.sum())}; manifest SHA match={match}',flush=True)
    if not match: print('NOTE: raw manifest hash differs from ESM cache lock; resolve row provenance before fitting. Group feasibility remains sequence-only.',flush=True)
    try: import parasail
    except ImportError: raise SystemExit('STOP: parasail is not installed in this environment. No packages changed.')
    def align(x,z):
        r=parasail.nw_stats_scan_16(x,z,10,1,parasail.blosum62)
        if r.saturated: raise RuntimeError('Alignment saturated')
        return int(r.matches),int(r.length)
    if align('ACDEF','ACDEF')!=(5,5): raise RuntimeError('Alignment smoke test failed')
    g,counts=groups80(seq,align)
    fold_rows=[]; inner_rows=[]; summaries=[]; ok=True
    X=np.zeros((len(y),1),dtype=np.int8)
    def check(tr,va):
        if set(g[tr]) & set(g[va]): raise RuntimeError('Group overlap')
        return bool(len(set(y[tr]))==2 and len(set(y[va]))==2)
    outer=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=101)
    for f,(tr,va) in enumerate(outer.split(X,y,g),1):
        good=check(tr,va); ok &= good
        fold_rows.extend((int(i),f) for i in va)
        inner=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=101+10000*f+17)
        inner_summary=[]
        for k,(it,iv) in enumerate(inner.split(X[tr],y[tr],g[tr]),1):
            a1,b1=tr[it],tr[iv]; ok &= check(a1,b1)
            inner_rows.extend((f,int(i),k) for i in b1)
            inner_summary.append({'fold':k,'validation_n':len(b1),'validation_positive':int(y[b1].sum()),'training_positive':int(y[a1].sum())})
        summaries.append({'outer_fold':f,'validation_n':len(va),'validation_positive':int(y[va].sum()),'training_positive':int(y[tr].sum()),'validation_groups':len(set(g[va])),'inner':inner_summary})
    assert sorted(i for i,_ in fold_rows)==list(range(len(y)))
    sizes=Counter(g.tolist()); pos_groups=len(set(g[y==1])); neg_groups=len(set(g[y==0])); out=Path(tempfile.mkdtemp(prefix='BioB3P_Gate02_',dir=root/'results'))
    def write(name,header,rows):
        with (out/name).open('x',newline='') as f: w=csv.writer(f); w.writerow(header); w.writerows(rows)
    write('groups.csv',['row_index','sequence_sha256','label','group'],((i,hashlib.sha256(s.encode()).hexdigest(),int(y[i]),int(g[i])) for i,s in enumerate(seq)))
    write('outer_folds.csv',['row_index','outer_fold'],sorted(fold_rows)); write('inner_folds.csv',['outer_fold','row_index','inner_fold'],sorted(inner_rows))
    report={'status':'GROUP_SPLIT_FEASIBLE' if ok else 'GROUP_SPLIT_INFEASIBLE','model_fitting_performed':False,'protected_data_read':False,'manifest_sha256':mh,'esm_lock_manifest_hash_matches':match,'manifest_columns':[sc,lc],'parasail_version':getattr(parasail,'__version__','unknown'),'rule':'NW BLOSUM62 gap open 10 extend 1, parasail stats-selected global alignment matches / all alignment columns >= 0.80; connected components; not maximum over alternative alignments','seed':101,'outer_folds':5,'inner_folds':3,'groups':len(sizes),'positive_bearing_groups':pos_groups,'negative_bearing_groups':neg_groups,'largest_group':max(sizes.values()),'singletons':sum(v==1 for v in sizes.values()),**counts,'folds':summaries,'note':'Feasibility only: both classes present and no group overlap. Audit balance and minimum class sizes before approving any fit.'}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2)); print('OUTPUT:',out)

if __name__=='__main__': main()
