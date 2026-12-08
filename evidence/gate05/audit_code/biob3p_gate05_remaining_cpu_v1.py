#!/usr/bin/env python3
"""Post-hoc audit only. No model loading, fitting, protected rescoring or data modifications."""
import argparse, hashlib, json, os, re, tempfile, zipfile
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef
MAN='cache/stage4b1_richrep_v1_1/B_PRIMARY_DEVELOPMENT_MANIFEST.csv'
MH='8193da1c795e95bec80df34dc71a2b1da1db468b2f8291fbac394740964e5d19'
P='results/attempt5_protected_85x85_once_v1/'
PH='d9f0db67c890988e60ad908be9552eb45f3990ce8602319d5c6b7fd3a459aae2'
TAU=0.050780270248651505
B=10000
SEED=20261208

def check(c,msg):
    if not c: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()
def js(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def csv(p,x):pd.DataFrame(x).to_csv(p,index=False)
def seqsha(s):return hashlib.sha256(s.encode()).hexdigest()

def align(a,b,ps):
    r=ps.nw_trace_scan_16(a,b,10,1,ps.blosum62)
    check(not r.saturated,'Saturated alignment')
    q,t=r.traceback.query,r.traceback.ref
    if isinstance(q,bytes):q=q.decode()
    if isinstance(t,bytes):t=t.decode()
    check(len(q)==len(t)>0 and q.replace('-','')==a and t.replace('-','')==b,'Invalid global traceback')
    pairs=sum(x!='-' and y!='-' for x,y in zip(q,t));m=sum(x==y and x!='-' for x,y in zip(q,t))
    return (m/len(q),int(r.score),pairs/len(a),pairs/len(b),m,len(q))

def similarity(dev,prot,ps):
    rows=[]; seq=dev.canonical_sequence.tolist(); labels=dev.label.to_numpy(int)
    for i,s in enumerate(prot.canonical_sequence):
        best={}
        for j,t in enumerate(seq):
            ident,score,qc,tc,m,L=align(s,t,ps)
            # Deterministic tie-breaking: identity/score, then bidirectional coverage, then manifest order.
            for subset in ('any',str(labels[j])):
                for kind,key in [('max_identity',(ident,score,min(qc,tc),-j)),('max_score',(score,ident,min(qc,tc),-j))]:
                    k=subset+'_'+kind
                    if k not in best or key>best[k][0]:best[k]=(key,(j,ident,score,qc,tc,m,L))
                if min(qc,tc)>=.8:
                    k=subset+'_coverage80_max_identity';key=(ident,score,min(qc,tc),-j)
                    if k not in best or key>best[k][0]:best[k]=(key,(j,ident,score,qc,tc,m,L))
        row={'protected_row_index':int(prot.protected_row_index.iloc[i]),'label':int(prot.label.iloc[i]),'predicted_positive':int(prot.predicted_positive.iloc[i]),'probability':float(prot.ensemble_probability.iloc[i])}
        for k,(_,v) in best.items():
            j,ident,score,qc,tc,m,L=v
            for name,value in zip(('dev_row_index','identity','score','query_coverage','target_coverage','matches','alignment_columns'),v):row[k+'_'+name]=value
        rows.append(row)
        if (i+1)%20==0:print(f'PROTECTED_ALIGNMENT {i+1}/{len(prot)}',flush=True)
    return pd.DataFrame(rows)

def protected_groups(seqs,ps):
    p=list(range(len(seqs)))
    def find(i):
        while p[i]!=i:p[i]=p[p[i]];i=p[i]
        return i
    for i,a in enumerate(seqs):
        for j in range(i):
            if align(a,seqs[j],ps)[0]>=.8:p[find(i)]=find(j)
    return np.unique([find(i) for i in range(len(seqs))],return_inverse=True)[1]

def rate_stats(y,d,w):
    tp=w[(y==1)&(d==1)].sum();fn=w[(y==1)&(d==0)].sum()
    # This helper is intentionally one-dimensional; vectorized resampling below uses matrix products.
    tn=w[(y==0)&(d==0)].sum();fp=w[(y==0)&(d==1)].sum()
    return int(tp),int(tn),int(fp),int(fn)
def cluster_analysis(x,g):
    y=x.label.to_numpy(int);d=x.predicted_positive.to_numpy(int);p=x.probability.to_numpy(float);n=len(y);k=int(g.max())+1
    rng=np.random.default_rng(SEED);w=rng.multinomial(k,np.full(k,1/k),size=B)[:,g]
    out=[]
    for basis in ('any_max_score_identity','any_max_identity_identity','any_coverage80_max_identity_identity'):
        v=x[basis].to_numpy(float) if basis in x else np.full(n,np.nan)
        for label,m in [('all',np.ones(n,bool)),('<0.60',v<.6),('0.60–<0.80',(v>=.6)&(v<.8)),('0.80–<0.90',(v>=.8)&(v<.9)),('>=0.90',v>=.9),('no_eligible_neighbor',np.isnan(v))]:
            if not m.any():continue
            yy=y[m];dd=d[m]; ww=w[:,m]; tp,tn,fp,fn=rate_stats(yy,dd,np.ones(m.sum(),int));pos=tp+fn;neg=tn+fp
            row=dict(basis=basis,stratum=label,n=int(m.sum()),positive=pos,negative=neg,groups=int(len(np.unique(g[m]))),tp=tp,tn=tn,fp=fp,fn=fn,correct=tp+tn)
            for name,hit,den in [('sensitivity',(yy==1)&(dd==1),yy==1),('specificity',(yy==0)&(dd==0),yy==0),('accuracy',yy==dd,np.ones(len(yy),bool))]:
                num=ww@hit.astype(int); denom=ww@den.astype(int); valid=denom>0; vals=num[valid]/denom[valid]; denom_n=int(den.sum());ng=len(np.unique(g[m][den]));row[name]=float(hit.sum()/denom_n) if denom_n else None;row[name+'_class_groups']=ng;row[name+'_valid_draws']=int(valid.sum());
                # Sparse groups cannot support meaningful cluster CIs; retain point counts instead.
                lo,hi=np.quantile(vals,[.025,.975]) if ng>=5 and valid.sum()>=.95*B else (None,None)
                row[name+'_lo']=lo;row[name+'_hi']=hi
            out.append(row)
    return out

def overall_cluster_ci(y,d,p,g):
    rng=np.random.default_rng(SEED);k=int(g.max())+1;weights=rng.multinomial(k,np.full(k,1/k),size=B)[:,g];vals=[]
    for w in weights:
        tp,tn,fp,fn=rate_stats(y,d,w)
        if not (tp+fn and tn+fp):continue
        se=tp/(tp+fn);sp=tn/(tn+fp);den=float(tp+fp)*float(tp+fn)*float(tn+fp)*float(tn+fn)
        vals.append([ (tp*tn-fp*fn)/np.sqrt(den) if den else 0.,roc_auc_score(y,p,sample_weight=w),average_precision_score(y,p,sample_weight=w),se,sp,(se+sp)/2 ])
    v=np.array(vals); names=['mcc','auroc','auprc','sensitivity','specificity','balanced_accuracy'];tp,tn,fp,fn=rate_stats(y,d,np.ones(len(y),int));se=tp/(tp+fn);sp=tn/(tn+fp);points=[matthews_corrcoef(y,d),roc_auc_score(y,p),average_precision_score(y,p),se,sp,(se+sp)/2]
    return [dict(metric=name,point=float(points[i]),lower=float(np.quantile(v[:,i],.025)) if k>=5 and len(v)>=.95*B else None,upper=float(np.quantile(v[:,i],.975)) if k>=5 and len(v)>=.95*B else None,valid_draws=len(v),groups=k) for i,name in enumerate(names)]

def calibration(y,p):
    q=np.clip(p,1e-15,1-1e-15); edges=np.linspace(0,1,11); bins=[];ece=0.
    for i in range(10):
        m=(p>=edges[i])&((p<edges[i+1]) if i<9 else (p<=edges[i+1]));n=int(m.sum()); obs=float(y[m].mean()) if n else None;mp=float(p[m].mean()) if n else None
        if n:ece+=n/len(y)*abs(obs-mp)
        bins.append(dict(bin=i,lo=edges[i],hi=edges[i+1],n=n,positive=int(y[m].sum()),mean_probability=mp,observed_rate=obs))
    return dict(brier=float(np.mean((p-y)**2)),log_loss=float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))),ece_10bin=ece),bins

def history(root,out):
    expected=js(Path(__file__).with_name('historical_hashes.json')); inventory=[]; dest=out/'historical';dest.mkdir()
    for rel,h in expected.items():
        p=root/rel; status='MISSING' if not p.is_file() else ('MATCH' if sha(p)==h else 'DIFFERS_FROM_ARCHIVE')
        inventory.append(dict(path=rel,archive_sha256=h,local_sha256=sha(p) if p.is_file() else None,status=status))
        if status=='MATCH':
            # Preserve small tables/locks/audits, not raw historic OOF files or sequence manifests.
            if p.stat().st_size<300000 and not any(k in p.name for k in ('MANIFEST.csv','SEQUENCE_MAP','OOF_PREDICTIONS')):
                q=dest/rel;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(p.read_bytes())
    csv(out/'historical_inventory.csv',inventory)
    def verified(rel):
        p=root/rel;check(rel in expected and p.is_file() and sha(p)==expected[rel],f'Historical input not verified: {rel}');return p
    R='results/attempt5_final_anchor_reliability_v1/RELIABILITY_OOF_PREDICTIONS.csv';U='results/attempt5_final_anchor_uncertainty_v1/UNCERTAINTY_OOF_PREDICTIONS.csv';S='reports/attempt5_similarity_stratified_robustness_v1/TABLE_SIMILARITY_STRATUM_METRICS.csv';F='results/attempt5_frozen_surrogate_interpretability_v1_0/tables/TABLE_SURROGATE_FIDELITY_BY_FOLD.csv';D='audits/attempt5_xai_faithfulness_v1_1/historical_fidelity_census_v219/ATTEMPT5_XAI_ALL25_HISTORICAL_FIDELITY_CENSUS_v219.1.1.csv'
    notes=[]
    try:
        a=pd.read_csv(verified(R));check(len(a)==35605 and not a.duplicated(['seed','row_index']).any(),'Reliability OOF coverage');rows=[]
        for (s,f),b in a.groupby(['seed','outer_fold']):
            y=b.label.to_numpy(int)
            for col in ('raw_probability','source_temp_probability','target_shift_probability','target_temp_probability'):
                p=b[col].to_numpy(float);check(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid reliability probabilities');q=np.clip(p,1e-7,1-1e-7);w=np.where(y==1,.5/y.sum(),.5/(len(y)-y.sum())) if col.startswith('target') else np.ones(len(y))/len(y)
                rows.append(dict(seed=s,outer_fold=f,view=col,logloss=float(np.sum(w*(-y*np.log(q)-(1-y)*np.log1p(-q)))),brier=float(np.sum(w*(p-y)**2)),decision_disagreements=int(np.sum((p>=b[{'raw_probability':'D1_threshold_raw','source_temp_probability':'source_temp_threshold','target_shift_probability':'target_shift_threshold','target_temp_probability':'target_temp_threshold'}[col]].to_numpy(float))!=b.D1_pred_label.to_numpy(int)))))
        csv(out/'historical_reliability_recomputed.csv',rows)
    except (RuntimeError,KeyError,ValueError) as e:notes.append('Reliability: '+str(e))
    try:
        a=pd.read_csv(verified(U));check(len(a)==35605 and not a.duplicated(['seed','row_index']).any(),'Uncertainty OOF coverage');rows=[]
        for (s,f),b in a.groupby(['seed','outer_fold']):
            for level in (90,95):
                i0=b[f'conformal{level}_include_0'].to_numpy(int);i1=b[f'conformal{level}_include_1'].to_numpy(int);y=b.label.to_numpy(int);size=i0+i1;covered=np.where(y==1,i1,i0);check(np.array_equal(size,b[f'conformal{level}_set_size']) and np.array_equal(covered,b[f'conformal{level}_covered']),'Set mapping mismatch')
                rows.append(dict(seed=s,outer_fold=f,level=level,n=len(y),positive=int(y.sum()),negative=int((y==0).sum()),positive_covered=int(covered[y==1].sum()),negative_covered=int(covered[y==0].sum()),empty=int((size==0).sum()),singleton=int((size==1).sum()),full=int((size==2).sum())))
        csv(out/'historical_conformal_counts.csv',rows)
    except (RuntimeError,KeyError,ValueError) as e:notes.append('Uncertainty: '+str(e))
    try:
        a=pd.read_csv(verified(S));check(len(a)==100,'Support strata count');a['fnr']=a.fn/(a.fn+a.tp);a['fpr']=a.fp/(a.fp+a.tn);a.to_csv(out/'historical_support_rates.csv',index=False)
    except (RuntimeError,KeyError,ValueError) as e:notes.append('Support: '+str(e))
    try:
        a=pd.read_csv(verified(F));b=pd.read_csv(verified(D));check(len(a)==len(b)==25,'Fidelity fold count');save(out/'historical_xai_summary.json',dict(surrogate_fold_mean={c:float(a[c].mean()) for c in ['mae','max_abs_error','r2','rmse','pearson','spearman']},refit_folds_above_ceiling=int((b.max_abs_delta>b.parent_ceiling).sum()),refit_folds_with_decision_mismatch=int((b.d1_hard_mismatch_count>0).sum()),refit_total_mismatches=int(b.d1_hard_mismatch_count.sum()),refit_max_delta=float(b.max_abs_delta.max()),limitation='Fold-level surrogate summaries only; no row-level surrogate errors in the archived runner outputs. No new fitting.'))
    except (RuntimeError,KeyError,ValueError) as e:notes.append('XAI: '+str(e))
    return dict(matches=sum(i['status']=='MATCH' for i in inventory),missing=sum(i['status']=='MISSING' for i in inventory),different=sum(i['status']=='DIFFERS_FROM_ARCHIVE' for i in inventory),notes=notes)

def grouped(root,out):
    p=root/'results/BioB3P_Gate04_grouped_v1';r=js(p/'report.json');l=js(p/'lock.json');check(r['status']=='GROUPED_FIXED_COMPARISONS_COMPLETE' and sha(p/'lock.json')==r['lock_sha256'],'Gate04 lock')
    for n,h in r['output_sha256'].items():check(sha(p/n)==h,'Gate04 export drift: '+n)
    outer=pd.read_csv(p/'outer_oof.csv',float_precision='round_trip');inner=pd.read_csv(p/'inner_oof.csv',float_precision='round_trip')
    rows=[];select=[];count=0
    for branch in l['branches']:
        for f in range(1,6):
            for k in range(4):
                stem=p/f'{branch}_outer{f}_inner{k}';j=js(stem.with_suffix('.json'));npz=stem.with_suffix('.npz');check(sha(npz)==j['npz_sha256'] and j['lock_sha256']==r['lock_sha256'],'Gate04 checkpoint hash '+stem.name)
                with np.load(npz,allow_pickle=False) as z:
                    expected=(outer[(outer.branch==branch)&(outer.outer_fold==f)] if k==0 else inner[(inner.branch==branch)&(inner.outer_fold==f)&(inner.inner_fold==k)]).sort_values('row_index')
                    check(np.array_equal(z['validation_index'],expected.row_index.to_numpy(int)) and np.allclose(z['probabilities'],expected.probability.to_numpy(float),rtol=0,atol=1e-14),'Checkpoint/export mismatch '+stem.name)
                    scope=outer[(outer.branch==branch)&(outer.outer_fold!=f)] if k==0 else inner[(inner.branch==branch)&(inner.outer_fold==f)&(inner.inner_fold!=k)]
                    check(np.array_equal(z['train_index'],np.sort(scope.row_index.to_numpy(int))),'Checkpoint train rows mismatch '+stem.name)
                    s=z['selected_indices'];n=len(s);lim={'fusion_tabpfn':2121,'fusion_logistic':2121,'esm_tabpfn':1280,'rich_tabpfn':841,'length_logistic':1}[branch];check(n==(1 if lim==1 else 700) and len(np.unique(s))==n and np.all((s>=0)&(s<lim)),'Selector invalid '+stem.name)
                    if k==0:
                        for v in s:select.append(dict(branch=branch,outer_fold=f,feature_index=int(v)))
                        rows.append(dict(branch=branch,outer_fold=f,selected=n,rich_selected=int((s<841).sum()) if branch.startswith('fusion') else None,esm_selected=int((s>=841).sum()) if branch.startswith('fusion') else None))
                count+=1
    csv(out/'grouped_outer_feature_selection.csv',rows);csv(out/'grouped_outer_selected_indices.csv',select);return count

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root.resolve();out=Path(tempfile.mkdtemp(prefix='BioB3P_Gate05_remaining_',dir=root/'results'));print('OUTPUT:',out,flush=True)
    import parasail as ps
    check(align('ACDEF','ACDEF',ps)[0]==1 and align('ACDEF','ACDEFG',ps)[0]<1,'Alignment smoke test')
    check(sha(root/MAN)==MH,'Development manifest hash');dev=pd.read_csv(root/MAN);check(len(dev)==7121 and dev.label.sum()==341 and dev.canonical_sequence.is_unique,'Development cohort');check(np.array_equal(dev.row_index,np.arange(len(dev))) and np.array_equal(dev.canonical_sequence.map(seqsha),dev.sequence_sha256),'Development row identity')
    pp=root/P/'PROTECTED_85X85_FROZEN_PREDICTIONS.csv';audit=js(root/P/'PROTECTED_85X85_PREDICTION_AUDIT.json');check(sha(pp)==PH==audit['prediction_csv_sha256'] and audit['threshold']==TAU and audit['protected_tuning_performed'] is False,'Protected freeze mismatch');prot=pd.read_csv(pp,float_precision='round_trip');check(len(prot)==170 and prot.label.sum()==85 and prot.canonical_sequence.is_unique and np.array_equal(prot.canonical_sequence.map(seqsha),prot.sequence_sha256) and not set(prot.canonical_sequence)&set(dev.canonical_sequence),'Protected cohort')
    y=prot.label.to_numpy(int);p=prot.ensemble_probability.to_numpy(float);d=prot.predicted_positive.to_numpy(int);check(np.array_equal(d,p>=TAU) and np.allclose(p,prot[[f'prob_seed_{s}' for s in [101,202,303,404,505]]].mean(axis=1),atol=1e-12,rtol=0),'Frozen decisions or mean mismatch');check(rate_stats(y,d,np.ones(170,int))==(73,78,7,12),'Frozen confusion mismatch')
    print('FROZEN_INPUTS_PASS',flush=True)
    count=grouped(root,out);print('GROUPED_BINARY_CHECKPOINTS_PASS',count,flush=True)
    hist=history(root,out);print('HISTORICAL_EVIDENCE',hist,flush=True)
    x=similarity(dev,prot,ps);g=protected_groups(prot.canonical_sequence.tolist(),ps);x['protected_group']=g;x.to_csv(out/'protected_similarity_neighbors.csv',index=False);csv(out/'protected_similarity_strata.csv',cluster_analysis(x,g));csv(out/'protected_cluster_ci.csv',overall_cluster_ci(y,d,p,g))
    raw,bins=calibration(y,p);official=js(root/P/'PROTECTED_85X85_METRICS.json')['point_metrics'];check(all(abs(raw[k]-official[k])<1e-10 for k in raw),'Protected calibration mismatch')
    # Fixed source-prior shift, no fit to protected labels; epsilon matches historical reliability code.
    q=expit(logit(np.clip(p,1e-7,1-1e-7))-logit(341/7121));shift,sbins=calibration(y,q);csv(out/'protected_calibration_bins.csv',[dict(view=v,**b) for v,bs in [('raw',bins),('fixed_prior_shift',sbins)] for b in bs]);
    save(out/'protected_calibration.json',dict(raw=raw,fixed_prior_shift=shift,source_prior=341/7121,target_prior=.5,clip=1e-7,no_calibration_fit=True))
    check(sha(pp)==PH and sha(root/MAN)==MH,'Input modified during audit')
    report=dict(status='CPU_AUDIT_COMPLETE_WITH_QUALIFICATIONS',model_fits=0,protected_rescoring=False,protected_tuning=False,protected_prediction_sha256=PH,development_manifest_sha256=MH,grouped_binary_checkpoints=count,protected_groups=int(g.max())+1,largest_protected_group=int(np.bincount(g).max()),bootstrap_draws=B,bootstrap_seed=SEED,alignment_pairs=7121*170,parasail_version=ps.__version__,alignment_rule='Global NW BLOSUM62 open10 extend1; one score-optimal traceback returned by Parasail per pair; identity exact matches/all alignment columns; maximum across all development sequences, not across alternative optimal alignments; coverage paired nongap columns / respective sequence length; coverage80 requires both >=0.8; protected-only connected components at identity>=0.8.',historical=hist,limitations=['Post-hoc descriptive protected audit; no model selection.','Cluster intervals conditional on fixed predictions; protected-only grouping does not account for all biological dependencies.','Sparse strata: CIs withheld with fewer than 5 contributing groups or <95% valid replicates.','Historical files mismatching archive are not substituted; row-level surrogate quantiles unavailable unless separately recovered.','No public repository created; author approval and license review required.'])
    report['audit_script_sha256']=sha(Path(__file__));report['historical_hash_manifest_sha256']=sha(Path(__file__).with_name('historical_hashes.json'));report['output_sha256']={str(q.relative_to(out)):sha(q) for q in sorted(out.rglob('*')) if q.is_file()};save(out/'report.json',report);print(json.dumps({k:v for k,v in report.items() if k!='output_sha256'},indent=2),flush=True)
    dest=Path.home()/'Downloads'/(out.name+'_evidence.zip');dest.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for q in sorted(out.rglob('*')):
            if q.is_file():z.write(q,q.relative_to(out))
        for q in (Path(__file__),Path(__file__).with_name('historical_hashes.json')):z.write(q,'audit_code/'+q.name)
        for q in Path(__file__).parent.glob('BioB3P_Gate05_*.csv'):z.write(q,'prior_grouped_bootstrap/'+q.name)
    print('EVIDENCE_ZIP:',dest,flush=True)
if __name__=='__main__':main()
