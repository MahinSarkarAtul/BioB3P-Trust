#!/usr/bin/env python3
from __future__ import annotations
import argparse, gc, json, math, os, time, random
from pathlib import Path
from typing import Sequence

from stage5a_common_v1 import *

RUNNER_REVISION = '1.1-exact-resume-determinism-hardened'


def _capture_rng_state():
    import torch
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch_cpu': torch.get_rng_state(),
        'torch_cuda_all': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state):
    import torch
    if not state:
        raise RuntimeError('Checkpoint is missing RNG state and cannot be resumed exactly.')
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    cuda_state = state.get('torch_cuda_all')
    if torch.cuda.is_available() and cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)


def batch_from_store(store, indices, labels, device):
    items=[(store.get(int(i)), int(labels[int(i)]), int(i)) for i in indices]
    xb,mask,y,idx=collate_cached(items)
    return xb.to(device,non_blocking=True),mask.to(device,non_blocking=True),y.to(device,non_blocking=True),idx


def fit_head(store, labels, train_idx, seed, ckpt_dir:Path, stop, *, epochs,batch_size,lr,weight_decay,dropout,hidden_head,checkpoint_every_batches):
    import torch
    import torch.nn as nn
    ckpt_dir.mkdir(parents=True,exist_ok=True)
    state_path=ckpt_dir/'TRAIN_STATE.pt'; history_path=ckpt_dir/'HISTORY.json'
    seed_everything(seed); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=make_sparse_dual_pool_head(store.hidden,dropout=dropout,hidden_head=hidden_head).to(device)
    npos=int(labels[train_idx].sum()); nneg=len(train_idx)-npos
    criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([nneg/max(1,npos)],device=device))
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    start_epoch=0; start_batch=0; history=[]; resume_loss_sum=0.0; resume_seen=0
    if state_path.exists():
        st=torch.load(state_path,map_location='cpu',weights_only=False)
        if st.get('checkpoint_revision') != RUNNER_REVISION:
            raise RuntimeError(
                f'Checkpoint revision {st.get("checkpoint_revision")!r} is not exact-resume compatible '
                f'with runner {RUNNER_REVISION!r}. No scientific result was accepted; inspect/remove only '
                f'this incomplete task checkpoint before retrying.'
            )
        model.load_state_dict(st['model']); opt.load_state_dict(st['optimizer'])
        start_epoch=int(st['epoch']); start_batch=int(st['next_batch']); history=st.get('history',[])
        resume_loss_sum=float(st.get('loss_sum',0.0)); resume_seen=int(st.get('seen',0))
        _restore_rng_state(st.get('rng_state'))
        print(f'      RESUME EXACT epoch={start_epoch+1}/{epochs} batch={start_batch}',flush=True)
    reset_cuda_peak(); t0=time.time()
    for epoch in range(start_epoch,epochs):
        rng=np.random.default_rng(seed*1000003 + epoch*7919)
        perm=np.asarray(train_idx,dtype=int).copy(); rng.shuffle(perm)
        nb=math.ceil(len(perm)/batch_size); b0=start_batch if epoch==start_epoch else 0
        model.train()
        if epoch==start_epoch and b0>0:
            loss_sum=float(resume_loss_sum); seen=int(resume_seen)
        else:
            loss_sum=0.0; seen=0
        for bi in range(b0,nb):
            sl=perm[bi*batch_size:min(len(perm),(bi+1)*batch_size)]
            xb,mask,y,_=batch_from_store(store,sl,labels,device)
            opt.zero_grad(set_to_none=True)
            logit,_=model(xb,mask); loss=criterion(logit,y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
            loss_sum += float(loss.detach().cpu())*len(sl); seen += len(sl)
            if ((bi+1)%checkpoint_every_batches==0) or stop.stop:
                atomic_torch_save(state_path,{
                    'checkpoint_revision':RUNNER_REVISION,
                    'model':state_cpu(model),
                    'optimizer':opt.state_dict(),
                    'epoch':epoch,
                    'next_batch':bi+1,
                    'history':history,
                    'loss_sum':float(loss_sum),
                    'seen':int(seen),
                    'rng_state':_capture_rng_state(),
                })
            if stop.stop:
                return None,None,None
        avg=loss_sum/max(1,seen); history.append({'epoch':epoch+1,'train_loss':avg})
        atomic_json(history_path,history)
        # next epoch checkpoint
        atomic_torch_save(state_path,{
            'checkpoint_revision':RUNNER_REVISION,
            'model':state_cpu(model),
            'optimizer':opt.state_dict(),
            'epoch':epoch+1,
            'next_batch':0,
            'history':history,
            'loss_sum':0.0,
            'seen':0,
            'rng_state':_capture_rng_state(),
        })
        start_batch=0
    # Finished: retain compact model state only in memory; checkpoint no longer needed.
    final=state_cpu(model); gate=model.channel_weights().detach().float().cpu().numpy()
    peak=current_cuda_peak_mib(); elapsed=time.time()-t0
    if state_path.exists(): state_path.unlink()
    return final, {'history':history,'peak_cuda_allocated_mib':peak,'elapsed_seconds':elapsed}, gate


def predict_head(store, labels, indices, state, dropout,hidden_head,batch_size=128):
    import torch
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=make_sparse_dual_pool_head(store.hidden,dropout=dropout,hidden_head=hidden_head).to(device); model.load_state_dict(state); model.eval()
    probs=[]; ids=[]
    with torch.inference_mode():
        for s in range(0,len(indices),batch_size):
            sl=np.asarray(indices[s:s+batch_size],dtype=int)
            xb,mask,_,idx=batch_from_store(store,sl,labels,device)
            logit,_=model(xb,mask); probs.extend(torch.sigmoid(logit).float().cpu().numpy().tolist()); ids.extend(idx.cpu().numpy().tolist())
    return np.asarray(ids,dtype=int),np.asarray(probs,dtype=float)


def aggregate_results(task_dir:Path):
    rows=[]; oofs=[]
    for jp in sorted(task_dir.glob('seed*_fold*_*.json')):
        d=read_json(jp); rows.append(d)
        npz=jp.with_suffix('.npz'); z=np.load(npz); 
        for rid,y,p,pred in zip(z['row_index'],z['y'],z['prob'],z['pred']):
            oofs.append({'backbone':d['backbone'],'seed':d['seed'],'fold':d['fold'],'row_index':int(rid),'label':int(y),'prob':float(p),'pred':int(pred),'threshold':d['threshold']})
    if rows:
        write_csv(RESULTS/'STAGE5A1_FROZEN_OUTER_METRICS.csv',rows)
        write_csv(RESULTS/'STAGE5A1_FROZEN_OOF_PREDICTIONS.csv',oofs)
    return rows,oofs


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',nargs='*',type=int,default=FROZEN_SEEDS)
    ap.add_argument('--outer-folds',nargs='*',type=int,default=list(range(1,OUTER_FOLDS+1)))
    ap.add_argument('--backbones',nargs='*',default=list(BACKBONES),choices=list(BACKBONES))
    ap.add_argument('--preflight-only',action='store_true')
    args=ap.parse_args(); ensure_dirs()
    lock=LOCKS/'STAGE5A_FROZEN_SCREEN_EXECUTION_LOCK_v1.0.json'
    if not lock.exists(): raise RuntimeError('Missing Stage 5A-1 execution lock. Run script 43 --lock first.')

    hard_lock=LOCKS/'STAGE5A_FROZEN_SCREEN_RUNNER_HARDENING_LOCK_v1.1.json'
    if not hard_lock.exists():
        raise RuntimeError('Missing runner-hardening lock. Run script 43b_stage5a_runner_hardening_lock_v1.py --lock first.')
    hd=read_json(hard_lock)
    if hd.get('runner_revision') != RUNNER_REVISION:
        raise RuntimeError('Runner-hardening revision mismatch.')
    if hd.get('runner_sha256') != sha256_file(Path(__file__)):
        raise RuntimeError('Frozen-screen runner SHA256 drift after hardening lock.')
    if hd.get('scientific_lock_sha256') != sha256_file(lock):
        raise RuntimeError('Scientific execution-lock SHA256 drift after runner hardening.')

    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise RuntimeError(
            'Deterministic Stage 5A CUDA execution requires CUBLAS_WORKSPACE_CONFIG=:4096:8 '
            'to be exported BEFORE launching Python.'
        )
    import torch
    torch.use_deterministic_algorithms(True, warn_only=False)
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError('PyTorch deterministic algorithms are not enabled.')
    rows=load_dev_manifest(); y=labels_from_manifest(rows)
    if (len(y),int(y.sum()),int((y==0).sum()))!=(7121,341,6780): raise RuntimeError('Development cohort drift')
    stores={b:RaggedEmbeddingStore(CACHE/f'cache_{b.lower()}') for b in args.backbones}
    print('='*116); print('STAGE 5A-1 FROZEN MODERN SEQUENCE REPRESENTATION SCREEN'); print('='*116)
    print('Rows              : 7121 (341 positive + 6780 negative)')
    print('Backbones         :',args.backbones)
    print('Seeds             :',args.seeds)
    print('Outer folds       :',args.outer_folds)
    print('Head              : Sparsemax channel selection + masked mean + gated-attention pooling')
    print('Threshold         : 3-fold inner OOF MCC')
    print('Protected test    : NOT LOADED / no protected-test path used')
    print('Runner revision   :',RUNNER_REVISION)
    print('CuBLAS workspace  :',os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
    print('Exact resume      : RNG + optimizer + partial-epoch accounting locked')
    print('PREFLIGHT         : PASS')
    if args.preflight_only: return 0

    from sklearn.model_selection import StratifiedKFold
    task_dir=RESULTS/'frozen_tasks'; task_dir.mkdir(parents=True,exist_ok=True)
    requested=[]
    for seed in args.seeds:
        outer=StratifiedKFold(n_splits=OUTER_FOLDS,shuffle=True,random_state=seed)
        splits=list(outer.split(np.zeros(len(y)),y))
        for fold in args.outer_folds:
            tr,va=splits[fold-1]
            for b in args.backbones: requested.append((seed,fold,b,tr,va))
    pending=[x for x in requested if not (task_dir/f'seed{x[0]}_fold{x[1]}_{x[2]}.json').exists()]
    print(f'Tasks             : {len(requested)} requested, {len(pending)} pending, {len(requested)-len(pending)} reusable')
    global_t=time.time(); completed=0
    with GracefulStop() as stop:
        for ti,(seed,fold,b,tr,va) in enumerate(requested,1):
            jp=task_dir/f'seed{seed}_fold{fold}_{b}.json'; npz=jp.with_suffix('.npz')
            if jp.exists() and npz.exists():
                print(f'[{ti:03d}/{len(requested):03d}] REUSE seed={seed} fold={fold} backbone={b}',flush=True); continue
            print('\n'+'-'*116); print(f'[{ti:03d}/{len(requested):03d}] START seed={seed} fold={fold}/5 backbone={b} train={len(tr)} val={len(va)}'); print('-'*116)
            store=stores[b]; inner=StratifiedKFold(n_splits=INNER_FOLDS,shuffle=True,random_state=seed*100+fold)
            inner_prob=np.zeros(len(tr),dtype=float); inner_seen=np.zeros(len(tr),dtype=bool)
            task_ck=RESULTS/'frozen_checkpoints'/f'seed{seed}_fold{fold}_{b}'
            inner_meta=[]
            for ik,(itr_rel,iva_rel) in enumerate(inner.split(np.zeros(len(tr)),y[tr]),1):
                itr=tr[itr_rel]; iva=tr[iva_rel]
                print(f'    inner {ik}/{INNER_FOLDS}: fit={len(itr)} val={len(iva)}',flush=True)
                st,meta,gate=fit_head(store,y,itr,seed+fold*1000+ik*17,task_ck/f'inner{ik}',stop,**FROZEN_HEAD_CONFIG)
                if stop.stop:
                    print('SAFE PAUSE COMPLETE. Re-run the same command to resume exactly from the current training checkpoint.'); return 130
                ids,p=predict_head(store,y,iva,st,FROZEN_HEAD_CONFIG['dropout'],FROZEN_HEAD_CONFIG['hidden_head'])
                pos={int(v):j for j,v in enumerate(tr)}
                for rid,pr in zip(ids,p): inner_prob[pos[int(rid)]]=pr; inner_seen[pos[int(rid)]]=True
                inner_meta.append(meta)
                del st; gc.collect()
            if not inner_seen.all(): raise RuntimeError('Incomplete inner OOF threshold predictions')
            threshold,inner_mcc=choose_threshold_mcc(y[tr],inner_prob)
            print(f'    threshold={threshold:.3f} inner-OOF-MCC={inner_mcc:.4f}',flush=True)
            st,outer_meta,gate=fit_head(store,y,tr,seed+fold*1000+999,task_ck/'outer',stop,**FROZEN_HEAD_CONFIG)
            if stop.stop:
                print('SAFE PAUSE COMPLETE. Re-run the same command to resume.'); return 130
            ids,p=predict_head(store,y,va,st,FROZEN_HEAD_CONFIG['dropout'],FROZEN_HEAD_CONFIG['hidden_head'])
            if set(ids.tolist())!=set(map(int,va.tolist())): raise RuntimeError('Outer prediction row mismatch')
            order={int(r):i for i,r in enumerate(ids)}; pp=np.asarray([p[order[int(r)]] for r in va]); yy=y[va]
            met=binary_metrics(yy,pp,threshold)
            gate=np.asarray(gate); nz=int((gate>1e-8).sum()); top=np.argsort(-gate)[:50].astype(int).tolist()
            result={
                'stage':'5A-1','backbone':b,'repo':BACKBONES[b]['repo'],'seed':seed,'fold':fold,
                'n_train':len(tr),'n_val':len(va),'hidden_size':store.hidden,'threshold':threshold,'inner_oof_mcc':inner_mcc,
                **met,'gate_nonzero_channels':nz,'gate_top50_indices':json.dumps(top),
                'peak_cuda_allocated_mib':outer_meta['peak_cuda_allocated_mib'],'elapsed_seconds':outer_meta['elapsed_seconds'],
                'protected_test_loaded':False,
            }
            pred=(pp>=threshold).astype(np.int8)
            np.savez_compressed(npz,row_index=va.astype(np.int64),y=yy.astype(np.int8),prob=pp.astype(np.float32),pred=pred,gate=gate.astype(np.float32))
            atomic_json(jp,result)
            print(f'PASS backbone={b} MCC={met["mcc"]:.4f} AUPRC={met["auprc"]:.4f} AUROC={met["auroc"]:.4f} Sens={met["sensitivity"]:.4f} Spec={met["specificity"]:.4f} | sparse_channels={nz} | CUDA={outer_meta["peak_cuda_allocated_mib"]:.0f} MiB',flush=True)
            completed+=1; elapsed=time.time()-global_t; eta=(len(pending)-completed)*(elapsed/max(1,completed))
            print(f'    GLOBAL elapsed={hms(elapsed)} | rough ETA={hms(eta)}',flush=True)
            del st; gc.collect()
    metrics,oofs=aggregate_results(task_dir)
    expected=len(args.seeds)*len(args.outer_folds)*len(args.backbones)
    status='PASS' if len(metrics)>=expected else 'PARTIAL_PASS'
    # Full-screen summary only when all locked tasks exist.
    all_j=list(task_dir.glob('seed*_fold*_*.json'))
    allrows=[read_json(p) for p in all_j]
    summary=[]
    for b in BACKBONES:
        br=[r for r in allrows if r['backbone']==b]
        if not br: continue
        row={'backbone':b,'outer_evaluations':len(br)}
        for metric in ['mcc','auprc','auroc','balanced_accuracy','sensitivity','specificity','precision','f1','brier','threshold','gate_nonzero_channels','peak_cuda_allocated_mib','elapsed_seconds']:
            vals=[float(r[metric]) for r in br]; mean,sd,lo,hi=descriptive_ci(vals); row[f'{metric}_mean']=mean; row[f'{metric}_sd']=sd; row[f'{metric}_ci_lo']=lo; row[f'{metric}_ci_hi']=hi
        summary.append(row)
    if summary: write_csv(RESULTS/'STAGE5A1_FROZEN_SUMMARY.csv',summary)
    print('\n'+'='*116); print('STAGE 5A-1 FROZEN REPRESENTATION SCREEN:',status); print('='*116)
    for r in sorted(summary,key=lambda z:(-z['mcc_mean'],-z['auprc_mean'],-z['auroc_mean'])):
        print(f"{r['backbone']:7s} MCC={r['mcc_mean']:.4f}±{r['mcc_sd']:.4f} AUPRC={r['auprc_mean']:.4f} AUROC={r['auroc_mean']:.4f} Sens={r['sensitivity_mean']:.4f} Spec={r['specificity_mean']:.4f}")
    print('Results         :',RESULTS)
    print('Protected test  : False')
    print('NEXT: after the full locked screen, create the PEFT-finalist lock with script 45.')
    return 0

if __name__=='__main__': raise SystemExit(main())
