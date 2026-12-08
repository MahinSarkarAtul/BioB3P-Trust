#!/usr/bin/env python3
from __future__ import annotations
import argparse, gc, time
from stage5a_common_v1 import *


def selected_rows(rows, n):
    # Stress-oriented, label-blind selection: longest half + deterministic spread of the remainder.
    n=min(max(2,int(n)),len(rows)); k=n//2
    order=sorted(range(len(rows)), key=lambda i:(-int(rows[i]['length']), int(rows[i]['row_index'])))
    long_idx=order[:k]
    remaining=[i for i in range(len(rows)) if i not in set(long_idx)]
    if n-k>0:
        grid=np.linspace(0,len(remaining)-1,n-k,dtype=int).tolist() if remaining else []
        spread=[remaining[j] for j in grid]
    else: spread=[]
    idx=[]
    for i in long_idx+spread:
        if i not in idx: idx.append(i)
    return [rows[i] for i in idx[:n]]


def run_backbone(backbone, rows, batch_size, offline):
    import torch
    spec=BACKBONES[backbone]; dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok,model,cfg,prov=load_backbone_model(backbone,dtype=dtype,local_files_only=offline,low_cpu_mem_usage=True)
    model.eval().to('cuda'); hidden=int(model.config.hidden_size)
    if hidden!=spec['expected_hidden']: raise RuntimeError(f'{backbone}: hidden drift {hidden}')
    reset_cuda_peak(); t0=time.time(); seen=0; max_tokens=0
    with torch.inference_mode():
        for s in range(0,len(rows),batch_size):
            batch=rows[s:s+batch_size]; seqs=[r['sequence'] for r in batch]
            toks=tok(seqs,padding=True,truncation=False,return_tensors='pt')
            ids=toks['input_ids'].to('cuda'); att=toks['attention_mask'].to('cuda')
            mask=residue_mask_from_tokens(ids,att,tok)
            got=mask.sum(1).detach().cpu().numpy().astype(int)
            exp=np.asarray([len(x) for x in seqs],dtype=int)
            if not np.array_equal(got,exp): raise RuntimeError(f'{backbone}: residue-token mismatch got={got.tolist()} expected={exp.tolist()}')
            max_tokens=max(max_tokens,int(ids.shape[1]))
            with torch.autocast('cuda',dtype=dtype): out=model(input_ids=ids,attention_mask=att,return_dict=True)
            if out.last_hidden_state.ndim!=3 or out.last_hidden_state.shape[-1]!=hidden: raise RuntimeError('forward shape failure')
            seen += len(batch)
            del toks,ids,att,mask,out; gc.collect(); torch.cuda.empty_cache()
    torch.cuda.synchronize(); elapsed=time.time()-t0
    alloc=float(torch.cuda.max_memory_allocated()/1024**2); reserved=float(torch.cuda.max_memory_reserved()/1024**2)
    del model; gc.collect(); torch.cuda.empty_cache()
    return {'backbone':backbone,'repo':spec['repo'],'status':'PASS','pilot_rows':seen,'batch_size':batch_size,'hidden_size':hidden,
            'precision':str(dtype),'max_padded_tokens':max_tokens,'elapsed_seconds':elapsed,'peak_cuda_allocated_mib':alloc,
            'peak_cuda_reserved_mib':reserved,'load_mode':prov.get('load_mode'),'protected_test_loaded':False}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--rows',type=int,default=32)
    ap.add_argument('--e2-150-batch',type=int,default=32)
    ap.add_argument('--e2-650-batch',type=int,default=8)
    ap.add_argument('--offline',action='store_true',default=True)
    args=ap.parse_args(); ensure_dirs()
    man=CACHE/'DEV_MANIFEST.csv'; gate=AUDITS/'STAGE5A_DEV_MANIFEST_INTEGRITY_GATE.json'
    if not man.exists() or not gate.exists(): raise RuntimeError('Run scripts 41 and 41b first')
    g=read_json(gate)
    if g.get('status')!='PASS' or g.get('manifest_sha256')!=sha256_file(man): raise RuntimeError('Manifest integrity gate/hash binding failed')
    rows=load_dev_manifest(); sample=selected_rows(rows,args.rows)
    lens=[int(r['length']) for r in sample]
    print('='*116); print('STAGE 5A RESIDUE-CACHE VRAM PILOT — NO SCIENTIFIC PREDICTIONS'); print('='*116)
    print('Pilot rows       :',len(sample)); print('Length range     :',min(lens),'..',max(lens)); print('Backbones        :',list(BACKBONES))
    print('Protected test   : NOT LOADED / SEALED')
    cfg={'E2_150':args.e2_150_batch,'E2_650':args.e2_650_batch}; outrows=[]
    for b in BACKBONES:
        print('\n---',b,'batch',cfg[b],'---',flush=True)
        try:
            r=run_backbone(b,sample,cfg[b],True); outrows.append(r)
            print(f"PASS {b}: peak allocated={r['peak_cuda_allocated_mib']:.0f} MiB | reserved={r['peak_cuda_reserved_mib']:.0f} MiB | elapsed={hms(r['elapsed_seconds'])}")
        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                raise RuntimeError(f'{b}: CUDA OOM in pilot at batch={cfg[b]}; rerun with a smaller batch size') from e
            raise
    report={'status':'PASS','pilot_revision':'1.7','selection':'label-blind stress pilot: longest half + deterministic spread',
            'pilot_row_indices':[int(r['row_index']) for r in sample],'pilot_lengths':lens,'results':outrows,
            'manifest_sha256':sha256_file(man),'protected_test_loaded':False,
            'note':'Pilot performs backbone inference only. It creates no BBBP predictions, thresholds, model-selection result, or protected-test access.'}
    out=AUDITS/'STAGE5A_RESIDUE_CACHE_VRAM_PILOT.json'; atomic_json(out,report)
    print('\n'+'='*116); print('STAGE 5A RESIDUE-CACHE VRAM PILOT: PASS'); print('='*116)
    for r in outrows:
        print(f"{r['backbone']:7s} batch={r['batch_size']:2d} peak_alloc={r['peak_cuda_allocated_mib']:.0f} MiB peak_reserved={r['peak_cuda_reserved_mib']:.0f} MiB")
    print('Audit             :',out); print('Protected test    : NOT LOADED / SEALED')
    print('NEXT: choose conservative full-cache batch sizes from this pilot, then run script 42 for E2_150 and E2_650.')

if __name__=='__main__': main()
