#!/usr/bin/env python3
from __future__ import annotations
import argparse, gc, json, os, time
from pathlib import Path

from stage5a_common_v1 import *


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True, choices=sorted(BACKBONES))
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--offline', action='store_true')
    ap.add_argument('--overwrite', action='store_true')
    args=ap.parse_args()
    ensure_dirs(); rows=load_dev_manifest(); spec=BACKBONES[args.backbone]
    outdir=CACHE/f'cache_{args.backbone.lower()}'; outdir.mkdir(parents=True, exist_ok=True)
    done_meta=outdir/'CACHE_META.json'
    if done_meta.exists() and not args.overwrite:
        meta=read_json(done_meta)
        if meta.get('status')=='PASS':
            print(f'CACHE ALREADY PASS: {args.backbone} | {outdir}')
            print('RESIDUES SHA256:', meta.get('residues_sha256'))
            return 0
    if args.overwrite:
        for p in outdir.glob('*'): p.unlink() if p.is_file() else None

    import torch
    seed_everything(101)
    device=torch.device('cuda')
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print('='*116); print(f'STAGE 5A FROZEN RESIDUE CACHE | {args.backbone}'); print('='*116)
    print('Repo          :',spec['repo']); print('Sequences     :',len(rows)); print('Batch size    :',args.batch_size)
    print('Precision     :',dtype); print('Protected test: NOT LOADED / SEALED')

    tokenizer,model,resolved_cfg,config_provenance=load_backbone_model(
        args.backbone, dtype=dtype, local_files_only=args.offline, low_cpu_mem_usage=True
    )
    model.eval().to(device)
    hidden=int(model.config.hidden_size)
    if hidden!=spec['expected_hidden']: raise RuntimeError(f'hidden drift {hidden} != {spec["expected_hidden"]}')
    total_res=sum(int(r['length']) for r in rows)
    offsets=np.zeros(len(rows)+1,dtype=np.int64)
    for i,r in enumerate(rows): offsets[i+1]=offsets[i]+int(r['length'])
    np.save(outdir/'OFFSETS_INT64.npy',offsets)
    res_path=outdir/'RESIDUES_FLOAT16.npy'
    if not res_path.exists() or args.overwrite:
        arr=np.lib.format.open_memmap(res_path, mode='w+', dtype=np.float16, shape=(total_res,hidden)); arr.flush(); del arr
    arr=np.load(res_path,mmap_mode='r+')
    progress_path=outdir/'PROGRESS.json'
    if progress_path.exists() and not args.overwrite:
        prog=read_json(progress_path); start=int(prog.get('next_row',0))
    else: start=0
    if start<0 or start>len(rows): raise RuntimeError('Bad progress next_row')

    t0=time.time(); processed=start
    with GracefulStop() as stop:
        for s in range(start,len(rows),args.batch_size):
            e=min(len(rows),s+args.batch_size); batch=rows[s:e]; seqs=[r['sequence'] for r in batch]
            toks=tokenizer(seqs,padding=True,truncation=False,return_tensors='pt')
            input_ids=toks['input_ids'].to(device); attention=toks['attention_mask'].to(device)
            # hard fail if tokenizer unexpectedly truncates or residue accounting differs
            rmask=residue_mask_from_tokens(input_ids,attention,tokenizer)
            counts=rmask.sum(1).detach().cpu().numpy().astype(int)
            expected=np.asarray([len(x) for x in seqs],dtype=int)
            if not np.array_equal(counts,expected):
                raise RuntimeError(f'Residue-token count mismatch rows {s}:{e}: got {counts.tolist()} expected {expected.tolist()}')
            reset_cuda_peak()
            with torch.inference_mode(), torch.autocast('cuda',dtype=dtype):
                out=model(input_ids=input_ids,attention_mask=attention,return_dict=True)
                hid=out.last_hidden_state
            for bi,r in enumerate(batch):
                vals=hid[bi][rmask[bi]].detach().float().cpu().numpy().astype(np.float16,copy=False)
                a,b=int(offsets[s+bi]),int(offsets[s+bi+1]);
                if vals.shape!=(b-a,hidden): raise RuntimeError(f'Shape mismatch row {s+bi}: {vals.shape} vs {(b-a,hidden)}')
                arr[a:b]=vals
            arr.flush(); processed=e
            atomic_json(progress_path,{
                'backbone':args.backbone,'next_row':processed,'n_total':len(rows),'total_residues':int(total_res),
                'hidden_size':hidden,'updated_at':time.time(),'protected_test_loaded':False,
            })
            elapsed=time.time()-t0; newly=max(1,processed-start); rate=newly/max(elapsed,1e-9); eta=(len(rows)-processed)/max(rate,1e-9)
            print(f'[{processed:4d}/{len(rows)}] {100*processed/len(rows):6.2f}% | elapsed={hms(elapsed)} | ETA={hms(eta)} | CUDA-alloc-peak={current_cuda_peak_mib():.0f} MiB',flush=True)
            del toks,input_ids,attention,rmask,hid,out
            gc.collect(); torch.cuda.empty_cache()
            if stop.stop:
                print('SAFE PAUSE COMPLETE. Resume with the same command; completed rows will be reused.')
                return 130

    del arr; gc.collect(); torch.cuda.empty_cache()
    # integrity pass
    arr=np.load(res_path,mmap_mode='r')
    if arr.shape!=(total_res,hidden): raise RuntimeError('Final cache shape mismatch')
    if not np.isfinite(arr).all(): raise RuntimeError('NaN/Inf in residue cache')
    meta={
        'status':'PASS','backbone':args.backbone,'repo':spec['repo'],'n_sequences':len(rows),'total_residues':int(total_res),
        'hidden_size':hidden,'dtype':'float16','manifest_sha256':sha256_file(CACHE/'DEV_MANIFEST.csv'),
        'config_provenance':config_provenance,
        'offsets_sha256':sha256_file(outdir/'OFFSETS_INT64.npy'),'residues_sha256':sha256_file(res_path),
        'residues_path':str(res_path),'offsets_path':str(outdir/'OFFSETS_INT64.npy'),'protected_test_loaded':False,
    }
    atomic_json(done_meta,meta)
    print('\nCACHE PASS:',args.backbone)
    print('Shape         :',arr.shape)
    print('Residues SHA  :',meta['residues_sha256'])
    print('Protected test: NOT LOADED / SEALED')
    return 0

if __name__=='__main__': raise SystemExit(main())
