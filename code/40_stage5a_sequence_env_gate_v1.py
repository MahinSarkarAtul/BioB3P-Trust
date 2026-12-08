#!/usr/bin/env python3
from __future__ import annotations
import argparse, platform, sys, gc
from stage5a_common_v1 import *

def _runtime_metadata_consistency():
    import importlib.metadata as md
    import numpy, scipy, sklearn, torch, transformers, peft, accelerate, tokenizers
    pairs={
        'numpy':(numpy.__version__,md.version('numpy')),
        'scipy':(scipy.__version__,md.version('scipy')),
        'scikit-learn':(sklearn.__version__,md.version('scikit-learn')),
        'torch':(torch.__version__,md.version('torch')),
        'transformers':(transformers.__version__,md.version('transformers')),
        'peft':(peft.__version__,md.version('peft')),
        'accelerate':(accelerate.__version__,md.version('accelerate')),
        'tokenizers':(tokenizers.__version__,md.version('tokenizers')),
    }
    bad={k:v for k,v in pairs.items() if str(v[0])!=str(v[1])}
    if bad: raise RuntimeError(f'Runtime/metadata package-version mismatch: {bad}')
    return {k:{'runtime':v[0],'metadata':v[1]} for k,v in pairs.items()}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--prepare-models', action='store_true')
    ap.add_argument('--offline', action='store_true')
    args=ap.parse_args(); ensure_dirs()
    import torch
    import importlib.metadata as md
    import transformers, peft, accelerate
    versions=package_versions(['torch','numpy','scipy','scikit-learn','pandas','tabpfn','transformers','peft','accelerate','tokenizers','huggingface-hub','safetensors'])
    exact={'transformers':'5.15.1','tokenizers':'0.22.2','peft':'0.20.0','accelerate':'1.14.0'}
    for k,v in exact.items():
        if versions.get(k)!=v: raise RuntimeError(f'{k}={versions.get(k)} but finalized Stage 5A requires exact {v}')
    consistency=_runtime_metadata_consistency()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')

    print('='*116); print('STAGE 5A MODERN SEQUENCE / PEFT ENVIRONMENT GATE v1.4 — FINAL TWO-BACKBONE PROTOCOL'); print('='*116)
    print('Root          :', ROOT); print('Python        :',sys.version.split()[0]); print('Torch         :',versions['torch'])
    print('CUDA runtime  :',torch.version.cuda); print('CUDA available:',torch.cuda.is_available()); print('GPU           :',torch.cuda.get_device_name(0))
    print('VRAM total    : %.2f GiB'%(torch.cuda.get_device_properties(0).total_memory/1024**3)); print('Transformers  :',versions['transformers'])
    print('Tokenizers    :',versions['tokenizers']); print('PEFT          :',versions['peft']); print('Accelerate    :',versions['accelerate'])
    print('Scientific backbones:',list(BACKBONES)); print('Technical exclusion : EC_300 (pre-result checkpoint/runtime incompatibility)')

    from huggingface_hub import hf_hub_download
    model_rows=[]
    for key,spec in BACKBONES.items():
        repo=spec['repo']; local_only=bool(args.offline and not args.prepare_models)
        try:
            weight=Path(hf_hub_download(repo,spec['official_weight'],local_files_only=local_only))
            tok,model,cfg,cfg_prov=load_backbone_model(key,dtype=torch.bfloat16,local_files_only=local_only,low_cpu_mem_usage=True)
            hidden=int(getattr(cfg,'hidden_size',-1))
            smoke=tok(['ACDEFGHIK'],padding=True,return_tensors='pt')
            with torch.inference_mode(): out=model(**smoke,return_dict=True)
            if out.last_hidden_state.ndim!=3 or int(out.last_hidden_state.shape[-1])!=spec['expected_hidden']:
                raise RuntimeError(f'{key}: forward hidden shape {tuple(out.last_hidden_state.shape)}')
            rmask=residue_mask_from_tokens(smoke['input_ids'],smoke['attention_mask'],tok)
            if int(rmask.sum())!=9: raise RuntimeError(f'{key}: tokenizer residue accounting failed')
            li=cfg_prov.get('loading_info',{})
            row={'key':key,'repo':repo,'hidden_size':hidden,'weight_path':str(weight),'weight_sha256':sha256_file(weight),
                 'config_class':cfg.__class__.__name__,'tokenizer_class':tok.__class__.__name__,'model_class':model.__class__.__name__,
                 'forward_shape':list(out.last_hidden_state.shape),'config_provenance':cfg_prov}
            model_rows.append(row)
            print(f'MODEL PASS     : {key} | {repo}'); print('  hidden        :',hidden); print('  model class   :',row['model_class'])
            print('  load mode     :',cfg_prov.get('load_mode')); print('  missing keys  :',li.get('missing_keys_n',0)); print('  unexpected    :',li.get('unexpected_keys_n',0)); print('  mismatched    :',li.get('mismatched_keys_n',0)); print('  SHA256        :',row['weight_sha256'])
            del out,smoke,model; gc.collect()
        except Exception as e:
            print(f'MODEL FAIL     : {key} | {repo} | {e}'); raise
    report={'stage':'5A','status':'PASS','gate_version':'1.4-final-two-backbone','root':str(ROOT),'python':sys.version,'platform':platform.platform(),
            'versions':versions,'runtime_metadata_consistency':consistency,'cuda_runtime':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),
            'vram_gib':torch.cuda.get_device_properties(0).total_memory/1024**3,'models':model_rows,'technical_exclusions':TECHNICAL_EXCLUSIONS,
            'protected_test_loaded':False}
    p=AUDITS/'STAGE5A_SEQUENCE_ENV_GATE.json'; atomic_json(p,report)
    print('\nSTAGE 5A SEQUENCE / PEFT ENVIRONMENT GATE: PASS'); print('Report        :',p); print('Protected test: NOT LOADED / SEALED'); print('NEXT: build the immutable Stage 5A development sequence manifest.')
    return 0
if __name__=='__main__': raise SystemExit(main())
