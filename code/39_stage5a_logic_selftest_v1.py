#!/usr/bin/env python3
from __future__ import annotations
import importlib.util, sys
from pathlib import Path
import numpy as np
from stage5a_common_v1 import *


def load_peft_runner():
    p=Path(__file__).parent/'46_stage5a_peft_gate_v1.py'
    sp=importlib.util.spec_from_file_location('stage5a_peft_runner',p); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def main():
    ensure_dirs(); print('='*116); print('STAGE 5A LOGIC SELF-TEST'); print('='*116)
    # Threshold objective sanity.
    y=np.array([0,0,0,1,1,1]); p=np.array([.05,.2,.4,.6,.8,.95]); t,m=choose_threshold_mcc(y,p)
    assert m>0.99 and .4<t<=.6
    print('PASS threshold optimizer')
    # Split integrity.
    from sklearn.model_selection import StratifiedKFold
    yy=np.array([0]*100+[1]*20); sk=StratifiedKFold(5,shuffle=True,random_state=101)
    allv=[]
    for tr,va in sk.split(np.zeros(len(yy)),yy):
        assert not set(tr)&set(va); allv.extend(va.tolist()); assert yy[va].sum()==4
    assert sorted(allv)==list(range(len(yy)))
    print('PASS outer split integrity')
    # Sparsemax gate has probability-simplex properties and supports exact zeros.
    import torch
    v=torch.tensor([4.0,1.0,0.0,-2.0]); w=sparsemax(v)
    assert torch.all(w>=0) and abs(float(w.sum())-1.0)<1e-6 and int((w==0).sum())>=1
    print('PASS Sparsemax feature-selection gate')
    # Head mask should ignore padded residues.
    h=make_sparse_dual_pool_head(8); x=torch.randn(2,5,8); mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool); logit,att=h(x,mask)
    assert logit.shape==(2,) and torch.allclose(att[0,3:],torch.zeros(2),atol=1e-6)
    print('PASS masked dual pooling')
    # QKV discovery: ESM2-style module names.
    runner=load_peft_runner(); import torch.nn as nn
    class Att(nn.Module):
        def __init__(self): super().__init__(); self.query=nn.Linear(8,8); self.key=nn.Linear(8,8); self.value=nn.Linear(8,8)
    class Lay(nn.Module):
        def __init__(self): super().__init__(); self.attention=nn.Module(); self.attention.self=Att()
    class Enc(nn.Module):
        def __init__(self): super().__init__(); self.layer=nn.ModuleList([Lay() for _ in range(7)])
    class M(nn.Module):
        def __init__(self): super().__init__(); self.encoder=Enc()
    targets,layers=runner.discover_qkv_last_layers(M(),4); assert layers==[3,4,5,6] and len(targets)==12
    print('PASS ESM2-style last-layer QKV discovery')
    # ESMC-style q_proj/k_proj/v_proj module names.
    class SA(nn.Module):
        def __init__(self): super().__init__(); self.q_proj=nn.Linear(8,8); self.k_proj=nn.Linear(8,8); self.v_proj=nn.Linear(8,8)
    class L2(nn.Module):
        def __init__(self): super().__init__(); self.self_attn=SA()
    class M2(nn.Module):
        def __init__(self): super().__init__(); self.layers=nn.ModuleList([L2() for _ in range(6)])
    targets,layers=runner.discover_qkv_last_layers(M2(),4); assert layers==[2,3,4,5] and len(targets)==12
    print('PASS ESMC-style last-layer QKV discovery')
    # Protected-test lexical guard: scientific runners should not carry direct protected FASTA names.
    for name in ['42_stage5a_cache_frozen_residues_v1.py','44_stage5a_frozen_screen_v1.py','46_stage5a_peft_gate_v1.py']:
        txt=(Path(__file__).parent/name).read_text().lower()
        for forbidden in ['test_pos.fasta','test_neg.fasta']:
            assert forbidden not in txt, f'{name} contains forbidden protected-test filename {forbidden}'
    print('PASS protected-test lexical guard')
    report={'status':'PASS','tests':['threshold optimizer','outer split integrity','Sparsemax feature selection','masked pooling','ESM2 QKV discovery','ESMC QKV discovery','protected-test lexical guard'],'protected_test_loaded':False}
    atomic_json(AUDITS/'STAGE5A_LOGIC_SELFTEST.json',report)
    print('STAGE 5A LOGIC SELF-TEST: PASS')

if __name__=='__main__': main()
