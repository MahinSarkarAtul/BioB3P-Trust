#!/usr/bin/env python3
from __future__ import annotations
import copy, importlib.util, random
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
runner_path=ROOT/'code'/'44_stage5a_frozen_screen_v1.py'
spec=importlib.util.spec_from_file_location('stage5a_runner44',runner_path)
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def make_model_opt(seed):
    seed_all(seed)
    model=torch.nn.Sequential(
        torch.nn.Linear(12,24),
        torch.nn.GELU(),
        torch.nn.Dropout(0.35),
        torch.nn.Linear(24,1),
    )
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    return model,opt

def one_step(model,opt):
    # Exercise Python, NumPy, and Torch RNGs so all saved states matter.
    scale=0.5 + random.random()
    shift=float(np.random.normal())
    x=torch.randn(16,12)*scale + shift
    y=(torch.rand(16)>0.5).float()
    opt.zero_grad(set_to_none=True)
    logit=model(x).squeeze(-1)
    loss=torch.nn.functional.binary_cross_entropy_with_logits(logit,y)
    loss.backward(); opt.step()
    return float(loss.detach())

def state_equal(a,b):
    sa=a.state_dict(); sb=b.state_dict()
    if sa.keys()!=sb.keys(): return False
    return all(torch.equal(sa[k],sb[k]) for k in sa)

TOTAL=40
CUT=17
SEED=314159

# uninterrupted
m1,o1=make_model_opt(SEED)
loss1=[one_step(m1,o1) for _ in range(TOTAL)]

# interrupted
m2,o2=make_model_opt(SEED)
loss2a=[one_step(m2,o2) for _ in range(CUT)]
ck={
    'model':copy.deepcopy(m2.state_dict()),
    'optimizer':copy.deepcopy(o2.state_dict()),
    'rng_state':mod._capture_rng_state(),
}

# Simulate a fresh process consuming unrelated RNG before restore.
m3,o3=make_model_opt(999)
_=[random.random() for _ in range(9)]
_=np.random.normal(size=9)
_=torch.randn(9)
m3.load_state_dict(ck['model'])
o3.load_state_dict(ck['optimizer'])
mod._restore_rng_state(ck['rng_state'])
loss2b=[one_step(m3,o3) for _ in range(CUT,TOTAL)]

assert state_equal(m1,m3), 'Final model differs after interrupt/resume.'
assert loss1[:CUT] == loss2a, 'Pre-interrupt trajectory mismatch.'
assert loss1[CUT:] == loss2b, 'Post-resume trajectory mismatch.'

print('PASS Python RNG restoration')
print('PASS NumPy RNG restoration')
print('PASS Torch RNG restoration with dropout')
print('PASS optimizer/model continuation')
print('PASS uninterrupted == interrupted/resumed final model (bit-exact CPU self-test)')
print('STAGE 5A EXACT-RESUME SELF-TEST: PASS')
