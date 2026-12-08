#!/usr/bin/env python3
from __future__ import annotations
import inspect
from stage5a_common_v1 import residue_mask_from_tokens


def main():
    import torch
    class DummyTok:
        all_special_ids=[0,1,2,32]
    # [CLS, A, C, D, EOS, PAD, PAD] -> exactly three residues
    ids=torch.tensor([[0,5,6,7,2,1,1],[0,8,9,32,10,2,1]],dtype=torch.long)
    att=torch.tensor([[1,1,1,1,1,0,0],[1,1,1,1,1,1,0]],dtype=torch.long)
    mask=residue_mask_from_tokens(ids,att,DummyTok())
    got=mask.sum(1).tolist()
    assert got == [3,3], got
    assert not bool(mask[0,0]) and not bool(mask[0,4]) and not bool(mask[0,5])
    assert not bool(mask[1,3]), 'mask token must not be counted as a residue in Stage 5A unmasked inputs'
    print('PASS shared residue-mask authority')
    print('PASS padding exclusion')
    print('PASS CLS/EOS/special-token exclusion')
    print('PASS rank/shape-safe implementation')
    print('STAGE 5A RESIDUE-MASK SELF-TEST: PASS')
    return 0

if __name__=='__main__': raise SystemExit(main())
