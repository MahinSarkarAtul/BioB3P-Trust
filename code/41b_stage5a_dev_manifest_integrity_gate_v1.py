#!/usr/bin/env python3
from __future__ import annotations
from collections import Counter
from stage5a_common_v1 import *

POS = ROOT/'external_repos/B3BPFN/data/final_model_split/train_pos.fasta'
NEG = ROOT/'external_repos/B3BPFN/data/final_model_split/train_neg_pool.fasta'
EXPECTED=(7121,341,6780)


def main():
    ensure_dirs(); man=CACHE/'DEV_MANIFEST.csv'; aud=AUDITS/'STAGE5A_DEV_MANIFEST_AUDIT.json'; env=AUDITS/'STAGE5A_SEQUENCE_ENV_GATE.json'
    for p in [man,aud,env,POS,NEG]:
        if not p.exists(): raise FileNotFoundError(p)
    rows=load_dev_manifest(); d=read_json(aud); e=read_json(env)
    n=len(rows); pos=sum(int(r['label'])==1 for r in rows); neg=n-pos
    if (n,pos,neg)!=EXPECTED: raise RuntimeError(f'count drift {(n,pos,neg)} != {EXPECTED}')
    if [int(r['row_index']) for r in rows] != list(range(n)): raise RuntimeError('row_index is not contiguous 0..N-1')
    hashes=[r['sequence_sha256'] for r in rows]
    if len(set(hashes))!=n: raise RuntimeError('duplicate sequence_sha256 in manifest')
    for i,r in enumerate(rows):
        seq=canonical_sequence(r['sequence'])
        if len(seq)!=int(r['length']): raise RuntimeError(f'length mismatch row {i}')
        if sequence_sha(seq)!=r['sequence_sha256']: raise RuntimeError(f'sequence hash mismatch row {i}')
        if set(seq)-AA20: raise RuntimeError(f'noncanonical residue row {i}')
    src=Counter(r['source_fasta'] for r in rows)
    if src.get(POS.name,0)!=341 or src.get(NEG.name,0)!=6780 or len(src)!=2:
        raise RuntimeError(f'source-fasta composition drift: {dict(src)}')
    if d.get('manifest_sha256')!=sha256_file(man): raise RuntimeError('manifest audit hash binding mismatch')
    if d.get('pos_fasta_sha256')!=sha256_file(POS): raise RuntimeError('positive FASTA hash drift')
    if d.get('neg_fasta_sha256')!=sha256_file(NEG): raise RuntimeError('negative FASTA hash drift')
    if d.get('environment_gate_sha256')!=sha256_file(env): raise RuntimeError('environment-gate hash binding mismatch')
    if e.get('status')!='PASS' or e.get('protected_test_loaded') is not False: raise RuntimeError('environment gate is not valid PASS/sealed')
    if [m.get('key') for m in e.get('models',[])] != list(BACKBONES): raise RuntimeError('backbone drift in environment gate')
    report={
        'status':'PASS','gate_revision':'1.7','rows':n,'positive':pos,'negative':neg,
        'unique_sequences':len(set(hashes)),'source_counts':dict(src),'manifest_sha256':sha256_file(man),
        'manifest_audit_sha256':sha256_file(aud),'environment_gate_sha256':sha256_file(env),
        'scientific_backbones':list(BACKBONES),'technical_exclusions':TECHNICAL_EXCLUSIONS,
        'protected_test_loaded':False,
    }
    out=AUDITS/'STAGE5A_DEV_MANIFEST_INTEGRITY_GATE.json'; atomic_json(out,report)
    print('='*116); print('STAGE 5A DEVELOPMENT MANIFEST INTEGRITY GATE: PASS'); print('='*116)
    print('Rows / + / -       :',n,'/',pos,'/',neg)
    print('Unique sequences   :',len(set(hashes)))
    print('Manifest SHA256    :',report['manifest_sha256'])
    print('Audit SHA256       :',report['manifest_audit_sha256'])
    print('Environment SHA256 :',report['environment_gate_sha256'])
    print('Protected test     : NOT LOADED / SEALED')
    print('NEXT: run 42p residue-cache VRAM pilot on both finalized ESM2 backbones.')

if __name__=='__main__': main()
