#!/usr/bin/env python3
from __future__ import annotations
import csv, os, tempfile
from pathlib import Path
from stage5a_common_v1 import *

POS = ROOT/'external_repos/B3BPFN/data/final_model_split/train_pos.fasta'
NEG = ROOT/'external_repos/B3BPFN/data/final_model_split/train_neg_pool.fasta'
EXPECTED = {'rows':7121, 'positive':341, 'negative':6780}


def atomic_csv(path: Path, rows):
    if not rows:
        raise RuntimeError('Refusing to write an empty development manifest')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd,'w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def verify_env_gate():
    p=AUDITS/'STAGE5A_SEQUENCE_ENV_GATE.json'
    if not p.exists():
        raise RuntimeError('Missing Stage 5A environment gate. Run script 40 --offline first.')
    d=read_json(p)
    if d.get('status')!='PASS': raise RuntimeError('Stage 5A environment gate is not PASS')
    if d.get('protected_test_loaded') is not False: raise RuntimeError('Environment gate does not prove protected_test_loaded=False')
    got=[m.get('key') for m in d.get('models',[])]
    if got!=list(BACKBONES):
        raise RuntimeError(f'Environment-gate backbone drift: {got} != {list(BACKBONES)}')
    return p,d


def build_rows():
    if not POS.exists() or not NEG.exists():
        raise FileNotFoundError(f'Missing B-PRIMARY development FASTA(s): {POS} {NEG}')
    rows=[]; seen={}
    for label,path,prefix in [(1,POS,'P'),(0,NEG,'N')]:
        recs=parse_fasta(path)
        for j,(header,seq0) in enumerate(recs):
            seq=canonical_sequence(seq0)
            if not seq: raise RuntimeError(f'Empty development sequence: {header}')
            bad=sorted(set(seq)-AA20)
            if bad: raise RuntimeError(f'Noncanonical residues in development sequence {header}: {bad}')
            h=sequence_sha(seq)
            if h in seen:
                raise RuntimeError(f'Exact duplicate canonical sequence detected: {header} duplicates {seen[h]}')
            seen[h]=header
            rows.append({
                'row_index':len(rows),'record_id':header or f'{prefix}{j:06d}','label':label,
                'sequence':seq,'length':len(seq),'sequence_sha256':h,'source_fasta':path.name,
            })
    pos=sum(r['label']==1 for r in rows); neg=sum(r['label']==0 for r in rows)
    got={'rows':len(rows),'positive':pos,'negative':neg}
    if got!=EXPECTED: raise RuntimeError(f'B-PRIMARY development counts drifted: {got} expected {EXPECTED}')
    if len(seen)!=EXPECTED['rows']: raise RuntimeError('Sequence uniqueness invariant failed')
    return rows,seen


def main():
    ensure_dirs(); env_path,env=verify_env_gate(); rows,seen=build_rows()
    out=CACHE/'DEV_MANIFEST.csv'

    # Create candidate in the cache directory, hash it, then either atomically install it
    # or require exact identity with a pre-existing immutable manifest.
    fd,tmp=tempfile.mkstemp(prefix='DEV_MANIFEST.candidate.',suffix='.csv',dir=str(CACHE))
    os.close(fd); tmp=Path(tmp)
    try:
        atomic_csv(tmp,rows); candidate_sha=sha256_file(tmp)
        if out.exists():
            existing_sha=sha256_file(out)
            if existing_sha!=candidate_sha:
                raise RuntimeError(f'IMMUTABILITY VIOLATION: existing DEV_MANIFEST.csv SHA={existing_sha} differs from rebuilt SHA={candidate_sha}')
            tmp.unlink(); action='REUSED_IDENTICAL_EXISTING_MANIFEST'
        else:
            os.replace(tmp,out); action='CREATED_IMMUTABLE_MANIFEST'
    finally:
        if tmp.exists(): tmp.unlink()

    meta={
        'status':'PASS','builder_revision':'1.7-final-two-backbone','action':action,
        'rows':len(rows),'positive':EXPECTED['positive'],'negative':EXPECTED['negative'],
        'unique_sequence_sha256':len(seen),'min_length':min(r['length'] for r in rows),
        'max_length':max(r['length'] for r in rows),'mean_length':float(np.mean([r['length'] for r in rows])),
        'total_residues':int(sum(r['length'] for r in rows)),
        'pos_fasta':str(POS),'pos_fasta_sha256':sha256_file(POS),
        'neg_fasta':str(NEG),'neg_fasta_sha256':sha256_file(NEG),
        'environment_gate':str(env_path),'environment_gate_sha256':sha256_file(env_path),
        'scientific_backbones':list(BACKBONES),'technical_exclusions':TECHNICAL_EXCLUSIONS,
        'manifest':str(out),'manifest_sha256':sha256_file(out),'protected_test_loaded':False,
        'scope_note':'Only train_pos.fasta and train_neg_pool.fasta are parsed. No protected-test file is opened by this script.',
    }
    atomic_json(AUDITS/'STAGE5A_DEV_MANIFEST_AUDIT.json',meta)
    print('='*116); print('STAGE 5A DEVELOPMENT MANIFEST: PASS'); print('='*116)
    print('Action                  :',action)
    for k in ['rows','positive','negative','unique_sequence_sha256','min_length','max_length','mean_length','total_residues','manifest_sha256']:
        print(f'{k:24s}: {meta[k]}')
    print('Environment gate SHA256:',meta['environment_gate_sha256'])
    print('Manifest                :',out)
    print('Protected test          : NOT LOADED / SEALED')
    print('NEXT: run 41b integrity gate, then the residue-cache VRAM pilot.')

if __name__=='__main__': main()
