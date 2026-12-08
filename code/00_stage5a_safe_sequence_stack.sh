#!/usr/bin/env bash
set -euo pipefail

MODE="${1:---dry-run}"
if [[ "$MODE" != "--dry-run" && "$MODE" != "--apply" ]]; then
  echo "Usage: $0 --dry-run | --apply" >&2
  exit 2
fi

ROOT="${HOME}/BioB3P_Trust"
AUDIT="${ROOT}/audits/stage5a_sequence_peft_v1/env_upgrade"
mkdir -p "$AUDIT"

TARGETS=("transformers==5.15.1" "peft==0.20.0" "accelerate==1.14.0")
PROTECTED=(torch numpy scipy scikit-learn pandas tabpfn)

python - <<'PY' > "$AUDIT/ENV_BEFORE.txt"
import importlib.metadata as md, sys
pkgs=['torch','numpy','scipy','scikit-learn','pandas','tabpfn','transformers','peft','accelerate','tokenizers','huggingface-hub','safetensors']
print('python', sys.version.replace('\n',' '))
for p in pkgs:
    try: print(p, md.version(p))
    except Exception: print(p, 'NOT_INSTALLED')
PY

REPORT="$AUDIT/PIP_DRY_RUN_REPORT.json"
echo "=== STAGE 5A SEQUENCE STACK DEPENDENCY AUDIT ==="
echo "Environment : ${CONDA_DEFAULT_ENV:-unknown}"
echo "Targets     : ${TARGETS[*]}"
echo
python -m pip install --no-cache-dir --dry-run --report "$REPORT" "${TARGETS[@]}"

python - "$REPORT" <<'PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1]); d=json.loads(p.read_text())
inst=d.get('install',[])
changes=[]
for x in inst:
    meta=x.get('metadata',{})
    name=(meta.get('name') or '').lower().replace('_','-')
    ver=meta.get('version','?')
    if name: changes.append((name,ver))
print('\n=== STAGE 5A DRY-RUN AUDIT ===')
if changes:
    print('Planned package changes:')
    for n,v in changes: print(f'  {n}=={v}')
else:
    print('No package changes required.')
protected={'torch','numpy','scipy','scikit-learn','pandas','tabpfn'}
bad=[(n,v) for n,v in changes if n in protected]
if bad:
    print('\nUNSAFE: pip proposes changing protected scientific/core packages:')
    for n,v in bad: print(f'  {n}=={v}')
    raise SystemExit(9)
print('\nSAFE: pip does not plan to change protected scientific/core packages.')
PY

if [[ "$MODE" == "--dry-run" ]]; then
  echo
  echo "DRY RUN COMPLETE. No package was changed."
  echo "If SAFE, apply with:"
  echo "  bash code/00_stage5a_safe_sequence_stack.sh --apply"
  exit 0
fi

echo
echo "=== APPLYING STAGE 5A SEQUENCE STACK ==="
python -m pip install --no-cache-dir "${TARGETS[@]}"

python - <<'PY' > "$AUDIT/ENV_AFTER.txt"
import importlib.metadata as md, sys
pkgs=['torch','numpy','scipy','scikit-learn','pandas','tabpfn','transformers','peft','accelerate','tokenizers','huggingface-hub','safetensors']
print('python', sys.version.replace('\n',' '))
for p in pkgs:
    try: print(p, md.version(p))
    except Exception: print(p, 'NOT_INSTALLED')
PY

python - "$AUDIT/ENV_BEFORE.txt" "$AUDIT/ENV_AFTER.txt" <<'PY'
import sys
from pathlib import Path

def load(p):
    d={}
    for line in Path(p).read_text().splitlines():
        if not line.strip(): continue
        k,*rest=line.split(maxsplit=1); d[k]=rest[0] if rest else ''
    return d
b,a=load(sys.argv[1]),load(sys.argv[2])
protected=['torch','numpy','scipy','scikit-learn','pandas','tabpfn']
bad=[(p,b.get(p),a.get(p)) for p in protected if b.get(p)!=a.get(p)]
if bad:
    print('ERROR: protected package drift after apply:')
    for x in bad: print(x)
    raise SystemExit(10)
print('APPLY PASS: protected scientific/core packages are unchanged.')
print('Stage 5A package versions:')
for p in ['transformers','peft','accelerate','tokenizers','huggingface-hub','safetensors']:
    print(f'  {p}: {a.get(p)}')
PY
