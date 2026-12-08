#!/usr/bin/env bash
set -euo pipefail
ROOT="${HOME}/BioB3P_Trust"
AUD="$ROOT/audits/stage5a_sequence_peft_v1/stable_stack_return"
mkdir -p "$AUD"
MODE="${1:---audit}"
snapshot(){ python - <<'PY'
import importlib.metadata as m
for p in ['torch','numpy','scipy','scikit-learn','pandas','tabpfn','peft','accelerate','huggingface-hub','tokenizers','transformers','safetensors']:
    try: print(f'{p}\t{m.version(p)}')
    except Exception as e: print(f'{p}\tMISSING:{e}')
PY
}
if [[ "$MODE" == "--audit" ]]; then
  echo '=== CURRENT STAGE 5A STACK ==='; snapshot
  echo 'Finalized target: transformers=5.15.1, tokenizers=0.22.2; all other listed packages unchanged.'
  exit 0
fi
[[ "$MODE" == "--apply" ]] || { echo 'Use --audit or --apply'; exit 2; }
snapshot > "$AUD/BEFORE.tsv"
python -m pip install --no-cache-dir --force-reinstall --no-deps 'transformers==5.15.1' 'tokenizers==0.22.2'
snapshot > "$AUD/AFTER.tsv"
python - "$AUD/BEFORE.tsv" "$AUD/AFTER.tsv" <<'PY'
import sys
from pathlib import Path
def rd(p):
 d={}
 for l in Path(p).read_text().splitlines():
  k,v=l.split('\t',1); d[k]=v
 return d
b,a=rd(sys.argv[1]),rd(sys.argv[2])
allowed={'transformers','tokenizers'}
changed={k:(b.get(k),a.get(k)) for k in sorted(set(b)|set(a)) if b.get(k)!=a.get(k)}
bad={k:v for k,v in changed.items() if k not in allowed}
if bad: raise SystemExit(f'PROTECTED PACKAGE DRIFT: {bad}')
if a.get('transformers')!='5.15.1' or a.get('tokenizers')!='0.22.2': raise SystemExit(f'Target versions not reached: {a}')
print('PASS: only Transformers/tokenizers changed and stable target versions are exact.')
print('INTENTIONAL CHANGES:',changed)
PY
python - <<'PY'
import torch, numpy, scipy, sklearn, pandas, transformers, tokenizers, peft, accelerate, tabpfn, importlib.metadata as md
assert scipy.__version__==md.version('scipy')=='1.15.2'
assert transformers.__version__=='5.15.1'
assert tokenizers.__version__=='0.22.2'
print('Runtime import check: PASS')
print('Torch',torch.__version__,'CUDA',torch.cuda.is_available())
print('Transformers',transformers.__version__,'Tokenizers',tokenizers.__version__)
print('SciPy runtime/metadata',scipy.__version__,md.version('scipy'))
print('TabPFN import: PASS')
PY
python -m pip check | tee "$AUD/PIP_CHECK.txt"
python - <<'PY' "$AUD"
import json,sys,hashlib,datetime
from pathlib import Path
a=Path(sys.argv[1]);
def sha(p):
 h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
obj={'status':'PASS','decision':'Return Stage 5A to stable HF stack after EC_300 pre-result technical NO-GO','transformers':'5.15.1','tokenizers':'0.22.2','ec300':'TECHNICAL_NO_GO_PRE_RESULT','protected_test_loaded':False,'created_at':datetime.datetime.now().astimezone().isoformat(),'before_sha256':sha(a/'BEFORE.tsv'),'after_sha256':sha(a/'AFTER.tsv')}
(a/'STABLE_STACK_RETURN_LOCK.json').write_text(json.dumps(obj,indent=2,sort_keys=True))
print('Audit lock:',a/'STABLE_STACK_RETURN_LOCK.json')
PY
