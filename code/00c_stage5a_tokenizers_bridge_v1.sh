#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-}"
if [[ "$MODE" != "--audit" && "$MODE" != "--apply" && "$MODE" != "--verify" && "$MODE" != "--rollback" ]]; then
  echo "Usage: bash code/00c_stage5a_tokenizers_bridge_v1.sh {--audit|--apply|--verify|--rollback}"
  exit 2
fi

ROOT="${HOME}/BioB3P_Trust"
AUDIT_DIR="${ROOT}/audits/stage5a_sequence_peft_v1/esmc_tokenizers_bridge"
TRANSFORMERS_SHA_FILE="${ROOT}/audits/stage5a_sequence_peft_v1/esmc_transformers_bridge/TRANSFORMERS_MAIN_RESOLVED_SHA.txt"
mkdir -p "$AUDIT_DIR"

BEFORE="$AUDIT_DIR/PACKAGES_BEFORE.txt"
AFTER="$AUDIT_DIR/PACKAGES_AFTER.txt"
LOCK_JSON="$AUDIT_DIR/TOKENIZERS_BRIDGE_LOCK.json"
PIP_CHECK_BEFORE="$AUDIT_DIR/PIP_CHECK_BEFORE.txt"
PIP_CHECK_AFTER="$AUDIT_DIR/PIP_CHECK_AFTER.txt"

snapshot() {
python - <<'PY'
import importlib.metadata as md
pkgs=[
    'torch','numpy','scipy','scikit-learn','pandas','tabpfn',
    'peft','accelerate','huggingface-hub','tokenizers','transformers',
    'safetensors','regex'
]
for p in pkgs:
    try:
        print(f"{p}\t{md.version(p)}")
    except Exception:
        print(f"{p}\tMISSING")
PY
}

read_direct_commit() {
python - <<'PY'
import importlib.metadata as md, json
try:
    dist=md.distribution('transformers')
    txt=dist.read_text('direct_url.json')
    obj=json.loads(txt) if txt else {}
    print(((obj.get('vcs_info') or {}).get('commit_id')) or '')
except Exception:
    print('')
PY
}

protected_diff_check() {
python - "$BEFORE" "$AFTER" <<'PY'
import sys
from pathlib import Path
# tokenizers is intentionally allowed to change 0.22.2 -> 0.23.1.
protected={
    'torch','numpy','scipy','scikit-learn','pandas','tabpfn',
    'peft','accelerate','huggingface-hub','transformers','safetensors','regex'
}
def read(path):
    d={}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        k,v=line.split('\t',1)
        d[k]=v
    return d
b,a=read(sys.argv[1]),read(sys.argv[2])
bad=[(k,b.get(k),a.get(k)) for k in sorted(protected) if b.get(k)!=a.get(k)]
if bad:
    print('UNSAFE: unexpected package drift detected:')
    for x in bad:
        print(' ',x)
    raise SystemExit(3)
print('PASS: all protected packages remained unchanged.')
print('INTENTIONAL CHANGE: tokenizers', b.get('tokenizers'), '->', a.get('tokenizers'))
if a.get('tokenizers') != '0.23.1':
    raise SystemExit(f"ERROR: tokenizers ended at {a.get('tokenizers')} instead of 0.23.1")
PY
}

verify_state() {
  [[ -f "$TRANSFORMERS_SHA_FILE" ]] || {
    echo "ERROR: missing pinned Transformers SHA file: $TRANSFORMERS_SHA_FILE"
    exit 5
  }
  EXPECTED_SHA=$(tr -d '[:space:]' < "$TRANSFORMERS_SHA_FILE")
  [[ "$EXPECTED_SHA" =~ ^[0-9a-f]{40}$ ]] || {
    echo "ERROR: malformed pinned Transformers SHA: $EXPECTED_SHA"
    exit 6
  }

  python - "$EXPECTED_SHA" "$LOCK_JSON" <<'PY'
import importlib.metadata as md
import json, sys
from pathlib import Path

expected_sha=sys.argv[1]
lock_path=Path(sys.argv[2])

# Read distribution metadata first; this does not require importing transformers.
tf_dist=md.distribution('transformers')
tf_version=md.version('transformers')
tok_version=md.version('tokenizers')
direct_txt=tf_dist.read_text('direct_url.json')
direct=json.loads(direct_txt) if direct_txt else {}
commit=((direct.get('vcs_info') or {}).get('commit_id'))

print('Transformers metadata:', tf_version)
print('Transformers VCS     :', commit or 'UNKNOWN')
print('Tokenizers metadata  :', tok_version)

if commit != expected_sha:
    raise RuntimeError(f'Installed Transformers commit {commit!r} != pinned {expected_sha!r}')
if tok_version != '0.23.1':
    raise RuntimeError(f'tokenizers {tok_version} != required frozen 0.23.1')

# Runtime import validation after metadata checks.
import torch, numpy, scipy, sklearn, pandas
import transformers, tokenizers, peft, accelerate, tabpfn
from transformers import AutoConfig, AutoTokenizer

print('Transformers runtime :', transformers.__version__)
print('Tokenizers runtime   :', tokenizers.__version__)
print('Torch                :', torch.__version__)
print('NumPy                :', numpy.__version__)
print('SciPy                :', scipy.__version__)
print('sklearn              :', sklearn.__version__)
print('pandas               :', pandas.__version__)
print('PEFT                 :', peft.__version__)
print('Accelerate           :', accelerate.__version__)
print('TabPFN import        : PASS')

if tokenizers.__version__ != '0.23.1':
    raise RuntimeError('tokenizers runtime/metadata mismatch')
if scipy.__version__ != md.version('scipy'):
    raise RuntimeError(f'SciPy runtime/metadata mismatch: {scipy.__version__} vs {md.version("scipy")}')

cfg=AutoConfig.from_pretrained('biohub/ESMC-300M', local_files_only=True)
tok=AutoTokenizer.from_pretrained('biohub/ESMC-300M', local_files_only=True)
if getattr(cfg,'model_type',None) != 'esmc':
    raise RuntimeError(f'ESMC AutoConfig registration failed: {getattr(cfg,"model_type",None)!r}')
print('ESMC AutoConfig      : PASS', cfg.__class__.__name__)
print('ESMC tokenizer       : PASS', tok.__class__.__name__)

obj={
    'status':'PASS',
    'transformers_version_metadata':tf_version,
    'transformers_version_runtime':transformers.__version__,
    'transformers_commit':commit,
    'pinned_transformers_commit':expected_sha,
    'tokenizers_version_metadata':tok_version,
    'tokenizers_version_runtime':tokenizers.__version__,
    'torch':torch.__version__,
    'numpy':numpy.__version__,
    'scipy_runtime':scipy.__version__,
    'scipy_metadata':md.version('scipy'),
    'sklearn':sklearn.__version__,
    'pandas':pandas.__version__,
    'peft':peft.__version__,
    'accelerate':accelerate.__version__,
    'esmc_config_class':cfg.__class__.__name__,
    'esmc_tokenizer_class':tok.__class__.__name__,
}
lock_path.parent.mkdir(parents=True, exist_ok=True)
tmp=lock_path.with_suffix('.json.tmp')
tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
tmp.replace(lock_path)
print('STAGE 5A ESMC TOKENIZERS BRIDGE: PASS')
print('Audit lock           :', lock_path)
PY
}

if [[ "$MODE" == "--audit" ]]; then
  echo "=== STAGE 5A TOKENIZERS BRIDGE AUDIT ==="
  snapshot
  echo
  echo "Pinned Transformers SHA file: $TRANSFORMERS_SHA_FILE"
  if [[ -f "$TRANSFORMERS_SHA_FILE" ]]; then cat "$TRANSFORMERS_SHA_FILE"; else echo "MISSING"; fi
  echo "Installed Transformers commit: $(read_direct_commit)"
  echo
  echo "pip check:"
  python -m pip check || true
  echo
  echo "No package was changed."
  exit 0
fi

if [[ "$MODE" == "--rollback" ]]; then
  echo "Rollback is intentionally explicit: restoring tokenizers 0.22.2 only."
  echo "NOTE: Transformers source main may not import with tokenizers 0.22.2; use only if also rolling Transformers back to 5.15.1."
  python -m pip install --no-cache-dir --no-deps --force-reinstall 'tokenizers==0.22.2'
  exit 0
fi

if [[ "$MODE" == "--apply" ]]; then
  snapshot > "$BEFORE"
  python -m pip check > "$PIP_CHECK_BEFORE" 2>&1 || true
  echo "Installing EXACT tokenizers==0.23.1 with --no-deps."
  echo "No other package is permitted to change."
  python -m pip install --no-cache-dir --no-deps --force-reinstall 'tokenizers==0.23.1'
  snapshot > "$AFTER"
  protected_diff_check
  python -m pip check > "$PIP_CHECK_AFTER" 2>&1 || {
    echo "ERROR: pip check still reports broken requirements after tokenizers bridge:"
    cat "$PIP_CHECK_AFTER"
    exit 7
  }
fi

# --apply falls through; --verify enters here.
verify_state
