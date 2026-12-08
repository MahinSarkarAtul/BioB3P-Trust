#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-}"
if [[ "$MODE" != "--resolve" && "$MODE" != "--apply" && "$MODE" != "--verify" && "$MODE" != "--rollback" ]]; then
  echo "Usage: bash code/00b_stage5a_esmc_transformers_bridge_v1.sh {--resolve|--apply|--verify|--rollback}"
  exit 2
fi

ROOT="${HOME}/BioB3P_Trust"
AUDIT_DIR="${ROOT}/audits/stage5a_sequence_peft_v1/esmc_transformers_bridge"
mkdir -p "$AUDIT_DIR"
SHA_FILE="$AUDIT_DIR/TRANSFORMERS_MAIN_RESOLVED_SHA.txt"
BEFORE="$AUDIT_DIR/CORE_VERSIONS_BEFORE.txt"
AFTER="$AUDIT_DIR/CORE_VERSIONS_AFTER.txt"
LOCK_JSON="$AUDIT_DIR/TRANSFORMERS_SOURCE_LOCK.json"

snapshot() {
python - <<'PY'
import importlib.metadata as md
pkgs=['torch','numpy','scipy','scikit-learn','pandas','tabpfn','peft','accelerate','huggingface-hub','tokenizers','transformers']
for p in pkgs:
    try: print(f"{p}\t{md.version(p)}")
    except Exception: print(f"{p}\tMISSING")
PY
}

protected_diff_check() {
  python - "$BEFORE" "$AFTER" <<'PY'
import sys
from pathlib import Path
protected={'torch','numpy','scipy','scikit-learn','pandas','tabpfn','peft','accelerate','huggingface-hub','tokenizers'}
def read(p):
    d={}
    for line in Path(p).read_text().splitlines():
        if not line.strip(): continue
        k,v=line.split('\t',1); d[k]=v
    return d
b,a=read(sys.argv[1]),read(sys.argv[2])
bad=[(k,b.get(k),a.get(k)) for k in sorted(protected) if b.get(k)!=a.get(k)]
if bad:
    print('UNSAFE: protected package drift detected:')
    for x in bad: print(' ',x)
    raise SystemExit(3)
print('PASS: protected/core Stage 5A packages are unchanged.')
PY
}

if [[ "$MODE" == "--resolve" ]]; then
  echo "Resolving current Hugging Face Transformers main commit WITHOUT changing the environment..."
  command -v git >/dev/null || { echo "ERROR: git is required."; exit 3; }
  SHA=$(git ls-remote https://github.com/huggingface/transformers.git refs/heads/main | awk '{print $1}')
  [[ "$SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "ERROR: could not resolve a 40-character commit SHA."; exit 4; }
  printf '%s\n' "$SHA" > "$SHA_FILE"
  echo "RESOLVED TRANSFORMERS MAIN SHA: $SHA"
  echo "Saved: $SHA_FILE"
  echo "No package was changed."
  exit 0
fi

if [[ "$MODE" == "--rollback" ]]; then
  echo "Rolling Transformers back to stable 5.15.1 only; no dependency changes..."
  python -m pip install --no-cache-dir --no-deps --force-reinstall 'transformers==5.15.1'
  python - <<'PY'
import transformers
print('Transformers rollback version:', transformers.__version__)
assert transformers.__version__ == '5.15.1'
PY
  exit 0
fi

if [[ "$MODE" == "--apply" ]]; then
  [[ -f "$SHA_FILE" ]] || { echo "ERROR: missing $SHA_FILE. Run --resolve first."; exit 5; }
  SHA=$(tr -d '[:space:]' < "$SHA_FILE")
  [[ "$SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "ERROR: malformed resolved SHA."; exit 6; }
  snapshot > "$BEFORE"
  echo "Installing ONLY Transformers source code at pinned commit: $SHA"
  echo "No dependencies will be installed or changed."
  python -m pip install --no-cache-dir --no-deps --force-reinstall \
    "git+https://github.com/huggingface/transformers.git@${SHA}"
  snapshot > "$AFTER"
  protected_diff_check
fi

# --apply falls through to verification; --verify enters here directly.
python - "$SHA_FILE" "$LOCK_JSON" <<'PY'
import importlib.metadata as md, json, sys
from pathlib import Path
import torch
import transformers, peft, accelerate, tabpfn
from transformers import AutoConfig, AutoTokenizer, AutoModel
sha_file=Path(sys.argv[1]); lock_path=Path(sys.argv[2])
expected_sha=sha_file.read_text().strip() if sha_file.exists() else None
try:
    dist=md.distribution('transformers')
    direct=dist.read_text('direct_url.json')
    direct_obj=json.loads(direct) if direct else {}
except Exception:
    direct_obj={}
commit=((direct_obj.get('vcs_info') or {}).get('commit_id'))
print('Transformers      :', transformers.__version__)
print('PEFT              :', peft.__version__)
print('Accelerate        :', accelerate.__version__)
print('Torch             :', torch.__version__)
print('TabPFN import     : PASS')
print('Transformers VCS  :', commit or 'not-vcs/unknown')
if expected_sha and commit and commit != expected_sha:
    raise RuntimeError(f'Installed Transformers commit {commit} != resolved/pinned {expected_sha}')
# Critical native ESMC registration check.
cfg=AutoConfig.from_pretrained('biohub/ESMC-300M', local_files_only=True)
if getattr(cfg,'model_type',None)!='esmc':
    raise RuntimeError(f'ESMC config registration failed: model_type={getattr(cfg,"model_type",None)}')
tok=AutoTokenizer.from_pretrained('biohub/ESMC-300M', local_files_only=True)
print('ESMC AutoConfig   : PASS', cfg.__class__.__name__)
print('ESMC tokenizer    : PASS', tok.__class__.__name__)
# Do not instantiate the 300M model here; the Stage 5A env gate performs the model-load smoke.
obj={
  'status':'PASS',
  'transformers_version':transformers.__version__,
  'transformers_commit':commit,
  'resolved_commit':expected_sha,
  'direct_url':direct_obj,
  'torch':torch.__version__,
  'peft':peft.__version__,
  'accelerate':accelerate.__version__,
  'esmc_config_class':cfg.__class__.__name__,
  'esmc_model_type':cfg.model_type,
}
lock_path.parent.mkdir(parents=True,exist_ok=True)
tmp=lock_path.with_suffix('.json.tmp'); tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)); tmp.replace(lock_path)
print('ESMC TRANSFORMERS SOURCE BRIDGE: PASS')
print('Audit lock        :', lock_path)
PY
