#!/usr/bin/env bash
set -euo pipefail

# BioB3P-Trust — Stage 4C safe in-place TabPFN 8.4.0 upgrade helper.
# Uses the existing fedssp_gpu environment only. No new conda environment is created.
# Default action is DRY RUN. Use --apply only after the dry-run reports SAFE.

MODE="${1:---dry-run}"
if [[ "$MODE" != "--dry-run" && "$MODE" != "--apply" ]]; then
  echo "Usage: bash code/00_stage4c_safe_upgrade_tabpfn840.sh [--dry-run|--apply]" >&2
  exit 2
fi

ROOT="${BIOB3P_ROOT:-$HOME/BioB3P_Trust}"
AUDIT="$ROOT/audits/stage4c_tabpfn3_modern_v1/env_upgrade"
mkdir -p "$AUDIT"

python - <<'PY' > "$AUDIT/ENV_BEFORE.txt"
import importlib.metadata as md, platform, sys
names=["tabpfn","torch","numpy","scipy","scikit-learn","pandas","transformers","huggingface-hub","lightgbm","pydantic","pydantic-settings"]
print("python",sys.version.replace("\n"," "))
print("platform",platform.platform())
for n in names:
    try: print(n, md.version(n))
    except md.PackageNotFoundError: print(n,"<NOT_INSTALLED>")
PY

REPORT="$AUDIT/pip_dryrun_report.json"
LOG="$AUDIT/pip_dryrun_console.txt"
python -m pip install --dry-run --no-cache-dir --upgrade-strategy only-if-needed \
  --report "$REPORT" "tabpfn==8.4.0" 2>&1 | tee "$LOG"

python - "$REPORT" <<'PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1]); obj=json.loads(p.read_text())
protected={"torch","numpy","scipy","scikit-learn","pandas","transformers"}
inst=[]
for x in obj.get("install",[]):
    md=x.get("metadata",{})
    name=str(md.get("name","")).lower().replace("_","-")
    ver=str(md.get("version",""))
    inst.append((name,ver))
changed=[(n,v) for n,v in inst if n in protected]
print("\n=== STAGE 4C TABPFN 8.4.0 DRY-RUN AUDIT ===")
print("Planned package changes:")
for n,v in inst: print(f"  {n}=={v}")
if changed:
    print("\nUNSAFE: protected core package(s) would change:")
    for n,v in changed: print(f"  {n} -> {v}")
    print("Do NOT apply. Send this dry-run output for review.")
    sys.exit(3)
print("\nSAFE: pip does not plan to change protected core packages.")
PY

if [[ "$MODE" == "--dry-run" ]]; then
  echo
  echo "DRY RUN COMPLETE. No package was changed."
  echo "If the audit says SAFE, apply with:"
  echo "  bash code/00_stage4c_safe_upgrade_tabpfn840.sh --apply"
  exit 0
fi

cp "$AUDIT/ENV_BEFORE.txt" "$AUDIT/ENV_BEFORE_APPLY.txt"
python -m pip install --no-cache-dir --upgrade-strategy only-if-needed "tabpfn==8.4.0"

python - <<'PY' > "$AUDIT/ENV_AFTER.txt"
import importlib.metadata as md, platform, sys
names=["tabpfn","torch","numpy","scipy","scikit-learn","pandas","transformers","huggingface-hub","lightgbm","pydantic","pydantic-settings"]
print("python",sys.version.replace("\n"," "))
print("platform",platform.platform())
for n in names:
    try: print(n, md.version(n))
    except md.PackageNotFoundError: print(n,"<NOT_INSTALLED>")
PY

python - "$AUDIT/ENV_BEFORE_APPLY.txt" "$AUDIT/ENV_AFTER.txt" <<'PY'
import sys
from pathlib import Path
protected={"torch","numpy","scipy","scikit-learn","pandas","transformers"}
def parse(p):
    d={}
    for line in Path(p).read_text().splitlines():
        parts=line.split(maxsplit=1)
        if len(parts)==2: d[parts[0]]=parts[1]
    return d
b=parse(sys.argv[1]); a=parse(sys.argv[2])
if a.get("tabpfn")!="8.4.0":
    raise SystemExit(f"FAIL: tabpfn is {a.get('tabpfn')}, expected 8.4.0")
bad=[]
for n in protected:
    if b.get(n)!=a.get(n): bad.append((n,b.get(n),a.get(n)))
if bad:
    print("FAIL: protected package changed unexpectedly after install:")
    for row in bad: print(row)
    raise SystemExit(4)
print("STAGE 4C TABPFN 8.4.0 UPGRADE: PASS")
print("Protected core package versions are unchanged.")
PY
