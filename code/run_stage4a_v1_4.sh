#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/BioB3P_Trust"

if [[ "${CONDA_DEFAULT_ENV:-}" != "fedssp_gpu" ]]; then
  echo "ERROR: activate the trusted environment first:"
  echo "  conda activate fedssp_gpu"
  exit 2
fi

echo "================================================================================"
echo "BioB3P-Trust — Stage 4A v1.4"
echo "================================================================================"

mkdir -p audits locks protocols code results

echo
echo "[1/5] Lock Stage 4A protocol/code files"
python code/15_lock_stage4a_v1.py

echo
echo "[2/5] Re-run exact benchmark genealogy"
python code/11_genealogy_audit_v1.py | tee audits/stage4a_genealogy_v1_console.txt

echo
echo "[3/5] Audit released B3BPFN artifacts/software evidence"
python code/12_b3bpfn_artifact_audit_v1.py | tee audits/stage4a_b3bpfn_repro_v1_console.txt

echo
echo "[4/5] Freeze provenance of the already-used BioCore implementation"
python code/13_biocore_provenance_audit_v1.py | tee audits/stage4a_biocore_provenance_v1_console.txt

echo
echo "[5/5] RichRep / iFeatureOmega preflight"
python code/14_richrep_preflight_v1.py | tee audits/stage4a_richrep_preflight_v1_console.txt

echo
echo "================================================================================"
echo "STAGE 4A EXECUTION COMPLETE"
echo "================================================================================"
echo "Do NOT install TabPFN or iFeatureOmega yet."
echo "Do NOT run any protected-test modeling."
echo "Next decision is based on these audit outputs."
