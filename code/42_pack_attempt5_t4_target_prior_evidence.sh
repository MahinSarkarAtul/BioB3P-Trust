#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="${1:-$HOME/BioB3P_Trust}"
PROJECT_ROOT="$(cd "$PROJECT_ROOT" && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
ZIP="$HOME/BioB3P_Attempt5_T4_TargetPrior_Evidence_${STAMP}.zip"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
PKG="$TMP/package"
mkdir -p "$PKG"

FILES=(
  "code/40_attempt5_lock_t4_target_prior_v1.py"
  "code/41_attempt5_t4_target_prior_decision_audit_v1.py"
  "code/42_pack_attempt5_t4_target_prior_evidence.sh"
  "locks/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_DECISION_LOCK_v1.0.json"
  "audits/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_AUDIT_SUMMARY.json"
  "audits/attempt5_t4_target_prior_v1/SHA256_ATTEMPT5_T4_TARGET_PRIOR_EVIDENCE.csv"
  "results/attempt5_t4_target_prior_v1/TABLE_ATTEMPT5_T4_TARGET_PRIOR_PAIRED_OUTER.csv"
  "results/attempt5_t4_target_prior_v1/TABLE_ATTEMPT5_T4_TARGET_PRIOR_SEED_SUMMARY.csv"
  "results/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_OOF_DECISIONS.csv"
  "reports/attempt5_t4_target_prior_v1/ATTEMPT5_T4_TARGET_PRIOR_REPORT.txt"
)

for rel in "${FILES[@]}"; do
  src="$PROJECT_ROOT/$rel"
  [[ -f "$src" ]] || { echo "ERROR: missing required evidence file: $src" >&2; exit 2; }
  mkdir -p "$PKG/$(dirname "$rel")"
  cp -a "$src" "$PKG/$rel"
done

if [[ -d "$PROJECT_ROOT/reports/attempt5_t4_target_prior_v1/figures" ]]; then
  mkdir -p "$PKG/reports/attempt5_t4_target_prior_v1"
  cp -a "$PROJECT_ROOT/reports/attempt5_t4_target_prior_v1/figures" "$PKG/reports/attempt5_t4_target_prior_v1/"
fi

cat > "$PKG/README.txt" <<'EOF'
BioB3P-Trust Attempt5 T4 target-prior decision-policy evidence.
Development-only. No protected benchmark predictions/data are included.
No model training is performed by this phase.
EOF

(
  cd "$PKG"
  find . -type f -print0 | sort -z | xargs -0 sha256sum > SHA256_PACKAGE.txt
)
(
  cd "$TMP"
  zip -qr "$ZIP" package
)

echo "ATTEMPT5 TARGET-PRIOR EVIDENCE ZIP: READY"
echo "$ZIP"
sha256sum "$ZIP"
