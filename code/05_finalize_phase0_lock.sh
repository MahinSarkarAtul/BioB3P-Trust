#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/BioB3P_Trust"

mkdir -p locks/phase0

echo "Creating Phase 0 evidence hash inventory..."

find data/manifests audits/phase0 protocols/environment protocols \
  -type f \
  ! -path '*/.git/*' \
  -print0 \
  | sort -z \
  | xargs -0 sha256sum \
  > locks/phase0/PHASE0_COMPLETE_SHA256.txt

date -Is > locks/phase0/PHASE0_LOCK_TIMESTAMP.txt

cat > locks/phase0/PHASE0_STATUS.txt <<'EOF'
BioB3P-Trust Phase 0 status: CLOSED

Validated:
- raw repository census
- exact within-file duplicates
- exact train/test overlaps
- DeepB3P/B3BPFN sequence-universe equivalence
- B3BPFN fixed split exact disjointness
- corrected global-alignment similarity audit (Phase 0E v2)

Policy:
- Phase 0E v1 similarity outputs are superseded.
- Raw data are not to be edited.
- B-PRIMARY protected test is not used for model selection.
- A-LIT is literature-comparable evaluation, not a tuning set.
EOF

echo "Phase 0 lock written:"
echo "  locks/phase0/PHASE0_COMPLETE_SHA256.txt"
echo "  locks/phase0/PHASE0_LOCK_TIMESTAMP.txt"
echo "  locks/phase0/PHASE0_STATUS.txt"
