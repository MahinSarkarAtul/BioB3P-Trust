# BioB3P-Trust — Phase 0E correction note

## Why the first similarity run is not being interpreted

The Phase 0E v1 console output reported 15 `1.00_exact` nearest-training identities for the B3BPFN fixed test split even though the earlier exact-string audit had already verified that the B3BPFN train and test sequence sets are exactly disjoint.

Those two statements cannot both be interpreted as exact sequence equality.

The v1 script used the `matches / Result.length` statistics returned by `parasail.nw_stats_scan_16` and labeled numerical identity 1.0 as `1.00_exact`. That label was too strong without an explicit traceback/direct-string consistency check.

Parasail documents `nw` as Needleman-Wunsch global alignment and provides traceback-capable variants whose traceback strings include alignment gaps. Phase 0E v2 therefore computes identity directly from the full traceback strings and reserves the exact bin for direct canonical sequence equality.

## Evidence status

Still valid:
- all raw-file hashes
- dataset census
- exact duplicate results
- exact train/test overlap results
- B3BPFN exact-disjoint result
- DeepB3P/B3BPFN sequence-universe equivalence

Superseded:
- Phase 0E v1 nearest-training similarity CSV
- Phase 0E v1 nearest-training similarity summary

No model training should begin until Phase 0E v2 passes its fail-fast exact-identity consistency checks.
