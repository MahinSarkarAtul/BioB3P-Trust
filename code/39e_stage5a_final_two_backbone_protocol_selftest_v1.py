#!/usr/bin/env python3
from stage5a_common_v1 import BACKBONES, TECHNICAL_EXCLUSIONS, FROZEN_SEEDS, OUTER_FOLDS
assert list(BACKBONES)==['E2_150','E2_650'], BACKBONES
assert TECHNICAL_EXCLUSIONS['EC_300']['status']=='TECHNICAL_NO_GO_PRE_RESULT'
assert len(FROZEN_SEEDS)*OUTER_FOLDS*len(BACKBONES)==30
assert BACKBONES['E2_150']['expected_hidden']==640
assert BACKBONES['E2_650']['expected_hidden']==1280
print('PASS finalized scientific backbones: E2_150, E2_650')
print('PASS EC_300 pre-result technical exclusion is explicit')
print('PASS frozen-screen design: 2 backbones × 3 seeds × 5 folds = 30 outer evaluations')
print('STAGE 5A FINAL TWO-BACKBONE PROTOCOL SELF-TEST: PASS')
