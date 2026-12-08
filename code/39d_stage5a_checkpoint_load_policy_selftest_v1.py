#!/usr/bin/env python3
from stage5a_common_v1 import _audit_loading_info

# ESM2: only MLM-head unexpected + pooler missing are permitted.
_audit_loading_info('E2_150', {
    'missing_keys':['pooler.dense.weight','pooler.dense.bias'],
    'unexpected_keys':['lm_head.bias','lm_head.dense.weight'],
    'mismatched_keys':[], 'error_msgs':[]})
print('PASS ESM2 known encoder/MLM-head load exceptions')

try:
    _audit_loading_info('E2_150', {'missing_keys':['encoder.layer.0.weight'], 'unexpected_keys':[], 'mismatched_keys':[], 'error_msgs':[]})
    raise AssertionError('unsafe ESM2 mismatch was accepted')
except RuntimeError:
    print('PASS ESM2 unknown mismatch fails loudly')

_audit_loading_info('EC_300', {'missing_keys':[], 'unexpected_keys':[], 'mismatched_keys':[], 'error_msgs':[]})
print('PASS ESM-C requires zero checkpoint-key mismatch')

try:
    _audit_loading_info('EC_300', {'missing_keys':['layers.0.self_attn.q_proj.weight'], 'unexpected_keys':['esmc.transformer.blocks.0.attn.layernorm_qkv.weight'], 'mismatched_keys':[], 'error_msgs':[]})
    raise AssertionError('unsafe ESM-C mismatch was accepted')
except RuntimeError:
    print('PASS ESM-C random-init/mapping failure cannot pass')

print('STAGE 5A CHECKPOINT-LOAD POLICY SELF-TEST: PASS')
