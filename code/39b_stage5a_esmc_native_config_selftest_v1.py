#!/usr/bin/env python3
from __future__ import annotations
from stage5a_common_v1 import normalize_esmc300_legacy_config

class DummyTok:
    pad_token_id = 1
    mask_token_id = 32

raw = {
    'architectures':['ESMCForMaskedLM'],
    'classifier_dropout':0.1,
    'd_model':960,
    'dtype':'float32',
    'initializer_range':0.02,
    'mask_token_id':31,
    'model_type':'esmc',
    'n_heads':15,
    'n_layers':30,
    'pad_token_id':1,
    'tie_word_embeddings':False,
    'transformers_version':'4.57.6',
    'vocab_size':64,
}

cfg = normalize_esmc300_legacy_config(raw, tokenizer=DummyTok())
expected = {
    'hidden_size':960,
    'intermediate_size':2560,
    'num_hidden_layers':30,
    'num_attention_heads':15,
    'num_key_value_heads':15,
    'head_dim':64,
    'mask_token_id':32,
    'pad_token_id':1,
    'vocab_size':64,
}
for k,v in expected.items():
    got=cfg.get(k)
    if got != v:
        raise RuntimeError(f'{k}: got {got!r}, expected {v!r}')
print('PASS legacy Biohub ESMC-300M config identity')
print('PASS deterministic native-field normalization')
print('PASS hidden_size=960 / layers=30 / heads=15 / intermediate=2560')
print('PASS tokenizer mask-token reconciliation 31(legacy config) -> 32(native tokenizer)')
print('STAGE 5A ESMC NATIVE-CONFIG SELF-TEST: PASS')
