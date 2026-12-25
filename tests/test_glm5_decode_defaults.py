from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WRAPPERS = ROOT / "batchgen/models/glm/glm5/wrappers.py"
FLASHMLA_BACKEND = ROOT / "batchgen/ops/attention/mla/flashmla_backend.py"


def test_glm5_dsa_uses_eager_layer_dispatch():
    source = WRAPPERS.read_text().split("def _forward_decode_dsa(", 1)[1]
    assert "return self._forward_decode_dsa_eager(" in source.split("def ", 1)[0]


def test_glm5_dense_mla_uses_shared_bf16_decode():
    source = WRAPPERS.read_text().split("def _forward_decode(", 1)[1]
    assert "self.module.decoding_attn_mode_3_bf16(" in source.split("def ", 1)[0]


def test_glm5_dense_decode_defaults_to_shared_pagekv_backend():
    source = WRAPPERS.with_name("Parallel_Strategy_Manager.py").read_text()
    assert '"decoding_attn_mode_3_bf16", types.MethodType( mla_decoding_flashmla_attn_mode_3_bf16_with_pagekv,' in " ".join(source.split())


def test_glm5_shared_pagekv_backend_passes_kv_lora_rank_to_flashmla():
    source = FLASHMLA_BACKEND.read_text()
    assert "def mla_decoding_flashmla_attn_mode_3_bf16_with_pagekv(" in source
    assert "cache_seqlens,\n\t\t\tself.kv_lora_rank," in source
