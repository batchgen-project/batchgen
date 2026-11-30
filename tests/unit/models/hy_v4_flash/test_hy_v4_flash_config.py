"""HY4 flash / A12B config gates: real-config resolution, tamper refusals,
cross-line dispatch isolation."""

import copy
import json
from pathlib import Path

import pytest

from batchgen.models.hy.hy_v4_flash.config import HyV4FlashConfig

FIXTURE = Path(__file__).parent / "hf_config_tencent_hy4_flash.json"


@pytest.fixture(scope="module")
def hf():
    return json.loads(FIXTURE.read_text())


@pytest.fixture()
def cfg(hf):
    c = HyV4FlashConfig.from_hf(hf)
    c.validate()
    return c


class TestRealConfigResolution:
    def test_release_facts(self, cfg):
        assert cfg.model_type == "hy_v4_flash"
        assert cfg.num_hidden_layers == 42
        assert cfg.layer_types.count("deepseek_sparse_attention") == 12
        assert cfg.layer_types.count("sliding_attention") == 30
        assert cfg.indexer_types == ["full"] * 42
        assert cfg.use_compressed_indexer is True
        assert cfg.compressed_indexer["compress_ratio"] == 4
        assert cfg.compressed_indexer["group_topk"] == 512
        assert cfg.compressed_indexer["key_pooling"] == "gated"
        assert cfg.engram["layer_ids"] == [2, 12, 22, 32]
        assert cfg.engram["max_ngram_size"] == 3
        assert cfg.n_routed_experts == 512
        assert cfg.num_experts_per_tok == 16
        assert cfg.routed_scaling_factor == pytest.approx(3.998)
        assert cfg.sandwich_norm is True
        assert cfg.num_attention_heads == 32
        assert cfg.swa_num_attention_heads == 64
        assert cfg.sliding_window == 512
        assert cfg.vocab_size == 120832
        assert cfg.eos_token_id == [120025]

    def test_per_layer_type_rope(self, cfg):
        dsa = cfg.rope_parameters["deepseek_sparse_attention"]
        swa = cfg.rope_parameters["sliding_attention"]
        assert dsa["rope_theta"] == 10000000
        assert swa["rope_theta"] == 10000
        assert dsa["mrope_section"] == swa["mrope_section"] == [12, 10, 10]

    def test_engram_prime_table_carried(self, cfg):
        tbl = cfg.engram["layer_head_vocab_sizes"]
        vals = [v for layer in tbl.values() for grp in layer for v in grp]
        assert len(vals) == 64
        assert len(set(vals)) == 64  # all distinct primes
        assert min(vals) == 10312007 and max(vals) == 10313201


class TestTamperRefusals:
    def test_missing_required_key_raises(self, hf):
        bad = copy.deepcopy(hf)
        del bad["text_config"]["compressed_indexer_compress_ratio"]
        with pytest.raises(ValueError, match="missing required"):
            HyV4FlashConfig.from_hf(bad)

    def test_full_indexer_checkpoint_refused(self, hf):
        bad = copy.deepcopy(hf)
        bad["text_config"]["use_compressed_indexer"] = False
        with pytest.raises(ValueError, match="compressed"):
            HyV4FlashConfig.from_hf(bad)

    def test_unknown_layer_kind_refused(self, hf):
        bad = copy.deepcopy(hf)
        bad["text_config"]["layer_types"] = (
            ["flash_attention"] + bad["text_config"]["layer_types"][1:])
        cfg = HyV4FlashConfig.from_hf(bad)
        with pytest.raises(ValueError, match="refused by name"):
            cfg.validate()

    def test_missing_swa_rope_block_refused(self, hf):
        bad = copy.deepcopy(hf)
        bad["text_config"]["rope_parameters"] = {
            "deepseek_sparse_attention":
                bad["text_config"]["rope_parameters"][
                    "deepseek_sparse_attention"],
        }
        cfg = HyV4FlashConfig.from_hf(bad)
        with pytest.raises(ValueError, match="rope_parameters has no block"):
            cfg.validate()

    def test_engram_layer_without_vocab_entry_refused(self, hf):
        bad = copy.deepcopy(hf)
        bad["text_config"]["engram_layer_ids"] = [2, 12, 22, 32, 40]
        cfg = HyV4FlashConfig.from_hf(bad)
        with pytest.raises(ValueError, match="engram layer 40"):
            cfg.validate()


class TestDispatchIsolation:
    def test_flash_names_resolve_to_flash_stub(self):
        from batchgen.get_initializer import get_initializer
        from batchgen.models.hy.hy_v4_flash.hy_v4_flash_initializer import (
            HyV4FlashInitializer,
        )
        for name in ("tencent/hy4-flash", "hy4-a12b"):
            assert get_initializer(name) is HyV4FlashInitializer
        with pytest.raises(NotImplementedError, match="hy_v4_flash"):
            HyV4FlashInitializer(input_arguments=None)

    def test_a49b_names_still_resolve_to_a49b(self):
        from batchgen.get_initializer import get_initializer
        from batchgen.models.hy.hy_v4.hy_v4_initializer import HyV4Initializer
        assert get_initializer("tencent/hy4") is HyV4Initializer

    def test_psm_dispatch(self):
        from batchgen.get_parallel_strategy_manager import (
            get_parallel_strategy_manager,
        )
        from batchgen.models.hy.hy_v4_flash.Parallel_Strategy_Manager import (
            HyV4FlashParallelStrategyManager,
        )
        assert get_parallel_strategy_manager(
            "tencent/hy4-flash") is HyV4FlashParallelStrategyManager
        with pytest.raises(NotImplementedError, match="layout"):
            HyV4FlashParallelStrategyManager()

    def test_bare_family_name_unsupported(self):
        from batchgen.get_initializer import get_initializer
        with pytest.raises(ValueError, match="Unsupported"):
            get_initializer("hy4")
