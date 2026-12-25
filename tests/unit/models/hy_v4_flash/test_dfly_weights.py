"""Native five-layer publication and storage attachment."""
from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from batchgen.models.hy.hy_v4_flash.native import PublishedWeights
from batchgen.models.hy.hy_v4_flash.weight_map import DRAFT_QUANTIZED, GROUP_DRAFT, classify
from batchgen.models.hy.hy_v4_flash.weights import dfly_schema
from .test_eager import release as _release

release = _release


@pytest.mark.parametrize("precision", ["bf16", "fp8"])
def test_native_publication(release, precision):
    cfg = replace(release, quantization=precision)
    schema = dfly_schema(cfg)
    modules = defaultdict(dict)
    storage = SimpleNamespace(get_tensor=modules.__getitem__)
    for name, entry in schema.items():
        assert classify(name) == (GROUP_DRAFT, True)
        assert classify(name, load_dfly=True) == (GROUP_DRAFT, False)
        parent, _, leaf = name.rpartition(".")
        modules[parent][leaf] = torch.ones(1, dtype=getattr(torch, entry.dtype)).expand(entry.shape)
    attached = PublishedWeights(storage, {}, dfly_config=cfg)
    state = attached.get_weights(GROUP_DRAFT)
    for i in range(5):
        prefix = f"model.dfly_layers.{i}."
        assert state[prefix + "self_attn.post_proj_norm.weight"].shape == (3072,)
        assert state[prefix + "mlp.down_proj.weight"].shape == (3072, 9216)
        assert state[prefix + "mlp.gate_proj.weight"].shape == (9216, 3072)
        for projection in DRAFT_QUANTIZED:
            name = prefix + projection
            if precision == "fp8":
                assert state[name].dtype == torch.float8_e4m3fn
                scale = state[name + "_scale_inv"]
                assert scale.shape == tuple((s + 127)//128 for s in state[name].shape)
                assert scale.dtype == torch.bfloat16
            else:
                assert state[name].dtype == torch.bfloat16
                assert name + "_scale_inv" not in state
    parent = "model.dfly_layers.4.mlp.down_proj"
    del modules[parent]["weight_scale_inv" if precision == "fp8" else "weight"]
    with pytest.raises(ValueError, match="down_proj"):
        PublishedWeights(storage, {}, dfly_config=cfg)
