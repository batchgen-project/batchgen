"""Independent released DFly inventory: real shapes, sparse headers, no GPU.

The JSON inventory transcribes the released checkpoint's 82 names and shapes;
it is deliberately not generated from the head or the production weight map.
Large payloads are sparse files. Parameter-server reads use meta tensors, so
these tests establish metadata/loading contracts, not checkpoint numerics.
"""

import json
from math import prod
from pathlib import Path

import pytest
import torch

from batchgen.models.hy.hy_v4 import hy_v4_parameter_server as ps
from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4.hy_v4_publication import build_publication_manifest
from batchgen.models.hy.hy_v4.weight_map import (
    GROUP_DFLY, GROUP_IHC, GROUP_VIT, classify, expected_tensor_names,
)
from batchgen.models.hy.hy_v4.weights import _target_name

FIXTURES = Path(__file__).parent
RELEASE_SHAPES = json.loads((FIXTURES / "dfly_tensor_shapes.json").read_text())
DFLY_SHARD = "model-00245-of-00245.safetensors"


def _sparse_safetensors(path, tensors):
    """Write real safetensors metadata without materializing large weights."""
    header, offset = {}, 0
    for name, (shape, dtype) in sorted(tensors.items()):
        end = offset + prod(shape) * {"BF16": 2, "F32": 4}[dtype]
        header[name] = dict(dtype=dtype, shape=list(shape), data_offsets=[offset, end])
        offset = end
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    with path.open("wb") as stream:
        stream.write(len(encoded).to_bytes(8, "little"))
        stream.write(encoded)
        stream.truncate(8 + len(encoded) + offset)


@pytest.mark.parametrize("dtype", ["BF16", "F32"])
@pytest.mark.parametrize("sink_dtype", ["BF16", "F32"])
def test_all_released_dfly_shapes_and_dtypes(tmp_path, monkeypatch, dtype, sink_dtype):
    def forbid_cuda(*args, **kwargs):
        pytest.fail("released DFly audit must not initialize CUDA")
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbid_cuda)
    cfg = HyV4Config.from_hf(json.loads((FIXTURES / "hf_config_tencent_hy4.json").read_text()))
    # Retain all released draft dimensions; shrink only the unrelated target.
    cfg.num_hidden_layers, cfg.vocab_size = 2, 23
    cfg.indexer_types = ["full", "shared"]
    cfg.n_routed_experts = cfg.num_local_experts = 2
    cfg.num_experts_per_tok, cfg.moe_intermediate_size = 1, 8
    params = dict(ps._build_skeleton(cfg).named_parameters())
    dfly_names = {name for name in expected_tensor_names(cfg) if classify(name)[0] == GROUP_DFLY}
    assert len(RELEASE_SHAPES) == 82
    assert dfly_names == RELEASE_SHAPES.keys()
    main = {}
    for name in expected_tensor_names(cfg):
        group, _ = classify(name)
        if group == GROUP_DFLY:
            continue
        fp32 = (group == GROUP_IHC or name.endswith(".learnable_sink_param")
                or name.endswith(".mlp.gate.e_score_correction_bias"))
        main[name] = (tuple(params[_target_name(name)].shape), "F32" if fp32 else "BF16")
    draft = {name: (shape, sink_dtype if name.endswith(".learnable_sink_param") else dtype)
             for name, shape in RELEASE_SHAPES.items()}
    index = dict.fromkeys(main, "target.safetensors") | dict.fromkeys(draft, DFLY_SHARD)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    _sparse_safetensors(tmp_path / "target.safetensors", main)
    _sparse_safetensors(tmp_path / DFLY_SHARD, draft)
    manifest = build_publication_manifest(tmp_path, cfg, load_dfly=True)
    vision = {name: record for shard in manifest.shards for name, record in shard.records.items()
              if name.startswith("vit.")}
    assert len(vision) == 649
    assert vision.keys() == {name for name in params if name.startswith("vit.")}
    for name, record in vision.items():
        assert classify(name) == (GROUP_VIT, False)
        assert record.module_key is None
        assert record.tensor.dtype == "bfloat16"
        assert record.tensor.shape == tuple(params[name].shape)
    records = {name: record for shard in manifest.shards for name, record in shard.records.items()
               if name in RELEASE_SHAPES}
    assert records.keys() == RELEASE_SHAPES.keys()
    for name, record in records.items():
        assert record.tensor.shape == tuple(RELEASE_SHAPES[name])
        assert record.tensor.dtype == {"BF16": "bfloat16", "F32": "float32"}[draft[name][1]]
        assert record.module_key is None  # Replicated resident bundle, never TP-sharded.

    # Exercise the real shard/index reader and parameter-server validation,
    # replacing only payload reads to avoid allocating the released matrices.
    real_open = ps.safe_open

    class MetaReader:
        def __init__(self, *args, **kwargs):
            self.reader = real_open(*args, **kwargs)

        def __enter__(self):
            self.reader.__enter__()
            return self

        def __exit__(self, *args):
            return self.reader.__exit__(*args)

        def keys(self):
            return self.reader.keys()

        def get_tensor(self, name):
            header = self.reader.get_slice(name)
            return torch.empty(header.get_shape(), device="meta",
                               dtype={"BF16": torch.bfloat16, "F32": torch.float32}[header.get_dtype()])

    with monkeypatch.context() as patch:
        patch.setattr(ps, "safe_open", MetaReader)
        server = ps.HyV4ParameterServer(tmp_path, cfg, load_dfly=True)
    assert server.load_summary["loaded"][GROUP_VIT] == 649
    assert vision.keys() <= server.skeleton_state_dict.keys()
    assert server.dfly_state_dict.keys() == RELEASE_SHAPES.keys()
    for name, tensor in server.get_weights("dfly").items():
        assert tuple(tensor.shape) == tuple(RELEASE_SHAPES[name])
        assert str(tensor.dtype).removeprefix("torch.") == records[name].tensor.dtype
    server.skeleton.bind_dfly_state_dict(server.dfly_state_dict)
    assert server.skeleton.get_spec_target_interface()["dfly_state_dict"].keys() == RELEASE_SHAPES.keys()

    converted = tmp_path / "converted"
    converted.mkdir()
    for shard in manifest.shards:
        (converted / shard.json_name).write_text(json.dumps(shard.metadata()))
        with (converted / shard.bin_name).open("wb") as stream:
            stream.truncate(shard.byte_size)
        shard.source_path.unlink()
    restored = build_publication_manifest(tmp_path, cfg, True, converted)
    assert restored == manifest
    assert restored.name_map == manifest.name_map
