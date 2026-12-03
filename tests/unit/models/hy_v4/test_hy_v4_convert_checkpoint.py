"""The HY4 conversion driver reproduces the manifest byte-for-byte.

Skipped when the core converter does not yet carry logical-record support
(the model branch lands first; the core change ships separately).
"""

import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file  # noqa: E402

convert_module = pytest.importorskip(
    "batchgen.models.hy.hy_v4.convert_checkpoint",
    reason="core ckpt_converter lacks LogicalRecord support on this checkout",
    exc_type=ImportError,
)

from batchgen.models.hy.hy_v4.hy_v4_publication import build_publication_manifest  # noqa: E402

from .test_hy_v4_native_publication import (  # noqa: E402
    _emit_fixture,
    checkpoint,
    tiny_publication,
)


def test_convert_checkpoint_driver_matches_manifest(tiny_publication, tmp_path):
    directory, config, _ = tiny_publication
    out = tmp_path / "driver_converted"
    manifest = convert_module.convert_checkpoint(directory, out, workers=2)

    # validate_converted() already ran inside the driver; additionally require
    # byte equality with the reference emitter the publication tests use.
    reference = tmp_path / "reference"
    _emit_fixture(reference, build_publication_manifest(directory, config))
    for shard in manifest.shards:
        assert (out / shard.bin_name).read_bytes() == (reference / shard.bin_name).read_bytes()
        produced = json.loads((out / shard.json_name).read_text())
        assert produced["total_byte_size"] == shard.byte_size
        assert set(produced["state_dict"]) == set(shard.records)
