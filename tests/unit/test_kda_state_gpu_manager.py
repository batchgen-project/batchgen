# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0
"""Arena remaps must preserve views and clear the two null rows."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("layout", ["kv", "vk"])
def test_scratch_reset(layout):
    from tests.triton_cpu_stub import install_triton_cpu_stub
    install_triton_cpu_stub()
    from batchgen.kv_cache.kda_state_gpu_manager import KDAStateGPUConfig, KDAStateGPUManager

    cfg = KDAStateGPUConfig(2, 3, 4, head_dim=8, recurrent_layout=layout)
    manager = KDAStateGPUManager(config=cfg, device="cpu")
    arena = SimpleNamespace(carve=lambda shape, dtype: torch.ones(shape, dtype=dtype))
    manager.initialize(arena=arena)
    pools = manager._recurrent_state_backing, manager._conv_qkv_backing
    for pool in pools:
        assert not pool[:, 0].count_nonzero()
        pool.fill_(17)
    manager.reset_after_remap()
    assert manager.get_stats().num_free_state_items == 3
    slot = manager.allocate_state_item(42)
    for pool in pools:
        assert not pool[:, 0].count_nonzero()
        assert not pool[:, slot + 1].count_nonzero()
    with pytest.raises(RuntimeError, match="live"):
        manager.reset_after_remap()
    manager.prepare_decode_step([42])
    manager.release_sequence_states([42])
    manager.reset_after_remap()
    assert manager.get_prepared_state_slots().numel() == 0
    assert manager._prepared_state_slots_last is None
    assert not manager._prepared_state_slots_plus1.count_nonzero()
