"""Server and cohort group widths must agree across the launch boundary."""

from types import SimpleNamespace

import pytest

from batchgen.contracts.parallel_declaration import (
    UnsupportedLayoutError,
    plan_island_layout,
)
from batchgen.worker.server_config import ServerConfig, island_layout_log_line


def args(**kwargs):
    return SimpleNamespace(**dict({"world_size": 8, "decode_moe_ep": 4}, **kwargs))


def test_resident_island_layout_and_report():
    layout = plan_island_layout(args(prefill_moe_mode="resident_ep", prefill_moe_ep=4))
    assert (layout.num_islands, layout.island_size) == (2, 4)
    assert layout.prefill.dp_worker_size == layout.decode.dp_worker_size == 4
    assert layout.decode.moe_groups == ((0, 1, 2, 3), (4, 5, 6, 7))
    assert layout.cohort_layout.decode.moe_groups == ((0, 1, 2, 3),)
    assert island_layout_log_line(layout, 32) == (
        "[SERVER_CONFIG] world_size=8 num_islands=2 island_size=4 "
        "prefill_attn=dp:resident prefill_moe=ep4:resident "
        "decode_attn=dp:resident decode_moe=ep4:resident "
        "total_host_kv_gib=32.000 per_island_host_kv_gib=16.000"
    )
    snapshot = ServerConfig(
        "dp:resident", "ep4:resident", "dp:resident", "ep4:resident",
        False, None, 16, 128, 8, 64, 0.9, 24, 8, 8,
    )
    assert "node=0 island_id=1 " in snapshot.log_line(2, 0, island_id=1)
    assert "island_id" not in snapshot.log_line(2, 0)


@pytest.mark.parametrize("tp", (1, 2, 4))
def test_streamed_prefill_accepts_tp_groups(tp):
    layout = plan_island_layout(args(prefill_moe_ep=1, prefill_attention_tp=tp))
    assert layout.prefill.dp_worker_size == tp
    assert layout.decode.attention.group_size == layout.island_size == 4
    assert layout.cohort_layout.prefill.moe.render() == "dp:streamed"


@pytest.mark.parametrize(("options", "name"), [
    (dict(prefill_moe_mode="resident_ep", prefill_moe_ep=4, decode_moe_ep=8), "prefill_moe_ep=4"),
    (dict(prefill_moe_mode="resident_ep", prefill_moe_ep=8), "decode_moe_ep=4"),
    (dict(nnodes=2), "nnodes=2"),
    (dict(distributed_weight_config={}), "distributed_weight_config"),
    (dict(prefill_attention_tp=8), "prefill_attention_tp=8"),
    (dict(decode_moe_ep=3), "decode_moe_ep=3"),
    (dict(prefill_moe_ep=4), "prefill_moe_ep=1"),
])
def test_layout_refuses_before_spawn(options, name):
    with pytest.raises(UnsupportedLayoutError, match=name):
        plan_island_layout(args(**options))


@pytest.mark.parametrize("mode", ["resident_ep", "streamed"])
def test_cohort_plan_matches_model_and_global_request_stays_invalid(mode):
    from batchgen.models.hy.hy_v4_flash.hy_v4_flash_initializer import (
        plan_layout,
    )

    launch = args(prefill_moe_mode=mode, prefill_attention_tp=2, gpu_arch="sm120")
    layout = plan_island_layout(launch)
    with pytest.raises(UnsupportedLayoutError, match="decode_moe_ep"):
        plan_layout(launch)
    launch.world_size = layout.island_size
    assert plan_layout(launch) == layout.cohort_layout
