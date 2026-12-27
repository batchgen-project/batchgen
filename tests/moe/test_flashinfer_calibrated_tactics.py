"""Exercise exact and bucketed tactic selection with CPU tensors and mock runners."""

import logging
import sys
from collections import OrderedDict
from collections.abc import Sequence
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.ops.moe import fused_moe_mxfp4_flashinfer as flash


def map_to_hybrid_bucket(tokens, ceiling):
    return 32  # Deliberately collide every token count in FlashInfer's cache.


class _Layer:
    def __init__(self, runners):
        self.config = SimpleNamespace(
            routing=SimpleNamespace(num_experts=896),
            experts=SimpleNamespace(local_num_experts=896, intermediate_size=384),
            execution=SimpleNamespace(tune_max_num_tokens=360),
            finalize=SimpleNamespace(do_finalize=True),
        )
        self.runners = runners
        self._winners = OrderedDict()
        self.normal = Mock(side_effect=lambda pack, weights: torch.full((pack.num_tokens, 2), -1.0))

    def __call__(self, pack, weights):
        return self.normal(pack, weights)


def _runner():
    runner = Mock()
    runner.supported_routing_modes = ("unpacked",)
    runner.accepts.return_value = True
    runner.backend_key = "trtllm_fp4"
    runner.pack_inputs.side_effect = lambda pack, weights: [torch.empty(pack.num_tokens, 2)]
    runner.get_valid_tactics.return_value = [(8, 887)]
    runner.launch_kwargs_for.return_value = {"launch_pdl": True}
    runner.forward.side_effect = lambda inputs, tactic, launch_pdl: inputs[0].fill_(tactic[1])
    return runner


@pytest.fixture
def shard(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    return flash.FlashinferTrtllmLayerShard(896, 384, 3584, _Layer([_runner()]),
                                           None, object(), {})


@pytest.fixture
def prefill_shard(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    layer = _Layer([_runner()])
    layer.config.experts = SimpleNamespace(local_num_experts=112, intermediate_size=3072)
    layer.config.execution.tune_max_num_tokens = 65_536
    return flash.FlashinferTrtllmLayerShard(112, 3072, 3584, layer, None, object(), {})


def _pack(tokens):
    return SimpleNamespace(num_tokens=tokens, routing_input_mode="unpacked",
                           hidden_states_q=SimpleNamespace(is_cuda=True, device="cuda:0"))


def test_table_matches_sweep():
    assert flash._CALIBRATED_TRTLLM_FP4_TACTICS == {
        (10, 896, 896, 384, 3584, 1): (8, 1069),
        (10, 896, 896, 384, 3584, 2): (8, 330),
        (10, 896, 896, 384, 3584, 4): (8, 411),
        (10, 896, 896, 384, 3584, 8): (8, 887),
        (10, 896, 896, 384, 3584, 16): (8, 887),
        (10, 896, 896, 384, 3584, 32): (8, 462),
        (10, 896, 896, 384, 3584, 64): (16, 768),
        (10, 896, 896, 384, 3584, 96): (16, 768),
        (10, 896, 896, 384, 3584, 128): (16, 376),
        (10, 896, 896, 384, 3584, 160): (16, 376),
        (10, 896, 896, 384, 3584, 192): (16, 369),
        (10, 896, 896, 384, 3584, 256): (16, 369),
        (10, 896, 896, 384, 3584, 320): (16, 180),
        (10, 896, 896, 384, 3584, 360): (16, 180),
        (10, 896, 896, 384, 3584, 512): (16, 180),
        (10, 896, 112, 3072, 3584, 128): (8, 883),
        (10, 896, 112, 3072, 3584, 256): (16, 761),
        (10, 896, 112, 3072, 3584, 360): (16, 369),
        (10, 896, 112, 3072, 3584, 16384): (128, 20),
        (10, 896, 112, 3072, 3584, 32768): (128, 12),
        (10, 896, 112, 3072, 3584, 54272): (256, 1),
        (10, 896, 112, 3072, 3584, 64128): (128, 0),
        (10, 896, 112, 3072, 3584, 65536): (256, 1),
        (10, 896, 112, 3072, 3584, 119808): (256, 1),
        (10, 896, 112, 3072, 3584, 128256): (128, 0),
        (10, 896, 112, 3072, 3584, 131072): (256, 1),
    }


@pytest.mark.parametrize("tokens,tactic", [
    (16_384, (128, 20)), (16_392, (128, 12)), (32_768, (128, 12)),
    (32_776, (256, 1)), (54_424, (256, 1)), (65_536, (256, 1)),
])
def test_prefill_bucket_validates_and_launches_actual_rows(
    prefill_shard, tokens, tactic, monkeypatch,
):
    layer = prefill_shard._moe_layer
    runner, = layer.runners
    # TRT-LLM returns pairs from its raw config query, not always Python tuples.
    runner.get_valid_tactics.return_value = [[128, 20], [128, 12], [256, 1]]
    # Streamed EP supplies already quantized activations and no output buffer.
    api = SimpleNamespace(MoEActivationPack=lambda **kw: SimpleNamespace(
        num_tokens=kw["hidden_states_q"].shape[0], **kw))
    core = SimpleNamespace(RoutingInputMode=SimpleNamespace(UnpackedPrecomputed="unpacked"))
    fused_moe = SimpleNamespace(api=api, core=core)
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(fused_moe=fused_moe))
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe", fused_moe)
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe.core", core)
    q = SimpleNamespace(
        is_cuda=True, device="cuda:0", shape=(tokens, 3584), dtype=torch.float8_e4m3fn,
    )
    sf = torch.empty((tokens, 112), dtype=torch.uint8, device="meta")
    ids = torch.empty((tokens, 16), dtype=torch.int32, device="meta")
    weights = torch.empty((tokens, 16), dtype=torch.float32, device="meta")
    result = prefill_shard.run_fused_prequantized(q, sf, ids, weights)
    assert result.shape == (tokens, 2)
    runner.get_valid_tactics.assert_called_once()
    runner.forward.assert_called_once()
    pack, _ = runner.pack_inputs.call_args.args
    assert pack.hidden_states_q is q and pack.hidden_states_scale.dtype == torch.float8_e4m3fn
    assert pack.topk_ids is ids and pack.topk_weights is weights
    inputs, profile = runner.get_valid_tactics.call_args.args
    assert len(inputs[0]) == tokens and profile is None
    assert runner.forward.call_args.kwargs["tactic"] == tactic
    assert len(runner.forward.call_args.args[0][0]) == tokens
    layer.normal.assert_not_called()
    assert not layer._winners


def test_prefill_bucket_caches_legality_per_actual_shape(prefill_shard, caplog):
    layer = prefill_shard._moe_layer
    runner, = layer.runners
    runner.get_valid_tactics.side_effect = (
        lambda inputs, profile: [(256, 1)] if len(inputs[0]) == 65_536 else [(128, 12)]
    )
    for tokens in (65_536, 54_424, 54_424, 65_536):
        prefill_shard._run_pack(_pack(tokens))
    assert [len(c.args[0][0]) for c in runner.get_valid_tactics.call_args_list] == [65_536, 54_424]
    assert [len(c.args[0][0]) for c in runner.forward.call_args_list] == [
        65_536, 54_424, 54_424, 65_536]
    # The rounded-up bucket's tactic is invalid for 54,424 rows; the next
    # lower measured bucket's tactic is the calibrated fallback.
    assert [c.kwargs["tactic"] for c in runner.forward.call_args_list] == [
        (256, 1), (128, 12), (128, 12), (256, 1)]
    layer.normal.assert_not_called()
    assert not any("unavailable" in msg for msg in caplog.messages)


@pytest.mark.parametrize("tokens", [34_240, 51_160])
def test_ragged_prefill_falls_back_to_lower_measured_bucket(prefill_shard, caplog, tokens):
    layer = prefill_shard._moe_layer
    runner, = layer.runners
    # TRT-LLM rejects (256, 1) in this ragged range.
    runner.get_valid_tactics.return_value = [[128, 20], [128, 12]]
    caplog.set_level(logging.INFO, logger=flash.__name__)
    prefill_shard._run_pack(_pack(tokens))
    prefill_shard._run_pack(_pack(tokens))
    assert [c.kwargs["tactic"] for c in runner.forward.call_args_list] == [(128, 12)] * 2
    runner.get_valid_tactics.assert_called_once()
    layer.normal.assert_not_called()
    assert sum("calibrated tactic (128, 12) selected" in msg for msg in caplog.messages) == 1
    assert not any(r.levelno == logging.WARNING for r in caplog.records)


def test_ragged_prefill_warns_once_when_every_candidate_is_rejected(prefill_shard, caplog):
    layer = prefill_shard._moe_layer
    runner, = layer.runners
    runner.get_valid_tactics.return_value = [(128, 20)]
    for _ in range(2):
        prefill_shard._run_pack(_pack(40_000))
    assert layer.normal.call_count == 2
    runner.forward.assert_not_called()
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "(256, 1), (128, 12) unavailable" in warnings[0]


@pytest.mark.parametrize("capability,tokens,ceiling,expected", [
    ((10, 3), 65_536, 65_536, ((256, 1),)),           # exact entry only
    ((10, 3), 16_384, 65_536, ((128, 20),)),
    ((10, 3), 54_272, 131_072, ((256, 1),)),
    ((10, 3), 64_128, 131_072, ((128, 0), (256, 1))),
    ((10, 3), 119_808, 131_072, ((256, 1),)),
    ((10, 3), 128_256, 131_072, ((128, 0), (256, 1))),
    ((10, 3), 131_072, 131_072, ((256, 1),)),
    ((10, 3), 40_000, 65_536, ((256, 1), (128, 12))),
    ((10, 3), 40_000, 40_000, ((128, 12),)),          # bucket over the ceiling
    ((10, 3), 60_000, 131_072, ((256, 1), (128, 12))),
    ((10, 3), 70_000, 131_072, ((256, 1), (128, 0))),
    ((10, 3), 120_000, 131_072, ((256, 1), (128, 0))),
    ((10, 3), 20_000, 65_536, ((128, 12), (128, 20))),
    ((10, 3), 16_376, 65_536, ()),                    # below the prefill range
    ((10, 0), 40_000, 65_536, ()),                    # other SM10x part
])
def test_calibrated_tactic_candidates(capability, tokens, ceiling, expected):
    shape = (10, 896, 112, 3072, 3584, tokens)
    assert flash._calibrated_tactic_candidates(shape, capability, ceiling) == expected


class _FakeTvmFfiArray(Sequence):
    """Custom Sequence mimicking FlashInfer 0.7.3 tvm_ffi.Array (not tuple/list)."""

    def __init__(self, items):
        self._items = tuple(items)

    def __getitem__(self, index):
        return self._items[index]

    def __len__(self):
        return len(self._items)


@pytest.mark.parametrize("tokens,expected", [
    (54_272, (256, 1)),
    (64_128, (128, 0)),
    (65_536, (256, 1)),
    (119_808, (256, 1)),
    (128_256, (128, 0)),
    (131_072, (256, 1)),
])
def test_tvm_ffi_array_sequence_tactics_are_accepted(prefill_shard, tokens, expected):
    layer = prefill_shard._moe_layer
    layer.config.execution.tune_max_num_tokens = 131_072
    runner, = layer.runners
    runner.get_valid_tactics.return_value = [
        -1,
        "256,1",
        b"128",
        bytearray(b"12"),
        _FakeTvmFfiArray(["bad", 1]),
        _FakeTvmFfiArray([True, 0]),
        _FakeTvmFfiArray([128, 0]),
        _FakeTvmFfiArray([256, 1]),
    ]
    out = prefill_shard._run_pack(_pack(tokens))
    assert (out == expected[1]).all()
    assert runner.forward.call_args.kwargs["tactic"] == expected
    layer.normal.assert_not_called()


@pytest.mark.parametrize("tokens", [64_128, 128_256])
def test_exact_128_tile_prefill_falls_back_to_256_1_when_rejected(prefill_shard, tokens):
    layer = prefill_shard._moe_layer
    layer.config.execution.tune_max_num_tokens = 131_072
    runner, = layer.runners
    # Reject (128, 0); accept (256, 1) via tvm_ffi.Array-like Sequence.
    runner.get_valid_tactics.return_value = [_FakeTvmFfiArray([256, 1])]
    out = prefill_shard._run_pack(_pack(tokens))
    assert (out == 1).all()
    assert runner.forward.call_args.kwargs["tactic"] == (256, 1)
    layer.normal.assert_not_called()


@pytest.mark.parametrize("condition", [
    "missing_validator", "scalar_tactics", "other_sm", "other_layout",
    "over_ceiling", "below_range",
])
def test_unvalidated_prefill_bucket_never_overrides(prefill_shard, monkeypatch, caplog, condition):
    layer = prefill_shard._moe_layer
    runner, = layer.runners
    runner.get_valid_tactics.return_value = [(256, 1), (128, 20)]
    tokens = 54_424
    if condition == "missing_validator":
        del runner.get_valid_tactics
    elif condition == "scalar_tactics":
        runner.get_valid_tactics.return_value = [-1, 1, 256]
    elif condition == "other_sm":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    elif condition == "other_layout":
        layer.config.experts = SimpleNamespace(local_num_experts=896, intermediate_size=384)
    elif condition == "over_ceiling":
        layer.config.execution.tune_max_num_tokens = 32_768
    else:
        tokens = 16_376
    prefill_shard._run_pack(_pack(tokens))
    layer.normal.assert_called_once()
    runner.forward.assert_not_called()
    if condition in ("missing_validator", "scalar_tactics"):
        assert "(256, 1), (128, 12) unavailable" in caplog.text
    else:
        runner.get_valid_tactics.assert_not_called()


def test_calibration_precedes_and_preserves_hybrid_winner(shard, caplog):
    layer = shard._moe_layer
    runner, = layer.runners
    hybrid = (32, "unpacked", (0,))
    layer._winners[hybrid] = (runner, (4, 123))
    caplog.set_level(logging.INFO, logger=flash.__name__)
    for tokens, expected in [(16, (8, 887)), (24, (4, 123)), (80, (4, 123)), (16, (8, 887))]:
        out = torch.empty(tokens, 2)
        assert shard._run_pack(_pack(tokens), out=out) is out
        inputs, = runner.forward.call_args.args
        assert inputs[0] is out
        assert runner.forward.call_args.kwargs == {"tactic": expected, "launch_pdl": True}
        assert (out == expected[1]).all()
    assert list(layer._winners.items()) == [(hybrid, (runner, (4, 123)))]
    assert layer._last_winner_backend == runner.backend_key
    runner.get_valid_tactics.assert_called_once()
    assert sum("calibrated tactic (8, 887) selected" in msg for msg in caplog.messages) == 1
    layer.normal.assert_not_called()


def test_b512_uses_calibrated_tactic_and_b400_uses_hybrid(shard):
    layer = shard._moe_layer
    runner, = layer.runners
    runner.get_valid_tactics.return_value = [(8, 887), (16, 180)]
    layer.config.execution.tune_max_num_tokens = 512
    assert flash._CALIBRATED_TRTLLM_FP4_TACTICS[(10, 896, 896, 384, 3584, 512)] == (16, 180)
    out512 = torch.empty(512, 2)
    assert shard._run_pack(_pack(512), out=out512) is out512
    assert (out512 == 180).all()
    assert runner.forward.call_args.kwargs == {"tactic": (16, 180), "launch_pdl": True}
    # Uncalibrated 400 tokens resolve through the normal hybrid path.
    assert (10, 896, 896, 384, 3584, 400) not in flash._CALIBRATED_TRTLLM_FP4_TACTICS
    out400 = torch.empty(400, 2)
    assert shard._run_pack(_pack(400), out=out400) is out400
    assert (out400 == -1).all()
    layer.normal.assert_called_once()
    layer._winners[32, "unpacked", (0,)] = (runner, (16, 761))
    assert shard._run_pack(_pack(400), out=out400) is out400
    assert (out400 == 761).all()
    assert runner.forward.call_args.kwargs == {"tactic": (16, 761), "launch_pdl": True}
    layer.normal.assert_called_once()


def test_rejected_tactic_uses_normal_layer_once_per_call(shard, caplog):
    layer = shard._moe_layer
    runner, = layer.runners
    runner.get_valid_tactics.return_value = [(4, 123)]
    for _ in range(2):
        out = torch.empty(16, 2)
        assert shard._run_pack(_pack(16), out=out) is out
        assert (out == -1).all()
    assert layer.normal.call_count == 2
    assert not layer._winners
    runner.forward.assert_not_called()
    layer._winners[32, "unpacked", (0,)] = (runner, (4, 123))
    assert shard._run_pack(_pack(16), out=out) is out
    assert (out == 123).all()
    runner.get_valid_tactics.assert_called_once()
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "(8, 887) unavailable" in warnings[0].getMessage()


def test_later_eligible_runner_and_non_aliasable_out(shard):
    layer = shard._moe_layer
    first, = layer.runners
    first.get_valid_tactics.return_value = []
    second = _runner()
    layer.runners.append(second)
    assert (shard._run_pack(_pack(16)) == 887).all()
    out = torch.empty(2, 16).t()
    assert shard._run_pack(_pack(16), out=out) is out
    assert second.forward.call_args.args[0][0] is not out
    assert (out == 887).all()
    first.forward.assert_not_called()
    second.get_valid_tactics.assert_called_once()
    assert layer._last_winner_backend == second.backend_key


@pytest.mark.parametrize("condition", ["cpu", "other_sm", "over_ceiling", "no_finalize", "ineligible"])
def test_uncalibrated_paths_use_layer(shard, monkeypatch, condition):
    layer = shard._moe_layer
    runner, = layer.runners
    pack = _pack(16)
    if condition == "cpu":
        pack.hidden_states_q = torch.empty(16, 2)
    elif condition == "other_sm":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    elif condition == "over_ceiling":
        layer.config.execution.tune_max_num_tokens = 8
    elif condition == "no_finalize":
        layer.config.finalize.do_finalize = False
    else:
        runner.accepts.return_value = False
    assert (shard._run_pack(pack) == -1).all()
    layer.normal.assert_called_once()
    runner.get_valid_tactics.assert_not_called()
