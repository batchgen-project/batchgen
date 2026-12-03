"""Check serving MoE against the full-expert eager reference."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch

from batchgen.models.hy.hy_v4 import Parallel_Strategy_Manager as strategy
from batchgen.models.hy.hy_v4.model import HyV4MoE
from batchgen.models.hy.hy_v4.wrappers import HyV4ExpertWrapper

from .test_hy_v4_config import _tiny_cfg


@pytest.fixture
def tiny_moe():
    cfg = _tiny_cfg()
    cfg.n_routed_experts = cfg.num_local_experts = 8
    cfg.num_experts_per_tok = 3
    cfg.moe_intermediate_size = 8
    generator = torch.Generator().manual_seed(4)
    model = HyV4MoE(cfg).to(torch.bfloat16).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randint(-4, 5, param.shape, generator=generator) / 8)
        model.gate.weight.zero_()
        model.gate.e_score_correction_bias.data = torch.arange(cfg.n_routed_experts) / 64
        for column, experts in enumerate(((0, 4, 5), (4, 5, 6), (0, 1, 4), (4, 5, 6), (0, 4, 6))):
            model.gate.weight[:, column] = -1
            model.gate.weight[list(experts), column] = model.gate.weight.new_tensor([1, 2, 3])
    inputs = torch.eye(cfg.hidden_size, dtype=torch.bfloat16)[:5]
    return model, inputs


def _phase_moe(model, phase, expert_range, comm=None, leases=None):
    def wrapper(expert_id):
        return HyV4ExpertWrapper(
            model, model.config.first_k_dense_replace, expert_id, leases, None, model.config,
            persistent=leases is None,
        )

    return strategy._PhaseMoE(
        model.gate, wrapper(-1), {str(i): wrapper(i) for i in expert_range},
        phase=phase, expert_range=expert_range, comm=comm,
    )


class _LoopbackGroup:
    def __init__(self, rank):
        self._rank = rank

    def rank(self):
        return self._rank

    def size(self):
        return 2


class _LoopbackAllToAll:
    def __init__(self):
        self.barrier = Barrier(2, timeout=10)
        self.sends = [None, None]

    def __call__(self, output, input, output_split_sizes=None, input_split_sizes=None, *, group):
        rank, size = group.rank(), group.size()
        input_sizes = input_split_sizes or [input.size(0) // size] * size
        output_sizes = output_split_sizes or [output.size(0) // size] * size
        self.sends[rank] = input.split(input_sizes)
        self.barrier.wait()
        chunks = [by_destination[rank] for by_destination in self.sends]
        assert [len(chunk) for chunk in chunks] == output_sizes
        output.copy_(torch.cat(chunks))
        self.barrier.wait()


@pytest.mark.parametrize("rank_one_start", [3, 5])
@torch.no_grad()
def test_two_rank_decode_loopback_matches_cpu_reference(tiny_moe, monkeypatch, rank_one_start):
    model, inputs = tiny_moe
    shards = (range(4), range(4, 8))
    batches = (inputs[:3], inputs[rank_one_start:])
    monkeypatch.setattr(strategy, "ProcessGroup", _LoopbackGroup)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", _LoopbackAllToAll())
    reference = _phase_moe(model, "prefill", range(model.config.n_routed_experts))
    expected = [reference(batch) for batch in batches]
    gate_indices = [model.gate(batch)[1] for batch in batches]
    seen = [[], []]
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = []
        for rank, (shard, batch) in enumerate(zip(shards, batches, strict=True)):
            moe = _phase_moe(model, "decode", shard, SimpleNamespace(group=_LoopbackGroup(rank)))
            for expert in moe.experts.values():
                expert.register_forward_pre_hook(
                    lambda module, args, rank=rank: seen[rank].append((module.expert_idx, args[0]))
                )
            futures.append(executor.submit(torch.no_grad()(moe._forward_serving), batch))
        actual = [future.result(timeout=20) for future in futures]

    for rank, shard in enumerate(shards):
        torch.testing.assert_close(actual[rank], expected[rank], rtol=0, atol=0)
        assert [expert_id for expert_id, _ in seen[rank]] == list(shard)
        for expert_id, rows in seen[rank]:
            expected_rows = torch.cat([
                batch[(indices == expert_id).any(dim=1)]
                for batch, indices in zip(batches, gate_indices, strict=True)
            ])
            torch.testing.assert_close(rows, expected_rows, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.no_grad()
def test_serving_prefill_matches_cpu_reference_and_walks_streamed_weights(tiny_moe, monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("HY4 serving CUDA forward requires a local CUDA device")
    if device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("HY4 serving CUDA forward requires native BF16 support")

    def unexpected_collective(*args, **kwargs):
        pytest.fail("replicated prefill must not call all_to_all_single")

    monkeypatch.setattr(torch.distributed, "all_to_all_single", unexpected_collective)
    model, inputs = tiny_moe
    expert_range = range(model.config.n_routed_experts)
    reference = _phase_moe(model, "prefill", expert_range)
    expected = reference(inputs)
    model.to(device)
    weights = {
        expert.module_key: expert._resident_weights()
        for expert in (*reference.experts.values(), reference.shared_expert)
    }
    weight_names = ("gate_proj.weight", "up_proj.weight", "down_proj.weight")
    outstanding = []
    loaded = []

    def load(key):
        assert not outstanding
        loaded.append(key)
        outstanding.append(key)
        return dict(zip(weight_names, weights[key], strict=True))

    def release(key):
        assert outstanding == [key]
        outstanding.pop()

    leases = SimpleNamespace(get_weights=load, free_weights_buffer_async=release)
    moe = _phase_moe(model, "prefill", expert_range, leases=leases)
    # Exercise the serving implementation explicitly while CPU forward remains the reference.
    actual = moe._forward_serving(inputs) if device == "cpu" else moe(inputs.to(device))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    assert loaded == list(weights) and not outstanding


def test_serving_moe_refuses_unsupported_inputs(tiny_moe):
    model, inputs = tiny_moe
    moe = _phase_moe(model, "prefill", range(model.config.n_routed_experts))
    with pytest.raises(AssertionError, match="hidden_states must be shaped"):
        moe(inputs.unsqueeze(0))
    with pytest.raises(ValueError, match="hidden_states must have hidden size"):
        moe._forward_serving(inputs[:, :-1])
    with pytest.raises(TypeError, match=r"hidden_states.dtype=torch.float32"):
        moe._forward_serving(inputs.float())


def test_decode_stateless_comm_uses_matching_nccl_world_group(tiny_moe, monkeypatch):
    model, _ = tiny_moe
    world = _LoopbackGroup(1)
    monkeypatch.setattr(strategy, "ProcessGroup", _LoopbackGroup)
    monkeypatch.setattr(torch.distributed, "group", SimpleNamespace(WORLD=world))
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: "nccl")
    group = strategy.StatelessProcessGroup(rank=1, world_size=2, store=None)
    moe = _phase_moe(model, "decode", range(4, 8), SimpleNamespace(group=group))
    assert moe._decode_group(2) is world
    group.rank = 0
    with pytest.raises(ValueError, match="comm.group differs from the planned expert shard"):
        moe._decode_group(2)
