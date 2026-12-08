"""Eight CPU participants exercise the live count/EP retirement contract."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Barrier
from types import SimpleNamespace as NS

import pytest
import torch

from tests.models.test_gpt_oss_graph_verify_contract import moe, cpu_backend, no_host_reads
from batchgen.models.openai.gpt_oss_120b.Parallel_Strategy_Manager import GptOssParallelStrategyManager
from batchgen.models.openai.gpt_oss_120b.cuda_graph_segments import GroupedBF16MoESegment, SharedMoEBufferPool
from batchgen.worker.decode_engine import resolve_decode_step_rank_batch_size
from batchgen.worker.rank_sync_engine import RankSyncEngine


class CollectiveGroup:
    def __init__(self):
        self.barrier = Barrier(8, timeout=20)
        self.gather_inputs, self.reduce_inputs = {}, {}
        self.calls = [[] for _ in range(8)]

    def participant(self, rank):
        group = self
        class Participant:
            def change_state(self, **kwargs):
                return nullcontext()

            def all_gather(self, output, inputs, *, stream):
                group.calls[rank].append(('gather', inputs.shape, stream))
                group.gather_inputs[rank] = inputs.clone()
                group.barrier.wait()
                output.copy_(torch.cat([group.gather_inputs[r] for r in range(8)]))
                group.barrier.wait()

            def all_reduce(self, inputs, *, op, stream):
                group.calls[rank].append(('reduce', inputs.shape, stream))
                group.reduce_inputs[rank] = inputs.clone()
                group.barrier.wait()
                inputs.copy_(torch.stack([group.reduce_inputs[r] for r in range(8)]).sum(0))
                group.barrier.wait()
        return Participant()


@pytest.mark.parametrize('depth,mode', [(0, 'eager'), (3, 'eager'), (9, 'eager'), (0, 'whole'), (0, 'layer')])
def test_eight_ranks_retire_asymmetrically_without_collective_divergence(monkeypatch, cpu_backend, depth, mode):
    import torch.distributed as dist
    torch.manual_seed(23)
    group = CollectiveGroup()
    layers = [moe(rank=rank) for rank in range(8)]
    managers, segments = [], []
    width = depth + 1
    for rank, layer in enumerate(layers):
        layer.expert_start = rank
        layer.persistent_expert_indices = [rank]
        layer.num_local_experts = 1
        layer.router.load_state_dict(layers[0].router.state_dict())
        for name in ('gate', 'up', 'down'):
            setattr(layer, '_bf16_' + name + '_w_t', getattr(layer, '_bf16_' + name + '_w_t')[:1])
            setattr(layer, '_bf16_' + name + '_b', getattr(layer, '_bf16_' + name + '_b')[:1])
        layer.comm = group.participant(rank)
        layer.init_num_tokens(4 * width)
        manager = object.__new__(GptOssParallelStrategyManager)
        manager.model_config = NS(num_hidden_layers=1)
        manager.model = NS(model=NS(layers=[NS(mlp=layer)]))
        managers.append(manager)
        pool = SharedMoEBufferPool(8, 8, 8, 2, 1, 16, torch.device('cpu'), use_wgmma=False)
        pool.setup([3 * width, 4 * width])
        segments.append(GroupedBF16MoESegment(layer, pool, layer.comm, 8, rank, 'cpu', compute_only=mode == 'layer'))
    pointers = [(m._all_tokens_storage.data_ptr(), m._global_results_storage.data_ptr()) for m in layers]
    previous = [None] * 8
    engine = RankSyncEngine()
    # The count collective occurs only at the coordinated membership boundary.
    for counts in ((4,) * 8, (3,) + (4,) * 7, (0,) + (4,) * 7, (0,) + (3,) * 7):
        boundary_counts = torch.tensor(counts)
        monkeypatch.setattr(dist, 'all_gather_into_tensor', lambda out, local: out.copy_(boundary_counts))
        outcomes = []
        for rank, manager in enumerate(managers):
            old = previous[rank]
            outcome = engine._sync_decode_moe_rank_counts(
                NS(facts=NS(rank=rank, world_size=8, device='cpu'), parallel_manager=manager),
                list(range(counts[rank])), reason='page_boundary',
                decode_local_count_tensor=None if old is None else old.local_count_tensor,
                decode_all_rank_counts=None if old is None else old.all_rank_counts,
                previous_max=0 if old is None else old.max_batch_size,
            )
            # Verify uses the same agreed rows with a flattened query width.
            manager.set_num_tokens_per_rank(outcome.max_batch_size * width)
            outcomes.append(outcome)
        previous = outcomes
        inputs = [torch.randn(n * width, 8).bfloat16() for n in counts]
        padded_rows = max(counts) * width
        padded = [torch.nn.functional.pad(x, (0, 0, 0, padded_rows - x.shape[0])) for x in inputs]
        global_inputs = torch.cat(padded)
        indices, weights = layers[0].route_tokens(global_inputs)
        expected = torch.stack([layer._grouped_forward_bf16(global_inputs, indices, weights, rank, 1)
                                for rank, layer in enumerate(layers)]).sum(0)

        def forward(rank):
            layer, outcome = layers[rank], outcomes[rank]
            maximum, device_counts, refreshed = resolve_decode_step_rank_batch_size(
                batch=list(range(counts[rank])), whole_model_graph=mode != 'eager',
                whole_model_graph_requested=mode != 'eager',
                current_decode_rank_token_counts=outcome.rank_token_counts,
                current_decode_local_batch_size=counts[rank],
                current_decode_max_rank_batch_size=outcome.max_batch_size, max_step_tokens=width,
            )
            assert maximum == padded_rows and not refreshed
            if width == 1:
                assert device_counts is outcome.rank_token_counts
            if mode == 'eager':
                return layer(inputs[rank])
            segment = segments[rank]
            if mode == 'whole':
                output = segment.forward(padded[rank])['moe_output']
            else:
                output = segment.forward(padded=padded[rank])['moe_output']
                layer.comm.all_reduce(output, op=dist.ReduceOp.SUM, stream='compute')
                output = output[rank * padded_rows:(rank + 1) * padded_rows]
            return output[:inputs[rank].shape[0]]

        with ThreadPoolExecutor(max_workers=8) as executor, no_host_reads(monkeypatch):
            actual = list(executor.map(forward, range(8)))
        for rank, output in enumerate(actual):
            torch.testing.assert_close(output, expected[rank * padded_rows:rank * padded_rows + counts[rank] * width])
        assert all(calls == group.calls[0] for calls in group.calls)
        assert pointers == [(m._all_tokens_storage.data_ptr(), m._global_results_storage.data_ptr()) for m in layers]


@pytest.mark.parametrize('graph', [False, True])
def test_uncoordinated_local_retirement_fails_without_a_collective(graph):
    with pytest.raises(RuntimeError, match='coordinated rank-count agreement'):
        resolve_decode_step_rank_batch_size(
            batch=[0, 1, 2], whole_model_graph=graph, whole_model_graph_requested=graph,
            current_decode_rank_token_counts=torch.tensor([4] * 8),
            current_decode_local_batch_size=4, current_decode_max_rank_batch_size=4,
        )
