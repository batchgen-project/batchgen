"""CLI-to-serving contracts for the released GPT-OSS draft geometries."""
from types import SimpleNamespace as NS

import pytest
import torch

from batchgen import composition_root
from batchgen.models.openai.gpt_oss_120b.Parallel_Strategy_Manager import GptOssParallelStrategyManager
from batchgen.models.openai.gpt_oss_120b.planner import gpt_oss_verify_token_capacity
from batchgen.models.spec_verify_contexts import bind_serving_spec_counts
from batchgen.speculative.serving import ServingSpecPolicy
from tests.server.test_speculative_cli import server_args_module, capture_worker_args
from tests.integration.test_live_serving_worker_spec_wiring import (
    checkpoint, startup, live_runtime, retire_step, config_for,
)
from tests.models.test_gpt_oss_graph_verify_contract import moe, no_host_reads
from tests.models.test_gpt_oss_graph_verify_contract import cpu_backend as cpu_backend


@pytest.mark.parametrize('name,depth', [('eagle3', 3), ('dflash', 9)])
@pytest.mark.parametrize('reserve', [0, 1])
@pytest.mark.parametrize('graph', [False, True])
def test_cli_worker_real_runtime_depth_capacity_and_retirement(tmp_path, monkeypatch, cpu_backend, name, depth, reserve, graph):
    monkeypatch.setattr(server_args_module, '_ensure_local_port_free', lambda *a: None)
    cfg = (config_for(name, max_draft_k=8) if name == 'eagle3' else
           config_for(name, block_size=10, hidden_state_layers=(1, 9, 17, 25, 33),
                      num_layers=8, fused_context=True, sample_from_anchor=False))
    path = checkpoint(tmp_path, name, cfg)
    args = ['--model', 'openai/gpt-oss-120b', '--host-kv-cache-size', '1',
            '--storage-path', str(tmp_path / 'storage'), '--world-size', '1',
            '--speculative-algorithm', name, '--speculative-draft-model', path,
            '--speculative-num-tokens', str(depth), '--decode-page-crossing-reserve', str(reserve)]
    if graph:
        args.append('--enable-cuda-graph')
    parsed = server_args_module.prepare_server_args(args)
    worker_args = capture_worker_args(parsed)
    worker_args.local_rank = worker_args.global_rank = worker_args.device = 0
    initialized = startup(monkeypatch, worker_args=worker_args)
    assert initialized.max_step_tokens == depth + 1
    assert initialized.crossing_reserve_pages == reserve
    settings = initialized._spec_settings
    assert settings.capture_layer_indices == cfg.hidden_state_layers
    options = composition_root.native_spec_manager_options(settings)
    manager = GptOssParallelStrategyManager(None, None, NS(num_hidden_layers=1), None, None, 0, 0, 8, **options)
    assert manager.max_draft_k == depth
    layer = moe()
    layer.init_num_tokens(gpt_oss_verify_token_capacity(2, manager.max_draft_k))
    manager.model = NS(model=NS(layers=[NS(mlp=layer)]))
    worker, scheduler, seqs, store, runtime, pool, host, dma = live_runtime(
        tmp_path, monkeypatch, name, settings=settings, reserve=reserve,
    )
    runtime.control.bind_counts = lambda **kw: bind_serving_spec_counts(
        model_name=settings.model_name, manager=manager, device='cpu', **kw)
    interface = runtime.model.get_spec_target_interface()
    assert runtime.algorithm.target_embed_tokens is interface['embed_tokens']
    assert runtime.algorithm.target_lm_head is interface['lm_head']
    assert runtime.algorithm.capability.hidden_state_layers == settings.capture_layer_indices
    if name == 'dflash':
        assert runtime.algorithm.cfg.block_size == 10
    verify = runtime.verify
    def with_real_moe(**kwargs):
        ids = kwargs['input_ids']
        with torch.inference_mode(), no_host_reads(monkeypatch):
            result = layer(torch.zeros((*ids.shape, 8), dtype=torch.bfloat16))
        assert result.shape[:2] == ids.shape
        return verify(**kwargs)
    runtime.verify = with_real_moe
    seqs[1].max_decode_length = 3
    scheduler.bind(seqs, model_context_length=128)
    before = runtime.executor.state.cache_seqlens.clone()
    counts = retire_step(worker, scheduler, seqs, 0)
    assert counts == [depth + 1, 2]
    assert runtime.model.calls[-1].shape == (2, depth + 1)
    assert layer.num_tokens_per_rank == 2 * (depth + 1)
    assert host.calls[-1]['token_counts'] == tuple(counts)
    torch.testing.assert_close(runtime.executor.state.cache_seqlens, before + torch.tensor(counts, dtype=before.dtype))
    # Candidate GPU writes are bounded; only accepted tokens/taps become host state.
    assert pool.calls[-1][1]['valid_token_widths'].tolist() == counts
    assert [store.entries[s.uuid].input_ids.numel() for s in seqs] == [7 + c for c in counts]
    admission = composition_root.create_decode_admission_config(
        page_size=64, speculative_algorithm=name, speculative_num_tokens=depth,
        decode_page_crossing_reserve=reserve,
    )
    assert admission.initial_pages(63, 192) == 2 + reserve
    assert admission.initial_pages(63, 128) == 2
    assert admission.initial_pages(63, 64) == 1


@pytest.mark.parametrize('controlled', [False, True])
def test_policy_never_expands_cli_depth_to_checkpoint_capability(controlled):
    from batchgen.speculative.algorithms.eagle3 import Eagle3Algorithm
    cfg = config_for('eagle3', max_draft_k=8)
    control = NS(choose_depth=lambda depth, active: depth) if controlled else None
    policy = ServingSpecPolicy(control, 3)
    assert policy.decide_draft_k(0, 2, Eagle3Algorithm(cfg).capability) == 3
