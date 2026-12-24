"""CPU coverage of HY4-Flash CLI routing and adapter-owned startup capture."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from batchgen.config.cuda_graph_flag_policy import (
    HY4_FLASH_GRAPH_FAMILY,
    any_cuda_graph_requested,
    cuda_graph_flag_family,
    whole_model_cuda_graph_requested,
)
from batchgen.contracts.parallel_declaration import decode_graph_from_owner
from batchgen.cuda_graph.adapter import CapturePlan, CaptureReuseDecision, ModelCudaGraphAdapter
from batchgen.models.hy import FLASH_MODEL_NAMES
from batchgen.worker.graph_runtime import GraphRuntime
from batchgen.worker.server_config import ServerConfig
from batchgen.worker.worker_lifecycle_engine import RuntimeTeardownTargets, teardown_runtime_resources
from tests.test_cuda_graph_flag_policy import _load_server_args_module


def parse(model, *flags):
    return _load_server_args_module()._build_parser().parse_args(
        ["--model", model, "--host-kv-cache-size", "1", *flags]
    )


@pytest.mark.parametrize("model", sorted(FLASH_MODEL_NAMES) + ["tencent/Hy4-flash", "tencent/Hy4-flash-FP8"])
def test_opt_in(model):
    assert cuda_graph_flag_family(model) == HY4_FLASH_GRAPH_FAMILY
    for flags, enabled in [
        ([], False), (["--disable-cuda-graphs"], False),
        (["--enable-cuda-graph"], True), (["--enable-cuda-graphs"], True),
    ]:
        args = parse(model, *flags)
        assert (args.cuda_graph_max_bucket_size, args.cuda_graph_num_buckets) == (128, 16)
        assert any_cuda_graph_requested(model, enable_cuda_graph=args.enable_cuda_graph) is enabled
        assert GraphRuntime().whole_model_decode_graphs_requested(
            args, model, requested=whole_model_cuda_graph_requested
        ) is enabled
    with pytest.raises(SystemExit) as exc:
        parse(model, "--enable-cuda-graph", "--disable-cuda-graphs")
    assert exc.value.code == 2


def config_line(runtime):
    graph = decode_graph_from_owner(runtime)
    return ServerConfig(
        prefill_attn="dp:streamed", prefill_moe="ep2:resident", decode_attn="dp:streamed", decode_moe="ep2:resident",
        cuda_graphs=graph.mode != "off", graph_buckets=graph.buckets,
        host_kv_gib=1, device_kv_gib=1, host_kv_pages=1, device_kv_pages=1,
        gpu_memory_frac=0.9, max_pool=1, num_layers=1, num_layers_full=1,
    ).log_line(generation=1, node=0)


@pytest.mark.parametrize("model", ["tencent/Hy4-flash", "tencent/Hy4-flash-FP8"])
@pytest.mark.parametrize("mode", ["disabled", "retire", "shutdown", "stale", "incomplete", "missing_adapter"])
def test_startup_capture(monkeypatch, model, mode):
    args = parse(model, "--disable-cuda-graphs" if mode == "disabled" else "--enable-cuda-graph",
                 "--cuda-graph-max-bucket-size", "32", "--cuda-graph-num-buckets", "6")
    runtime = GraphRuntime()
    adapter = Mock(spec=ModelCudaGraphAdapter)
    adapter.advertised_modes.return_value = []
    adapter.is_supported.return_value = True
    adapter.post_capture_finalize.return_value = None
    expected = (1, 2, 4, 8, 16, 32)
    adapter.check_capture_reuse.return_value = CaptureReuseDecision("capture", expected)
    segment = object()
    adapter.prepare_capture.return_value = CapturePlan(
        segments=(("decode", segment),), whole_model_segment=segment,
        whole_model_segment_name="decode", capture_buckets=expected,
        per_bucket_capture=True, requires_collective_barrier=False,
    )
    initializer = Mock()
    initializer.get_cuda_graph_adapter.return_value = None if mode == "missing_adapter" else adapter
    runtime.adopt_adapter(initializer, model_name=model)
    manager = Mock(is_captured=False)
    captured = set()

    def capture(buckets):
        captured.update(buckets)
        manager.is_captured = True

    def release(*, manager):
        captured.clear()
        manager.is_captured = False

    manager.warmup_and_capture_buckets.side_effect = capture
    manager.has_bucket_for_all_segments.side_effect = lambda b: b in captured and not (mode == "incomplete" and b == 8)
    adapter.release_all.side_effect = release
    monkeypatch.setattr(GraphRuntime, "new_manager", lambda *a, **kw: manager)
    gpu = object()
    jit = Mock()

    def requested():
        return runtime.whole_model_decode_graphs_requested(args, model, requested=whole_model_cuda_graph_requested)

    def sizes():
        return runtime.decode_graph_bucket_sizes(args, 16)

    def warmup():
        jit.assert_called_once_with(gpu, decode_buckets=list(expected))
        runtime.warmup_cuda_graphs(
            args=args, engine_config=SimpleNamespace(Basic_Config=SimpleNamespace()),
            rank=0, model_name=model, torch_device="cpu", model_config=None, model=None,
            core_engine=None, world_size=1, disable_decode_host_kv_staging=False,
            decode_state=None, current_phase_state=lambda: SimpleNamespace(cur_batch=[], max_seqlen=0),
            debug_values=None, decode_graph_bucket_sizes=sizes, max_decode_rank_bsz=lambda: 16,
            bind_graph_capture_kv_manager=Mock(), bind_graph_capture_kv_managers=Mock(),
            holds_instance=lambda phase: True, warn_span=Mock(), deployment_context_bound_tokens=lambda: 1,
            release_stale_graph_state=Mock(), gpu_manager=gpu, finalize_pool=Mock(),
            local_rank=0, gpu_memory_frac=0.9, decode_ctx=None,
        )

    def startup():
        runtime.capture_startup_decode_graphs(
            rank=0, requested=requested, warmup=warmup,
            prewarm=lambda: runtime.prewarm_decode_jit(
                prewarm=jit, requested=requested, bucket_sizes=sizes, gpu_manager=gpu,
            ),
        )

    if mode in ("incomplete", "missing_adapter"):
        message = "Missing decode CUDA graph buckets" if mode == "incomplete" else "produced no decode graphs"
        with pytest.raises(RuntimeError, match=message):
            startup()
        runtime.drop_refs_for_shutdown()
        assert not captured
        return
    startup()
    if mode == "disabled":
        jit.assert_called_once_with(gpu, decode_buckets=None)
        adapter.prepare_capture.assert_not_called()
    else:
        ctx, buckets = adapter.prepare_capture.call_args.args
        assert tuple(ctx.bucketing.bucket_sizes) == buckets == expected
        assert manager.warmup_and_capture_buckets.call_args_list == [call([b]) for b in expected]
        assert "adapter.decode" in runtime.live_graph_owners()
        runtime.assert_state_kept("suspend", rank=0)
        line = config_line(runtime)
        assert line.startswith("[SERVER_CONFIG]")
        assert "cuda_graphs=on graph_buckets=1,2,4,8,16,32 " in line
        if mode == "retire":
            runtime.release_decode_instance()
        elif mode == "stale":
            runtime.release_stale_whole_model_graph_state(torch_device="cpu")

        def drop_model_and_kv():
            assert not captured and not runtime.live_graph_owners()

        teardown_runtime_resources(RuntimeTeardownTargets(
            rank=0, core_engine=None, graph=runtime, drop_model_and_kv=drop_model_and_kv,
            drop_buffers_and_state=Mock(), drop_engine_refs=Mock(), drop_weights_storage=Mock(),
            collect_garbage=Mock(),
        ))
        adapter.release_all.assert_called_once_with(manager=manager)
    assert not captured and not runtime.live_graph_owners()
    assert "cuda_graphs=off graph_buckets=none " in config_line(runtime)
