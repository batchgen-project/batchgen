"""HY4 Flash whole-model segments. GraphRuntime owns capture and teardown."""
from dataclasses import dataclass
import logging
import time
import weakref

import torch

from batchgen.cuda_graph.adapter import (
    CapturePlan, CaptureReuseDecision, GraphDecision, GraphMode, ModelCudaGraphAdapter, SegmentBundle,
)
from batchgen.cuda_graph.buckets import decode_graph_bucket_sizes
from batchgen.cuda_graph.graph_manager import TensorSpec


logger = logging.getLogger(__name__)
DECODE_REGIMES = ("dense", "sparse")


class FlashDecodeGraphs:
    """Model-side descriptions only. Never keep a graph alive across teardown."""

    def __init__(self):
        self._manager = None
        self._specs = {}
        self.segments = {}

    @property
    def manager(self):
        return self._manager() if self._manager else None

    def prepare(self, examples, forward):
        if self.segments:
            raise RuntimeError("hy_v4_flash refuses CUDA graph capture after readiness")
        if not examples:
            raise ValueError("No Flash decode buckets were supplied")
        self.start = time.perf_counter()
        self.device = next(iter(examples.values()))["input_ids"].device
        specs = {}
        for size, buffers in examples.items():
            if (size <= 0 or buffers["input_ids"].shape != (size,)
                    or any(t.device != self.device or t.ndim == 0 for t in buffers.values())):
                raise ValueError(f"Invalid hy_v4_flash decode graph inputs for bucket {size}")
            specs[size] = {k: TensorSpec(tuple(v.shape), v.dtype) for k, v in buffers.items()}

        class Segment:
            def __init__(self, regime):
                self.regime = regime

            def get_static_input_specs(self, bucket_size):
                return specs[bucket_size]

            def initialize_static_inputs(self, inputs, bucket_size):
                for name, buf in inputs.items():
                    buf.copy_(examples[bucket_size][name])

            def forward(self, **inputs):
                logits = forward(regime=self.regime, **inputs)
                if logits.dtype != torch.float32 or logits.shape != (inputs["input_ids"].numel(), 120832):
                    raise ValueError("HY4 Flash graph requires FP32 full-vocabulary logits")
                return {"logits": logits}

        self._specs, self.examples = specs, examples
        self.segments = {name: Segment(name) for name in DECODE_REGIMES}

    def publish(self, manager, rank):
        if not all(manager.has_graph(regime, n) for regime in DECODE_REGIMES for n in self._specs):
            raise RuntimeError("Flash whole-model graph ladder is incomplete")
        self._manager = weakref.ref(manager)
        if rank == 0:
            logger.info(
                "[HY4_FLASH_DECODE_GRAPH] rank=%d captured whole-model decode ladder "
                "(buckets=%s regimes=%s) in %.2fs",
                rank, sorted(self._specs), "+".join(DECODE_REGIMES), time.perf_counter() - self.start,
            )

    def release(self):
        manager = self.manager
        self._manager = None
        if manager is not None:
            for size in self._specs:
                manager.drop_bucket(size)
        self.segments.clear()
        self._specs.clear()
        self.examples = {}

    def replay(self, *, regime, **inputs):
        size = inputs["input_ids"].numel()
        if self.manager is None or size not in self._specs:
            raise ValueError(f"Uncaptured hy_v4_flash decode bucket {size}")
        specs = self._specs[size]
        if inputs.keys() != specs.keys() or any(
            t.shape != specs[k].shape or t.dtype != specs[k].dtype or t.device != self.device
            for k, t in inputs.items()
        ):
            raise ValueError(f"Decode metadata disagrees with captured bucket {size}")
        return self.manager.replay(regime, size, **inputs)["logits"]


class _RegimeManager:
    """Expose the two physical graphs as one logical whole-model segment."""

    def __init__(self, manager, graphs):
        self.manager = manager
        self.graphs = graphs
        self.bucketing = manager.bucketing

    def has_graph(self, name, bucket):
        return all(self.manager.has_graph(r, bucket) for r in DECODE_REGIMES)

    def drop_bucket(self, bucket):
        self.manager.drop_bucket(bucket)

    def replay(self, name, batch_size, *, regime, **inputs):
        if inputs["input_ids"].numel() != batch_size:
            raise ValueError("Flash replay bucket disagrees with prepared inputs")
        return {"logits": self.graphs.replay(regime=regime, **inputs)}


@dataclass(frozen=True)
class _FlashDecision(GraphDecision):
    regime: str = ""


class HyV4FlashCudaGraphAdapter(ModelCudaGraphAdapter):
    def __init__(self):
        self.release_context()

    def is_supported(self, engine_config):
        return bool(engine_config.Basic_Config.enable_cuda_graphs)

    def advertised_modes(self):
        return [GraphMode.WHOLE_MODEL]

    def select_buckets(self, engine_config):
        basic = getattr(engine_config, "Basic_Config", engine_config)
        top = getattr(basic, "cuda_graph_max_bucket_size", 128)
        width = getattr(engine_config, "max_batch_size", None) or top
        return decode_graph_bucket_sizes(top, getattr(basic, "cuda_graph_num_buckets", 16), width)

    def build_segments(self, *, model, bucketing, gpu_kv_manager, **kwargs):
        model.owner.prewarm_decode_graphs(gpu_kv_manager, decode_buckets=bucketing.bucket_sizes)
        self.model = model
        graphs = model.owner.graphs
        return SegmentBundle(whole_model=graphs.segments["dense"], shared_resources=graphs.segments)

    def check_capture_reuse(self, existing_manager, setup_ctx):
        if existing_manager is None:
            return super().check_capture_reuse(existing_manager, setup_ctx)
        if self.model is not setup_ctx.model or tuple(setup_ctx.bucketing.bucket_sizes) != self.captured_buckets:
            raise RuntimeError("Flash decode model or captured buckets changed")
        self.model.bind_decode_pool(setup_ctx.gpu_kv_manager, self.captured_buckets)
        return CaptureReuseDecision("reuse")

    def prepare_capture(self, setup_ctx, capture_buckets):
        if setup_ctx.model.owner._sealed:
            raise RuntimeError("Flash refuses capture after readiness")
        bundle = self.build_segments(model=setup_ctx.model, bucketing=setup_ctx.bucketing,
                                     gpu_kv_manager=setup_ctx.gpu_kv_manager)
        return CapturePlan(segments=tuple(bundle.shared_resources.items()),
                           whole_model_segment=bundle.whole_model, whole_model_segment_name="whole_model",
                           capture_buckets=tuple(capture_buckets), requires_collective_barrier=setup_ctx.world_size > 1)

    def post_capture_finalize(self, manager, plan, setup_ctx):
        graphs = self.model.owner.graphs
        graphs.publish(manager, setup_ctx.rank)
        self.captured_buckets = plan.capture_buckets
        return {"cuda_graph_manager": _RegimeManager(manager, graphs)}

    def capture_signature(self, *, bucket, gpu_kv_manager, max_seqlen):
        primary = getattr(gpu_kv_manager, "primary", gpu_kv_manager)
        table = primary.get_cuda_graph_page_table_storage()
        return (bucket, max_seqlen, table.data_ptr(), tuple(table.shape), primary.config.page_size_tokens,
                self.model.pool_signature, self.model.owner.world_size, self.model.config.num_attention_heads)

    def capture_inputs_for(self, *, bucket, segment_name, batch_state):
        return self.model.owner.graphs.examples[bucket]

    def eligibility(self, batch_state):
        if self.captured_buckets and self.model.owner.graphs.manager is not None:
            width, regime = self.model._decode_shape(batch_state.local_bsz, batch_state.max_seqlen)
            if width in self.captured_buckets and width >= batch_state.max_rank_bsz:
                return _FlashDecision(GraphMode.WHOLE_MODEL, width, regime=regime)
        return GraphDecision(GraphMode.EAGER, None, "uncaptured Flash bucket",
                             fail_on_eager=batch_state.graph_required)

    def prepare_replay_inputs(self, *, decision, batch_state, segment_name):
        inputs, self.pending = self.model.prepare_decode_step(
            batch_state.input_ids.reshape(-1).long(), batch_state.position_ids,
            batch_state.cur_batch_sequence_ids, decision.bucket)
        return dict(regime=decision.regime, **inputs)

    def stage_post_graph_kv(self, *, decision, batch_state, graph_outputs):
        pending, self.pending = self.pending, None
        self.model.finish_decode_step(*pending)

    def run_eager_reference(self, *, segment_name, batch_state, captured_inputs, probe_layers=()):
        raise RuntimeError("Flash eager comparison requires an isolated copy of paged decode state")

    def release_all(self, *, manager):
        if getattr(self, "model", None) is not None:
            self.model.owner.graphs.release()
        self.captured_buckets = ()

    def release_context(self):
        if getattr(self, "model", None) is not None:
            self.model.owner.graphs.release()
        self.model = self.pending = None
        self.captured_buckets = ()
