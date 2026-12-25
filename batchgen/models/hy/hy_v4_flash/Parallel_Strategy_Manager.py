"""Rank-local construction of a Flash phase from published host tensor views."""
from contextlib import contextmanager
from types import SimpleNamespace

import torch
from torch import nn

from batchgen.contracts.parallel_declaration import (
    DecodeGraphDeclaration, GROUP_DIVISOR, GROUP_WORLD, LayoutSupport, ModuleSupport,
    SCHEME_DP, SCHEME_EP, SCHEME_TP, RESIDENCY_RESIDENT, RESIDENCY_STREAMED,
    UnsupportedLayoutError, check_planned_server_layout,
)
from batchgen.contracts.phase_lifecycle import ExitMode
from .diagnostics import HyV4WorkerDiagnostics
from batchgen.runtime.utils import preserve_module_shapes
from .layers import HyV4RotaryEmbedding
from .mla import bind_absorbed_kv_weights
from .tp_weight_sharding import shard_hy4_attn_tensor
from .decode_cuda_graph import FlashDecodeGraphs
from .expert_storage import ResidentExperts, WaveTiming, prepare_host_tensor, stream_buffers
from .engram import hash_parameters
from .hy_v4_flash_publication import text_schema
from .model import HyV4FlashForCausalLM
from .serving_attn import BlockFP8Linear
from .serving_engram import MappedEmbedding, stack_carrier_weights
from .vision import HyV4FlashVisionEncoder
from .weights import _module_name
from .wrappers import forward_packed


class FlashPhase:
    """One phase with head-sharded attention, local experts and host-owned Engram tables."""

    def __init__(self, config, layout, rank, weights, device, tp_group, ep_group,
                 resident_experts=None, shared_skeleton=None):
        self.config, self.layout, self.rank = config, layout, rank
        tp = layout.attention.group_size
        ep = layout.moe.group_size
        if not 0 <= rank < layout.world_size or (tp > 1 and tp_group is None) or (ep > 1 and ep_group is None):
            raise ValueError(f"Missing process group for Flash layout {layout.render()}, rank={rank}")
        if ep == 1:
            ep_group = None
        if tp == 1:
            tp_group = None
        self.tp_group, self.ep_group = tp_group, ep_group
        self.device = torch.device(device)
        self.vision = None
        self.streamed = layout.moe.residency == "streamed"
        self.expert_start = rank % ep * (config.n_routed_experts // ep)
        self._copy_stream = None
        self._buffers = None
        self._ready = None
        self._consumed = None
        self._used = [False, False]
        self.experts = {}
        self._timings = []
        if shared_skeleton is None:
            self.embeddings = {}
            with preserve_module_shapes(), torch.device("meta"):
                self.model = HyV4FlashForCausalLM(config).eval()
        else:
            self.model, self.embeddings = shared_skeleton
        schema = text_schema(config)
        scaled = {}
        modules = {}
        for name, entry in schema.items():
            is_expert = ".mlp.experts." in name
            if shared_skeleton is not None and not is_expert:
                continue
            parent, _, leaf = name.rpartition(".")
            if parent not in modules:
                modules[parent] = weights.get_weights(parent)
            tensor = modules[parent][leaf]
            if (tuple(tensor.shape) != entry.shape or tensor.device.type != "cpu"
                    or str(tensor.dtype).removeprefix("torch.") != entry.dtype):
                raise ValueError(f"Published Flash tensor disagrees with the release: {name}")
            if ".multi_head_embedding.embedding.weight" in name:
                self.embeddings[int(name.split(".")[2])] = MappedEmbedding(tensor, self.device)
                continue
            if is_expert:
                if resident_experts is not None:
                    continue
                count = config.n_routed_experts // ep
                shard = tensor.narrow(0, self.expert_start, count)
                i = int(name.split(".")[2])
                self.experts.setdefault(i, {})[leaf] = prepare_host_tensor(leaf, shard, self.device)
                continue
            if ".self_attn." in name:
                suffix = name.split(".self_attn.", 1)[1]
                if suffix.startswith(("q_b_proj.", "kv_b_proj.", "linear_gate.", "o_proj.", "learnable_sink_param")):
                    tensor = shard_hy4_attn_tensor(tensor, suffix, tp, rank % tp)
            if name.endswith(".lookup_table"):
                i = int(name.split(".")[2])
                eng = self.model.model.layers[i].engram_layer
                mapped, odd = hash_parameters(tensor, eng.pad_id, eng.vocab_size, eng.seed, i + 1)
                eng.mapped_vocab, eng.multipliers = mapped.to(device), odd.to(device)
                eng.primes = torch.tensor(config.engram["layer_head_vocab_sizes"][str(i+1)], device=device)
            if ".engram_layer." in name and (".key_projs." in name or ".value_proj." in name) and leaf == "weight":
                tensor = tensor.chunk(tp, dim=1)[rank % tp].contiguous()
            value = tensor.to(device)
            if name.endswith("_scale_inv") or name + "_scale_inv" in schema:
                scaled.setdefault(parent, {})[leaf] = value
            else:
                path, _, key = _module_name(name).rpartition(".")
                dest = self.model.get_submodule(path)
                if key in dest._buffers:
                    setattr(dest, key, value)
                else:
                    setattr(dest, key, nn.Parameter(value, requires_grad=False))
        self.resident = resident_experts
        if not self.streamed:
            if self.resident is None:
                self.resident = ResidentExperts(self.experts, self.device)
            self.experts = self.resident.views
        if shared_skeleton is not None:
            # Sharding and binding below modify the model in place.
            return
        for parent, args in scaled.items():
            path, _, key = parent.rpartition(".")
            setattr(self.model.get_submodule(path), key, BlockFP8Linear(args["weight"], args["weight_scale_inv"]))
        for i, layer in enumerate(self.model.model.layers):
            attn = layer.self_attn
            attn.num_heads //= tp
            attn.attn_tp_size, attn.attn_tp_group = tp, tp_group
            kind = config.layer_types[i]
            with torch.device(device):
                attn.rotary_emb = HyV4RotaryEmbedding(config.qk_rope_head_dim, config.max_position_embeddings,
                                                       config.rope_parameters[kind]["rope_theta"])
            if attn.compressed_indexer is not None:
                attn.compressed_indexer.rope = attn.rotary_emb
            bind_absorbed_kv_weights(attn)
            eng = layer.engram_layer
            if eng is not None:
                projections = [*eng.key_projs, eng.value_proj]
                heads = len(eng.lookup_per_head_norms) // tp
                first = (rank % tp) * heads
                gamma = torch.stack([n.weight for n in eng.lookup_per_head_norms[first:first+heads]])
                bias = torch.cat([p.bias for p in projections]) if rank % tp == 0 else None
                self.embeddings[i] = (self.embeddings[i], gamma, torch.cat([p.weight for p in projections]),
                                      bias, stack_carrier_weights(eng), first, tp_group)

    def load_vision(self, weights):
        """Replicate the tower once per prefill entry, outside the shared skeleton."""
        with preserve_module_shapes(), torch.device("meta"):
            tower = HyV4FlashVisionEncoder(self.config.vision_config)
        modules, state = {}, {}
        for key, expected in tower.state_dict().items():
            parent, _, leaf = ("vit." + key).rpartition(".")
            if parent not in modules:
                modules[parent] = weights.get_weights(parent)
            value = modules[parent][leaf]
            if value.device.type != "cpu" or value.dtype != torch.bfloat16 or value.shape != expected.shape:
                raise ValueError(f"Invalid published vision tensor vit.{key}")
            state[key] = value.to(self.device, non_blocking=True)
        tower.load_state_dict(state, assign=True)
        self.vision = tower.requires_grad_(False).eval()

    def ensure_stream_buffers(self):
        if not self.streamed or self._buffers is not None:
            return
        template = self.experts[self.config.first_k_dense_replace]
        if self.device.type == "cuda":
            if self._copy_stream is None:
                self._copy_stream = torch.cuda.Stream(device=self.device)
            self._ready = [torch.cuda.Event(), torch.cuda.Event()]
            self._consumed = [torch.cuda.Event(), torch.cuda.Event()]
        self._buffers = stream_buffers(template, self.device)
        if self._copy_stream is not None:
            # Recycled storage can still have pending work on the allocating stream.
            self._copy_stream.wait_stream(torch.cuda.current_stream(self.device))
        self._used = [False, False]

    def release_stream_buffers(self):
        if not self.streamed or self._buffers is None:
            return
        # Drain both users of the double buffer at the phase boundary.
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
            if self._copy_stream is not None:
                self._copy_stream.synchronize()
        for wave in self._timings:
            wave.report()
        self._timings.clear()
        self._buffers = None
        self._ready = None
        self._consumed = None
        self._used = [False, False]

    @classmethod
    def alias(cls, source, layout):
        """Reuse identical GPU weights/experts/embeddings for the peer phase."""
        if (source.layout.attention != layout.attention or source.layout.moe != layout.moe
                or source.layout.world_size != layout.world_size):
            raise ValueError("FlashPhase.alias requires identical attention and MoE layouts")
        if source.streamed:
            raise ValueError("FlashPhase.alias requires resident expert residency")
        if not source.resident.arena.is_mapped:
            raise RuntimeError("Cannot alias unmapped Flash experts")
        phase = cls.__new__(cls)
        phase.resident = source.resident
        phase.config = source.config
        phase.layout = layout
        phase.rank = source.rank
        phase.tp_group = source.tp_group
        phase.ep_group = source.ep_group
        phase.device = source.device
        phase.streamed = False
        phase.expert_start = source.expert_start
        phase.embeddings = source.embeddings
        phase.experts = source.experts
        phase.model = source.model
        phase.vision = None
        return phase

    def _prefetch(self, i):
        b = i % len(self._buffers)
        if self._used[b]:
            self._copy_stream.wait_event(self._consumed[b])
        with torch.cuda.stream(self._copy_stream):
            for name, tensor in self.experts[i].items():
                if not tensor.is_pinned():
                    raise ValueError(f"Streamed expert tensor {name!r} is not pinned")
                self._buffers[b][name].copy_(tensor, non_blocking=True)
            self._ready[b].record(self._copy_stream)

    @torch.inference_mode()
    def forward(self, input_ids, *, rows_per_rank, **state):
        wave = None
        if self.streamed:
            self.ensure_stream_buffers()
            while self._timings and self._timings[0].end.query():
                self._timings.pop(0).report()
            if self.device.type == "cuda":
                wave = WaveTiming(torch.cuda.current_stream(self.device))
        tp = self.layout.attention.group_size

        @contextmanager
        def weights(i):
            tensors = self.experts[i]
            if self.streamed:
                depth = len(self._buffers)
                b = i % depth
                if depth == 1 or i == self.config.first_k_dense_replace:
                    self._prefetch(i)
                if depth > 1 and i + 1 < self.config.num_hidden_layers:
                    self._prefetch(i + 1)
                wave.wait(self._ready[b])
                tensors = self._buffers[b]
            try:
                yield dict(ep_group=self.ep_group, tp_group=self.tp_group, tp_size=tp, tp_rank=self.rank % tp,
                       expert_start=self.expert_start, rows_per_rank=rows_per_rank,
                       experts=SimpleNamespace(**tensors))
            finally:
                if self.streamed:
                    self._consumed[b].record(torch.cuda.current_stream(self.device))
                    self._used[b] = True

        result = forward_packed(self.model, input_ids, embeddings=self.embeddings, moe_weights=weights,
                              decode=self.layout.phase == "decode", vision=self.vision, **state)
        if wave is not None:
            wave.finish()
            self._timings.append(wave)
        return result


def _layouts(phase):
    attns = (ModuleSupport(SCHEME_DP, (RESIDENCY_RESIDENT,)),
             ModuleSupport(SCHEME_TP, (RESIDENCY_RESIDENT,), GROUP_DIVISOR))
    moes = [ModuleSupport(SCHEME_EP, (RESIDENCY_RESIDENT,), GROUP_WORLD)]
    if phase == "prefill":
        moes.append(ModuleSupport(SCHEME_DP, (RESIDENCY_STREAMED,)))
    return tuple(LayoutSupport(attn, moe) for attn in attns for moe in moes)


class HyV4FlashParallelStrategyManager(HyV4WorkerDiagnostics):
    SUPPORTED_LAYOUTS = {phase: _layouts(phase) for phase in ("prefill", "decode")}
    decode_prewarm_compiles_kernels = True
    rank_token_counts_on_cpu = True

    def __init__(self, loaded_model_config=None, engine_config=None, model_config=None, core_engine=None,
                 skeleton_state_dict=None, local_rank=0, global_rank=0, world_size=1, load_dfly=False):
        if engine_config is None or engine_config.Basic_Config.server_layout is None:
            raise NotImplementedError("hy_v4_flash requires a planner-resolved single-node layout")
        self.layout = engine_config.Basic_Config.server_layout
        if local_rank != global_rank or self.layout.decode.world_size != world_size:
            raise ValueError("hy_v4_flash worker ranks disagree with the single-node layout")
        check_planned_server_layout(type(self), self.layout, world_size)
        self.server_layout = self.layout
        if load_dfly and not getattr(loaded_model_config.parameter_server, "dfly_state_dict", None):
            raise ValueError("Flash DFly requires published draft weights")
        self.config = loaded_model_config
        self.engine_config = engine_config
        self.core_engine = core_engine
        self.world_size = world_size
        self.attn_tp_size = self.layout.decode.attention.group_size
        self.attn_tp_group = None
        self._tp_groups = {}
        self._instances = {}
        self._active = None
        self._sealed = False
        self._prefill_prewarmed = False
        self._expert_arena = None
        self._rows_per_rank = 0
        self._decode_width = 0
        self._decode_state = None
        self._comm = None
        self.host_pages = None
        self._admission_pending = False
        self.model = None
        self.weight_copy_task = {}
        self.rank, self.device = global_rank, torch.device("cuda", local_rank)
        self.graphs = FlashDecodeGraphs()

    def build_phase(self, phase, weights, tp_group, ep_group):
        if phase not in ("prefill", "decode"):
            raise ValueError(f"Unknown hy_v4_flash phase {phase!r}")
        layout = getattr(self.layout, phase)
        resident = shared_skeleton = None
        for _, model in self._instances.values():
            peer = model.phase
            if peer.device != self.device or peer.layout.world_size != layout.world_size:
                continue
            same_attention = peer.layout.attention == layout.attention
            if layout.moe.residency == RESIDENCY_RESIDENT and not peer.streamed and peer.layout.moe == layout.moe:
                peer.resident.resume()
                if same_attention:
                    return FlashPhase.alias(peer, layout)
                resident = peer.resident
            if same_attention:
                shared_skeleton = (peer.model, peer.embeddings)
        return FlashPhase(self.config, layout, self.rank, weights, self.device, tp_group, ep_group,
                          resident_experts=resident, shared_skeleton=shared_skeleton)

    def prewarm_decode(self, phase, state, bucket_inputs):
        if phase.layout != self.layout.decode:
            raise ValueError("Capture requires the planned decode layout")
        self.graphs.prepare(bucket_inputs, lambda **metadata: state.decode(phase, **metadata))

    def parallel_declaration(self, decode_graph_state=None):
        return self.layout.declaration(decode_graph_state or DecodeGraphDeclaration.off())

    def set_comm(self, comm):
        self._comm = comm

    def default_prefill_moe_mode(self):
        return "streamed" if self.layout.prefill.moe.residency == "streamed" else "resident_ep"

    def set_prefill_moe_mode(self, mode):
        if mode != self.default_prefill_moe_mode():
            raise UnsupportedLayoutError(f"hy_v4_flash planned prefill mode conflicts with {mode!r}")

    def prefill_uses_resident_ep(self):
        return self.default_prefill_moe_mode() == "resident_ep"

    def supports_group_pool_prefill(self):
        return True

    def supports_resident_ep_pool_prefill(self):
        return True

    def supports_decode_eplb(self):
        return False

    def prefill_pool_layout(self):
        return dict(num_layers=self.config.num_hidden_layers, num_kv_heads=1,
                    k_head_dim=self.engine_config.Device_Paged_KV_Config.k_head_dim, v_head_dim=0,
                    layer_map=tuple(range(self.config.num_hidden_layers)))

    def set_num_tokens_per_rank(self, num_tokens_per_rank):
        self._rows_per_rank = int(num_tokens_per_rank)

    def set_rank_token_counts(self, all_rank_counts):
        """Record boundary-synced per-rank decode batch counts across all ranks."""
        if isinstance(all_rank_counts, torch.Tensor):
            max_n = int(all_rank_counts.max().item()) if all_rank_counts.numel() else 0
        else:
            counts = list(all_rank_counts)
            max_n = int(max(counts)) if counts else 0
        if self._active is not None and self._active.phase == "decode" and self.model is not None:
            self.model.mark_decode_boundary(max_n)

    def prepare_resident_ep_prefill_output(self, num_global):
        # Each Flash EP layer allocates the output in its collective.
        if num_global < 0:
            raise ValueError("negative prefill row count")

    def run_resident_ep_collective_only_prefill(self):
        if self._active is None or self._active.phase != "prefill" or not self.prefill_uses_resident_ep():
            raise RuntimeError("Flash collective-only prefill requires active resident EP")
        self.model.empty_prefill(self._rows_per_rank)

    def _groups(self, layout):
        dist = torch.distributed
        ep = dist.group.WORLD if layout.moe.group_size > 1 else None
        tp = layout.attention.group_size
        if tp == 1:
            return None, ep
        if tp not in self._tp_groups:
            for start in range(0, self.world_size, tp):
                ranks = list(range(start, start + tp))
                group = dist.new_group(ranks=ranks)
                if self.rank in ranks:
                    self._tp_groups[tp] = group
        return self._tp_groups[tp], ep

    def phase_enter(self, key, ctx):
        from .worker_runtime import FlashWorkerModel
        if key.prefill_moe_mode is not None:
            self.set_prefill_moe_mode(key.prefill_moe_mode)
        if self._active is not None and self._active != key:
            raise RuntimeError("Flash worker must exit its active phase before entering another")
        if key.phase == "decode":
            if type(ctx.max_num_seq) is not int or ctx.max_num_seq < 1:
                raise ValueError("Flash decode requires positive max_num_seq")
            if self.world_size > 1 and ctx.comm is None:
                raise ValueError("Flash decode requires a communicator")
            if self._decode_state is not None and ctx.max_num_seq > self._decode_width:
                raise UnsupportedLayoutError(f"Flash decode width {ctx.max_num_seq} exceeds prewarmed capacity")
            self._decode_width = max(self._decode_width, ctx.max_num_seq)
        existing = self._instances.get(key.phase)
        if existing is not None and existing[0] != key:
            raise RuntimeError("Flash worker must retire the incompatible phase key")
        if existing is None:
            layout = getattr(self.layout, key.phase)
            if key.phase == "decode" and self._sealed:
                raise RuntimeError("hy_v4_flash cannot rebuild captured decode weights after readiness")
            groups = self._groups(layout)
            phase = self.build_phase(key.phase, self.config.parameter_server, *groups)
            existing = (key, FlashWorkerModel(self, phase))
            self._instances[key.phase] = existing
        phase = existing[1].phase
        if phase.resident is not None:
            phase.resident.resume()
            if key.phase == "decode":
                self._expert_arena = phase.resident.arena
        if key.phase == "prefill" and self.config.vision_config is not None:
            phase.load_vision(self.config.parameter_server)
        phase.ensure_stream_buffers()
        if key.phase == "prefill" and not self._prefill_prewarmed and phase.device.type == "cuda":
            self.prewarm_prefill(existing[1])
        self._active, self.model = key, existing[1]
        self.attn_tp_size = getattr(self.layout, key.phase).attention.group_size
        self.attn_tp_group = self.model.phase.tp_group
        return self.model, self.weight_copy_task

    def holds_instance(self, phase: str) -> bool:
        if phase not in self.SUPPORTED_LAYOUTS:
            raise ValueError(f"Unknown Flash phase {phase!r}")
        return phase in self._instances

    def admit(self, key, ctx):
        if self._active != key:
            raise RuntimeError("Flash admission requires a matching active phase")
        if len(set(ctx.uuids)) != len(ctx.uuids):
            raise ValueError("Duplicate Flash admission UUID")
        if key.phase == "decode":
            rows = ctx.local_indices
            if (rows is None or len(rows) > min(len(ctx.uuids), self._decode_width)
                    or len(rows) != len(set(rows)) or any(type(r) is not int or r < 0 for r in rows)):
                raise ValueError("Invalid Flash decode local_indices")
            self.model.start_admission()
            self._admission_pending = True

    def phase_exit(self, key, mode):
        existing = self._instances.get(key.phase)
        if existing is None or existing[0] != key:
            raise ValueError("Flash phase_exit key does not match a held instance")
        if mode not in (ExitMode.SUSPEND, ExitMode.RETIRE):
            raise ValueError(f"Unsupported Flash exit mode {mode!r}")
        if mode is ExitMode.SUSPEND and self._active != key:
            raise ValueError("Only the active Flash phase may suspend")
        if self._active == key:
            existing[1].finish_phase()
            self._active, self.model = None, None
        if mode is ExitMode.RETIRE and key.phase == "decode":
            existing[1].release_verify_graphs()
            self.graphs.release()
        existing[1].phase.vision = None
        existing[1].phase.release_stream_buffers()
        resident = existing[1].phase.resident
        # A suspended alias may be retired while its peer is still executing.
        if resident is not None and (self.model is None or self.model.phase.resident is not resident):
            resident.suspend()
        if mode is ExitMode.RETIRE:
            del self._instances[key.phase]
            if key.phase == "decode":
                self._expert_arena = None
                self._decode_state = None
                self.graphs = FlashDecodeGraphs()

    @property
    def decode_graphs_persist_across_suspend(self):
        return self.engine_config.Basic_Config.enable_cuda_graphs and self.holds_instance("decode")

    @property
    def decode_experts_resident(self):
        return self._expert_arena is not None and self._expert_arena.is_mapped

    def prewarm_decode_graphs(self, gpu_manager, decode_buckets=None):
        if self._active is None or self._active.phase != "decode":
            raise RuntimeError("Flash prewarm requires the active decode phase")
        if decode_buckets is None:
            cap = self._decode_width
            decode_buckets = [w for w in (1, 2, 4, 8, 16, 32, 64, 128) if w < cap] + [cap]
        widths = tuple(sorted(set(decode_buckets)))
        if not widths or widths[0] < 1 or widths[-1] < self._decode_width:
            raise ValueError("Flash graph ladder must cover the planned decode width")
        self.model.bind_decode_pool(gpu_manager, widths)

    @torch.inference_mode()
    def prewarm_prefill(self, worker):
        """Exercise fresh and paged prefill without publishing a synthetic sequence."""
        from .serving_compressed_indexer import PackedIndexPlan
        from .wrappers import PagedFlashBatch

        if self._sealed:
            raise RuntimeError("Flash prefill prewarm after readiness")
        phase = worker.phase
        size = self.engine_config.Host_Paged_KV_Config.page_size
        scratch = torch.empty((1, size, 1, worker.kv_width), device=self.device, dtype=worker.kv_dtype)
        state = PagedFlashBatch(self.config, [scratch] * self.config.num_hidden_layers,
                                (size + 255) // 256, 1, self.device)
        plan = PackedIndexPlan([0], [0], [size], [list(range((size + 255) // 256))], self.device)
        ids = torch.zeros(size, device=self.device, dtype=torch.long)
        table = torch.zeros((1, 1), device=self.device, dtype=torch.int32)
        cu = torch.tensor([0, size], device=self.device, dtype=torch.int32)
        tp = phase.layout.attention.group_size
        for dense in (True, False):
            state.prefill(phase, plan, ids, table, plan.positions,
                          rows_per_rank=(size + tp - 1) // tp,
                          logit_rows=ids[-1:], dense_cu_seqlens=cu if dense else None,
                          max_fresh_length=size if dense else None)
        torch.cuda.current_stream(self.device).synchronize()
        self._prefill_prewarmed = True

    def arm_late_compile_guard(self):
        graphs = self.engine_config.Basic_Config.enable_cuda_graphs
        decode = self._instances.get("decode")
        has_verify = decode is not None and decode[1].has_captured_verify_graphs
        if self._decode_state is None or (graphs and self.graphs.manager is None and not has_verify):
            raise RuntimeError("Flash decode has not been prewarmed before readiness")
        if not self._prefill_prewarmed:
            raise RuntimeError("Flash prefill has not been prewarmed before readiness")
        self._sealed = True

    def on_decode_step_metadata(self, cache_seqlens, index_topk):
        from batchgen.models.wrappers.attention import AttnWrapperBase
        ps = AttnWrapperBase.current_phase_state()
        sids = list(ps.cur_batch)
        if not self._admission_pending and len(sids) == len(self.model.bound) and all(
            sid in self.model.bound for sid in sids
        ):
            return
        # Admission or a page-boundary batch change (retired completed rows
        # and/or newly integrated async-loaded rows). No host readback runs on
        # steady-state decode steps.
        self.model.retire_decode_rows(sids)
        if any(sid not in self.model.bound for sid in sids):
            self.model.restore_decode_rows(sids, ps.position_ids.reshape(-1).cpu().tolist())
        self._admission_pending = False

    def on_decode_round_cleanup(self):
        if self._active is not None and self._active.phase == "decode":
            self.model.finish_phase()

    def release_class_level_buffers(self):
        if not self._instances and self.host_pages is not None:
            self.host_pages.close()
