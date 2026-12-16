# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                            #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
#  you may not use this file except in compliance with the license.             #
#                                                                               #
#  you may obtain a copy of the license at                                      #
#                                                                               #
#                  http://www.apache.org/licenses/license-2.0                   #
#                                                                               #
#  unless required by applicable law or agreed to in writing, software          #
#  distributed under the license is distributed on an "as is" basis,            #
#  without warranties or conditions of any kind, either express or implied.     #
#  see the license for the specific language governing permissions and          #
#  limitations under the license.                                               #
# ---------------------------------------------------------------------------- #

"""Parallel Strategy Manager for GPT-OSS-120B.

Handles model skeleton creation, weight loading, and execution strategy.
Optimized for single H20 GPU with MXFP4 quantization.
"""

import gc
import logging
import operator
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist

from .model import GptOss
from .wrappers import GptOssExpertWrapper, GptOssAttnWrapper, log_gpu_memory

from batchgen.models.skeleton_sharing import share_state_dict_on_device

from batchgen.models.wrappers import phase_state


from batchgen.contracts.phase_lifecycle import (
    AdmitContext,
    ExitMode,
    PhaseEnterContext,
    PhaseKey,
)
from batchgen.contracts.parallel_declaration import replicated_prefill_world_ep_decode


class StartupDecodeProbeError(RuntimeError):
    """The startup decode probe cannot honor its cap-width contract."""


@dataclass(frozen=True)
class StartupDecodeProbePlan:
    """The bounded synthetic decode shape used by the startup probe."""

    batch_size: int
    past_tokens: int = 1


def plan_startup_decode_probe(
    padding_bsz: int, configured_cap: int
) -> StartupDecodeProbePlan:
    """Validate and describe one cap-width synthetic decode step."""
    try:
        if isinstance(padding_bsz, bool) or isinstance(configured_cap, bool):
            raise TypeError("bool is not a batch-width integer")
        requested = operator.index(padding_bsz)
        cap = operator.index(configured_cap)
    except (TypeError, ValueError) as exc:
        raise StartupDecodeProbeError(
            "startup decode probe requires integer padding_bsz and configured cap"
        ) from exc
    if requested <= 0:
        raise StartupDecodeProbeError(
            f"startup decode probe requires padding_bsz > 0, got {requested}"
        )
    if cap <= 0:
        raise StartupDecodeProbeError(
            f"startup decode probe has no configured positive cap (got {cap})"
        )
    if requested > cap:
        raise StartupDecodeProbeError(
            "startup decode probe width exceeds configured decode cap: "
            f"padding_bsz={requested}, configured_cap={cap}"
        )
    return StartupDecodeProbePlan(batch_size=requested)


def uniform_expert_assignment(
    num_rows: int,
    num_experts: int,
    top_k: int,
    *,
    device=None,
) -> torch.Tensor:
    """Return a row-major, round-robin top-k assignment over all experts."""
    try:
        if any(isinstance(value, bool) for value in (num_rows, num_experts, top_k)):
            raise TypeError("bool is not an assignment dimension")
        rows = operator.index(num_rows)
        experts = operator.index(num_experts)
        k = operator.index(top_k)
    except (TypeError, ValueError) as exc:
        raise StartupDecodeProbeError(
            "uniform expert assignment requires integer dimensions"
        ) from exc
    if rows < 0 or experts <= 0 or k <= 0 or k > experts:
        raise StartupDecodeProbeError(
            "invalid uniform expert assignment shape: "
            f"rows={rows}, experts={experts}, top_k={k}"
        )
    row_starts = (torch.arange(rows, device=device, dtype=torch.long) * k) % experts
    offsets = torch.arange(k, device=device, dtype=torch.long)
    return (row_starts[:, None] + offsets[None, :]) % experts


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


# Every routed-expert tensor a resident decode expert carries, as
# (checkpoint tensor key, expert attribute). The packed weights and their
# scales are required; a bias is carried when the checkpoint has one.
_EXPERT_WEIGHT_ATTRS = (
    ("gate_proj.weight", "mxfp4_gate_packed"),
    ("gate_proj.weight_scales", "mxfp4_gate_scales"),
    ("up_proj.weight", "mxfp4_up_packed"),
    ("up_proj.weight_scales", "mxfp4_up_scales"),
    ("down_proj.weight", "mxfp4_down_packed"),
    ("down_proj.weight_scales", "mxfp4_down_scales"),
)
_EXPERT_BIAS_ATTRS = (
    ("gate_proj.bias", "mxfp4_gate_bias"),
    ("up_proj.bias", "mxfp4_up_bias"),
    ("down_proj.bias", "mxfp4_down_bias"),
)
# VmmArena.carve aligns every view's start to this many bytes.
_ARENA_CARVE_ALIGN_BYTES = 256


class GptOssParallelStrategyManager:
    """Manage parallel execution strategy for GPT-OSS-120B.

    For single H20 GPU deployment:
    - All 128 experts are local
    - No tensor parallelism
    - MXFP4 dequantization for expert weights
    - BF16 attention weights (not quantized)

    Phase instances follow the worker's reusable-instance lifecycle: when the
    worker asks for reuse (``reuse_phase_instances``) and this rank keeps
    every one of its routed experts resident, BOTH phase instances are built
    once and kept (both-or-neither, the same shape as the Kimi and GLM
    managers). The decode instance's routed experts live in a fixed-address
    VMM arena whose physical memory is released while prefill runs (SUSPEND)
    and refilled from the host copy at the same addresses on activation, so
    the captured decode graphs survive every phase switch. The kept prefill
    instance holds only the shared skeleton (one device copy aliased by both
    phase models; batchgen.models.skeleton_sharing) and its module tree: its
    replicated expert tensors and the pointer tables built from their
    addresses are released on every exit and rebuilt from the host store on
    the next activation, exactly as the per-phase rebuild did.
    """

    # The layouts this family implements (batchgen.contracts.parallel_declaration); a
    # resolved layout outside this table is refused at start-up by name.
    SUPPORTED_LAYOUTS = replicated_prefill_world_ep_decode(
        prefill_moe=("streamed", "resident"),
    )

    NUM_TOTAL_EXPERTS = 128

    def __init__(
        self,
        loaded_model_config,
        engine_config,
        model_config,
        core_engine,
        skeleton_state_dict,
        local_rank: int,
        global_rank: int,
        world_size: int,
        *,
        max_draft_k: int = 0,
    ):
        from .planner import gpt_oss_verify_token_capacity
        gpt_oss_verify_token_capacity(1, max_draft_k)
        self.max_draft_k = max_draft_k
        self.loaded_model_config = loaded_model_config
        self.engine_config = engine_config
        self.model_config = model_config
        self.core_engine = core_engine
        self.skeleton_state_dict = skeleton_state_dict
        self.weight_copy_task = {}

        self.local_rank = local_rank
        self.global_rank = global_rank
        self.world_size = world_size
        self.rank = global_rank

        # EP (Expert Parallelism) state variables
        self.local_routed_experts = []
        self.host_routed_experts = []
        self.experts_per_rank = None
        self.routed_expert_gpu_start_idx = None
        self.routed_expert_gpu_end_idx = None
        self.routed_expert_host_start_idx = None
        self.routed_expert_host_end_idx = None
        self.enable_ep_offloading = False
        self.num_local_expert_per_layer = None

        # Communication handler for EP (set during configure_decoding)
        self.comm = None
        self.padding_bsz = None

        # Worker phase-instance reuse protocol (default lifecycle). The worker
        # sets ``reuse_phase_instances``; ``_instances_are_reused`` decides
        # whether this rank honours it. A kept decode instance owns no expert
        # memory of its own: its routed experts are views into the arena,
        # which with its carved rows and host copy pairs lives for the process.
        # A kept prefill instance owns none either while suspended: its
        # expert tensors are released on exit and rebuilt on activation.
        self.reuse_phase_instances = False
        self.prefill_instance = None
        self.decode_instance = None
        self._expert_arena = None
        self._expert_rows = {}
        self._expert_copy_pairs = []
        # Skeleton entries both phase models bind, uploaded to the device
        # once (share_state_dict_on_device) so every build aliases one copy.
        self._skeleton_uploaded_keys = set()

    # ------------------------------------------------------------------ #
    #  Phase-instance reuse protocol                                     #
    # ------------------------------------------------------------------ #

    @property
    def persistent_phase_instances(self):
        """Always False: ``--persistent-phase-instances`` is not supported.

        That flag keeps the prefill instance too, and a GPT-OSS prefill
        instance holds every routed expert resident on every rank. The
        worker's flag gate admits any manager with ``activate_decoding`` and
        then writes True here, so the refusal lives in the setter to fail at
        startup instead of at the first phase switch.
        """
        return False

    @persistent_phase_instances.setter
    def persistent_phase_instances(self, value):
        if value:
            raise RuntimeError(
                "GPT-OSS does not support --persistent-phase-instances; it "
                "uses the default phase-instance reuse lifecycle"
            )

    @property
    def _instances_are_reused(self) -> bool:
        """True when this rank keeps BOTH instances across phase switches.

        The worker's request is honoured only when every local routed expert
        is resident in the checkpoint's MXFP4 layout: that is what lets the
        decode experts live in the arena as fixed-address rows refilled by a
        plain host-to-device copy, and the prefill experts be rebuilt from
        the same host store on every activation. A rank that streams part of
        its experts, or that pre-dequantizes them to BF16 (resident bytes no
        longer the host bytes), keeps both instance slots None, which is how
        the worker learns to rebuild each phase on every switch exactly as
        before.
        """
        return bool(
            self.reuse_phase_instances
            and self._local_routed_experts_fully_resident()
            and not getattr(self.model_config, "pre_dequantize_weights", False)
        )

    def parallel_declaration(self, decode_graph_state=None):
        """GPT-OSS's parallel layout (batchgen.contracts.parallel_declaration): the
        planner's (``planner.gpt_oss_server_layout``), resolved before this
        manager was built from the same deployment constants
        ``configure_decoding`` assigns from."""
        from batchgen.models.openai.gpt_oss_120b.planner import gpt_oss_server_layout
        from batchgen.contracts.parallel_declaration import DecodeGraphDeclaration

        return gpt_oss_server_layout(
            self.engine_config, self.world_size, self.model_config.num_local_experts
        ).declaration(
            DecodeGraphDeclaration.off()
            if decode_graph_state is None
            else decode_graph_state
        )

    def _plan_local_expert_split(self) -> Tuple[bool, int, int]:
        """(EP offloading on, experts resident per layer, experts owned per layer).

        The rule lives with the planner, which resolves the server layout from
        it before this manager is built; it gives the same answer before and
        after ``configure_decoding`` assigns the ranges."""
        from batchgen.models.openai.gpt_oss_120b.planner import gpt_oss_local_expert_split

        return gpt_oss_local_expert_split(
            self.engine_config.EP_Config,
            self.world_size,
            self.model_config.num_local_experts,
            self.NUM_TOTAL_EXPERTS,
        )

    def _local_routed_experts_fully_resident(self) -> bool:
        """True when this rank keeps every one of its routed experts on GPU."""
        _, resident, owned = self._plan_local_expert_split()
        return resident == owned

    def _local_resident_expert_range(self) -> Tuple[int, int]:
        """[start, end) global expert indices this rank keeps resident."""
        _, resident, owned = self._plan_local_expert_split()
        start = self.global_rank * owned if self.world_size > 1 else 0
        return start, start + resident

    @property
    def decode_experts_resident(self) -> bool:
        """Whether the kept decode instance's routed experts are mapped."""
        return self._expert_arena is not None and self._expert_arena.is_mapped

    def activate_decoding(self):
        """Switch the kept decode instance in and refill its routed experts."""
        if self.decode_instance is None:
            raise RuntimeError(
                f"rank {self.rank}: activate_decoding needs a kept decode "
                "instance; a rank without one rebuilds through configure_decoding"
            )
        prep_start = time.perf_counter()
        # The prefill instance's cached blocks go back to the driver first:
        # the arena maps physical memory outside the caching allocator.
        torch.cuda.empty_cache()
        self.loaded_model_config.phase = "decode"
        self.model, self.weight_copy_task = self.decode_instance
        start = time.perf_counter()
        self._expert_arena.map()
        mapped = time.perf_counter()
        self.refill_local_routed_experts()
        done = time.perf_counter()
        nbytes = sum(dst.nbytes for dst, _ in self._expert_copy_pairs)
        logging.info(
            "[PERSISTENT_PHASE] rank=%d prep=%.3fs map=%.3fs refill=%.3fs %.1f GB/s",
            self.rank,
            start - prep_start,
            mapped - start,
            done - mapped,
            nbytes / max(done - mapped, 1e-9) / 1e9,
        )
        return self.model, self.weight_copy_task

    # Every field _bind_prefill_expert_tensors sets on a GptOssMoEPrefill
    # layer: the MXFP4 lists, the stacked biases, the WGMMA pointer arrays
    # built from their data_ptr()s, the keep-alive references, and the
    # forward-allocated dequant buffer.
    _PREFILL_EXPERT_FIELDS = (
        "gate_weights", "gate_scales", "up_weights", "up_scales",
        "down_weights", "down_scales",
        "gate_biases", "up_biases", "down_biases",
        "gate_ptrs", "gate_scale_ptrs", "up_ptrs", "up_scale_ptrs",
        "down_ptrs", "down_scale_ptrs",
        "gate_weight_ref", "gate_scale_ref",
        "down_weight_ref", "down_scale_ref",
        "_persistent_gate_weights", "_persistent_gate_scales",
        "_persistent_up_weights", "_persistent_up_scales",
        "_persistent_down_weights", "_persistent_down_scales",
        "gate_bias_ptrs", "up_bias_ptrs", "down_bias_ptrs",
        "_persistent_gate_biases", "_persistent_up_biases",
        "_persistent_down_biases",
        "_bf16_buffer", "_buffer_shape",
    )

    def activate_prefill(self):
        """Switch the kept prefill instance in and rebuild its expert weights.

        The suspended instance held only the shared skeleton (one device
        copy aliased by both phase models) and its module tree; its
        replicated MXFP4 expert tensors and the pointer tables built from
        their addresses were released at the exit
        (``_release_prefill_expert_weights``). Rebuilding them here is
        host-to-device copies and pointer-tensor construction only — no
        kernel compile, no autotune, no CUDA-graph capture (prefill
        captures none) — so a kept instance activates after readiness
        without violating the warm-up-only compile rule.
        """
        if self.prefill_instance is None:
            raise RuntimeError(
                f"rank {self.rank}: activate_prefill needs a kept prefill "
                "instance; a rank without one rebuilds through "
                "configure_prefill"
            )
        prep_start = time.perf_counter()
        # The decode instance's transient blocks go back to the driver
        # first; its expert arena was already unmapped by the decode SUSPEND.
        torch.cuda.empty_cache()
        self.loaded_model_config.phase = "prefill"
        self.model, self.weight_copy_task = self.prefill_instance
        start = time.perf_counter()
        reloaded = self._reload_prefill_expert_weights()
        logging.info(
            "[PERSISTENT_PHASE] rank=%d prefill prep=%.3fs expert_reload=%.3fs"
            " (%.2f GiB)",
            self.rank,
            start - prep_start,
            time.perf_counter() - start,
            reloaded / (1024 ** 3),
        )
        return self.model, self.weight_copy_task

    def _prefill_moe_layers(self, model):
        """The ``GptOssMoEPrefill`` layers of ``model`` (none on a model the
        swap never reached, e.g. the offloading path that keeps no instance)."""
        from batchgen.models.openai.gpt_oss_120b.model import GptOssMoEPrefill

        if model is None:
            return
        for layer in model.model.layers:
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, GptOssMoEPrefill):
                yield mlp

    def _release_prefill_expert_weights(self) -> int:
        """Drop the prefill instance's replicated expert tensors.

        Everything ``_bind_prefill_expert_tensors`` set goes back to the
        allocator; the suspended instance then holds no expert tensor at
        all. The next activation rebuilds all of it from the host store at
        whatever addresses the allocator hands out — prefill has no
        captured graphs, so nothing bakes these addresses. Returns the
        primary weight/scale/bias bytes released. A no-op on a model whose
        layers were never swapped.
        """
        model = (
            self.prefill_instance[0]
            if self.prefill_instance is not None
            else self.model
        )
        released = 0
        for mlp in self._prefill_moe_layers(model):
            for field in ("gate_weights", "gate_scales", "up_weights",
                          "up_scales", "down_weights", "down_scales"):
                tensors = getattr(mlp, field, None) or ()
                released += sum(t.numel() * t.element_size() for t in tensors)
            for field in ("gate_biases", "up_biases", "down_biases"):
                stacked = getattr(mlp, field, None)
                if stacked is not None:
                    released += stacked.numel() * stacked.element_size()
            for field in self._PREFILL_EXPERT_FIELDS:
                setattr(mlp, field, None)
        return released

    def _reload_prefill_expert_weights(self) -> int:
        """Rebuild the kept prefill instance's expert tensors from the host.

        The same bytes ``configure_prefill`` loaded, read straight from
        Weights_Storage, bound through the one binding implementation
        (``_bind_prefill_expert_tensors``). Returns the bytes uploaded.
        """
        from batchgen.models.openai.gpt_oss_120b.model import GptOssMoEPrefill

        device = self.engine_config.Basic_Config.device_torch
        model = self.prefill_instance[0]
        total = 0
        for layer_idx, layer in enumerate(model.model.layers):
            mlp = getattr(layer, "mlp", None)
            if not isinstance(mlp, GptOssMoEPrefill):
                raise RuntimeError(
                    f"rank {self.rank}: layer {layer_idx} of the kept prefill "
                    "instance is not a GptOssMoEPrefill; the kept instance is "
                    "published only after the prefill MoE swap"
                )
            if mlp.gate_weights is not None:
                continue  # still bound (nothing was released)
            per_expert = []
            for expert_idx in range(self.model_config.num_local_experts):
                tensors = self.core_engine.get_tensor(
                    f"routed_expert_{layer_idx}_{expert_idx}"
                )
                entry = {
                    "gate_weight": tensors["gate_proj.weight"].to(device).contiguous(),
                    "gate_scale": tensors["gate_proj.weight_scales"].to(device).contiguous(),
                    "up_weight": tensors["up_proj.weight"].to(device).contiguous(),
                    "up_scale": tensors["up_proj.weight_scales"].to(device).contiguous(),
                    "down_weight": tensors["down_proj.weight"].to(device).contiguous(),
                    "down_scale": tensors["down_proj.weight_scales"].to(device).contiguous(),
                }
                if "gate_proj.bias" in tensors:
                    entry["gate_bias"] = tensors["gate_proj.bias"].to(device).contiguous()
                    entry["up_bias"] = tensors["up_proj.bias"].to(device).contiguous()
                    entry["down_bias"] = tensors["down_proj.bias"].to(device).contiguous()
                per_expert.append(entry)
            self._bind_prefill_expert_tensors(mlp, per_expert)
            total += sum(
                t.numel() * t.element_size()
                for e in per_expert
                for t in e.values()
            )
        return total

    def release_decode_routed_experts(self):
        """Return the decode routed experts' HBM; their addresses stay reserved."""
        torch.cuda.synchronize(self.engine_config.Basic_Config.device_torch)
        start = time.perf_counter()
        self._expert_arena.unmap()
        logging.info(
            "[PERSISTENT_PHASE] rank=%d unmap=%.3fs",
            self.rank,
            time.perf_counter() - start,
        )

    @staticmethod
    def _copy_expert_pairs(pairs):
        """H2D-copy every (arena row, host source) pair, then await once."""
        for dst, src in pairs:
            dst.copy_(src, non_blocking=True)
        torch.cuda.current_stream().synchronize()

    def refill_local_routed_experts(self):
        """H2D-copy every local routed expert into its fixed-address arena row."""
        self._copy_expert_pairs(self._expert_copy_pairs)

    def _make_expert_arena(self, nbytes: int):
        """Reserve one fixed-address virtual range for the local routed experts.

        Split out so the lifecycle can be exercised without a device: CUDA
        VMM is the only production implementation.
        """
        from batchgen.cuda_graph.vmm_arena import VmmArena

        # 512 MiB chunks keep the round-up waste under 0.5 GiB of HBM.
        return VmmArena(
            self.engine_config.Basic_Config.device_torch,
            nbytes,
            chunk_bytes=512 << 20,
        )

    def _carve_local_routed_expert_rows(self, carve):
        """Carve one fixed-address row per (layer, local expert, tensor).

        ``carve(shape, dtype) -> tensor`` supplies the rows. Returns the rows
        keyed by ``(layer_idx, expert_idx)`` and the (row, host source) pairs
        ``refill_local_routed_experts`` copies. The host sources are the
        address-stable Weights_Storage tensors, so the pairs stay valid for
        the life of the arena. Every expert must match the first expert's
        tensor set, shapes and dtypes, which is what the arena was sized for.
        """
        start, end = self._local_resident_expert_range()
        first = self.core_engine.get_tensor(f"routed_expert_0_{start}")
        attrs = [
            (key, attr)
            for key, attr in _EXPERT_WEIGHT_ATTRS + _EXPERT_BIAS_ATTRS
            if key in first
        ]
        missing = [key for key, _ in _EXPERT_WEIGHT_ATTRS if key not in first]
        if missing:
            raise RuntimeError(
                f"routed_expert_0_{start} has no {missing}; the resident decode "
                "experts need packed MXFP4 weights and scales"
            )
        rows = {}
        pairs = []
        for layer_idx in range(self.model_config.num_hidden_layers):
            for expert_idx in range(start, end):
                module_key = f"routed_expert_{layer_idx}_{expert_idx}"
                tensors = self.core_engine.get_tensor(module_key)
                extra = sorted(
                    key for key, _ in _EXPERT_BIAS_ATTRS
                    if (key in tensors) != (key in first)
                )
                if extra:
                    raise RuntimeError(
                        f"{module_key}: bias set differs from routed_expert_0_"
                        f"{start} on {extra}"
                    )
                expert_rows = {}
                for key, attr in attrs:
                    src = tensors[key]
                    ref = first[key]
                    if src.shape != ref.shape or src.dtype != ref.dtype:
                        raise RuntimeError(
                            f"{module_key}.{key}: host {tuple(src.shape)}/"
                            f"{src.dtype} does not match the arena row "
                            f"{tuple(ref.shape)}/{ref.dtype}"
                        )
                    row = carve(tuple(src.shape), src.dtype)
                    expert_rows[attr] = row
                    pairs.append((row, src))
                rows[(layer_idx, expert_idx)] = expert_rows
        return rows, pairs

    def _expert_arena_bytes(self) -> int:
        """Bytes the local routed experts' rows take, carve alignment included."""
        start, end = self._local_resident_expert_range()
        first = self.core_engine.get_tensor(f"routed_expert_0_{start}")
        per_expert = sum(
            _round_up(
                first[key].numel() * first[key].element_size(),
                _ARENA_CARVE_ALIGN_BYTES,
            )
            for key, _ in _EXPERT_WEIGHT_ATTRS + _EXPERT_BIAS_ATTRS
            if key in first
        )
        return per_expert * (end - start) * self.model_config.num_hidden_layers

    def _load_local_routed_experts_into_arena(self):
        """Load this rank's routed experts into fixed-address arena rows.

        A kept decode instance replays its CUDA graphs across prefill phases,
        so the expert tensors its MoE pointer tables reference must never
        move. They live in one VmmArena, created and carved on the first
        decode build; every later build (after a RETIRE) maps the same range
        again and binds the same rows, so the addresses never change for the
        life of the process.
        """
        if self._expert_arena is None:
            self._expert_arena = self._make_expert_arena(self._expert_arena_bytes())
            self._expert_arena.map()
            self._expert_rows, self._expert_copy_pairs = (
                self._carve_local_routed_expert_rows(self._expert_arena.carve)
            )
        elif self._expert_arena.is_mapped:
            raise RuntimeError(
                f"rank {self.rank}: decode build found the routed-expert arena "
                "still mapped; a retired decode instance must release it"
            )
        else:
            self._expert_arena.map()
        self.refill_local_routed_experts()
        for (layer_idx, expert_idx), expert_rows in self._expert_rows.items():
            expert = self.model.model.layers[layer_idx].mlp.experts[expert_idx]
            for attr, row in expert_rows.items():
                setattr(expert, attr, row)
        logging.info(
            "Loaded MXFP4 expert weights for %d local experts into the "
            "fixed-address arena (rank %d, %.2f GiB)",
            len(self._expert_rows),
            self.rank,
            sum(dst.nbytes for dst, _ in self._expert_copy_pairs) / (1024 ** 3),
        )

    def configure_prefill(self) -> Tuple:
        """Configure model skeleton for prefill phase.

        Returns:
            Tuple of (model, weight_copy_task)
        """
        start_time = time.perf_counter()
        timings = {}

        log_gpu_memory("configure_prefill: START")

        # CRITICAL: Delete previous model to free GPU memory
        # This is essential for decode→prefill transitions (Bug Fix 7)
        if getattr(self, 'model', None) is not None:
            logging.info("Deleting previous model to free GPU memory...")
            self.model = None
            gc.collect()
            torch.cuda.empty_cache()
            log_gpu_memory("configure_prefill: After deleting previous model")

        # Step 1: Set phase
        self.loaded_model_config.phase = "prefill"

        # Step 2: Initialize model
        step_start = time.perf_counter()
        self.model = GptOss(self.loaded_model_config)
        timings["model_init"] = time.perf_counter() - step_start

        # Step 3: Initialize data structures
        self.state_dict_name_map = {}
        self.weight_copy_task = {}
        self.weight_copy_task["attn"] = []
        self.weight_copy_task["routed_expert"] = []

        # Step 4: Build weight copy task mappings
        step_start = time.perf_counter()

        # Check if experts need offloading (require dynamic buffer loading)
        # When enable_offloading=False, experts are persistent (stored on GPU)
        experts_need_offloading = self.engine_config.EP_Config.enable_offloading

        for layer_idx in range(self.model_config.num_hidden_layers):
            # Attention parameters (BF16, not quantized)
            for name, _ in self.model.model.layers[layer_idx].self_attn.named_parameters():
                tensor_full_name = f"model.layers.{layer_idx}.self_attn.{name}"
                self.state_dict_name_map[tensor_full_name] = {
                    "module_key": f"attn_{layer_idx}",
                    "tensor_key": name,
                }
            self.weight_copy_task["attn"].append(f"attn_{layer_idx}")

            # Routed experts (MXFP4 quantized) — use known param names directly
            # instead of named_parameters() to avoid iterating nn.Module objects
            _expert_param_names = [
                "gate_proj.weight", "gate_proj.bias",
                "up_proj.weight", "up_proj.bias",
                "down_proj.weight", "down_proj.bias",
            ]
            for expert_idx in range(self.model_config.num_local_experts):
                module_key = f"routed_expert_{layer_idx}_{expert_idx}"
                for name in _expert_param_names:
                    tensor_full_name = (
                        f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.{name}"
                    )
                    self.state_dict_name_map[tensor_full_name] = {
                        "module_key": module_key,
                        "tensor_key": name,
                    }
                # Only add to weight_copy_task if offloading is enabled
                # When not offloading, experts are persistent (MXFP4 stored on GPU)
                if experts_need_offloading:
                    self.weight_copy_task["routed_expert"].append(module_key)

        timings["mapping_build"] = time.perf_counter() - step_start

        # Step 5: Load model skeleton and configure modules
        step_start = time.perf_counter()
        self._load_model_skeleton()
        timings["skeleton_load"] = time.perf_counter() - step_start
        log_gpu_memory("configure_prefill: After skeleton load")

        step_start = time.perf_counter()
        self._config_attn_module()
        timings["attn_config"] = time.perf_counter() - step_start
        log_gpu_memory("configure_prefill: After attention config")

        # Step 5.5: Load expert MXFP4 weights if persistent (offloading disabled)
        # Must be called before _config_expert_module() so model attrs exist for registration
        if not experts_need_offloading:
            step_start = time.perf_counter()
            self._load_expert_module()
            timings["expert_load"] = time.perf_counter() - step_start
            log_gpu_memory("configure_prefill: After expert module load")

        step_start = time.perf_counter()
        self._config_expert_module()
        timings["expert_config"] = time.perf_counter() - step_start
        log_gpu_memory("configure_prefill: After expert config")

        # Step 6: Swap to prefill MoE for CuTe dequant + torch.matmul (only when persistent)
        if not experts_need_offloading:
            step_start = time.perf_counter()
            self._swap_to_prefill_moe()
            timings["prefill_moe_swap"] = time.perf_counter() - step_start
            log_gpu_memory("configure_prefill: After prefill MoE swap")

        step_start = time.perf_counter()
        self._config_lm_head_hook()
        timings["lm_head_config"] = time.perf_counter() - step_start

        self.model.eval()
        self.model.to(self.engine_config.Basic_Config.device_torch)

        total_time = time.perf_counter() - start_time
        logging.info(f"Model configuration complete in {total_time:.2f}s")
        logging.info(f"Timings: {timings}")
        log_gpu_memory("configure_prefill: END")

        if self._instances_are_reused:
            self.prefill_instance = (self.model, self.weight_copy_task)
        return self.model, self.weight_copy_task

    def _load_model_skeleton(self):
        """Load skeleton weights (embeddings, layer norms, router, lm_head).

        Skeleton weights are parameters NOT in state_dict_name_map. Parameters in
        state_dict_name_map (attention, experts) are loaded dynamically via wrappers.

        Note: Due to config_torch_module_initializer() in BatchGen, model parameters
        are created with placeholder shape [1] to save memory. We use direct assignment
        (param.data = tensor) instead of copy_() to load the actual weights.
        """
        logging.info("Loading model skeleton...")

        # Debug: Print skeleton_state_dict keys for verification
        skeleton_keys = list(self.skeleton_state_dict.keys()) if self.skeleton_state_dict else []
        logging.info(f"Skeleton state_dict has {len(skeleton_keys)} keys")

        loaded_count = 0
        missing_count = 0
        skipped_module_weights = 0

        # One device copy for both phase instances: upload the entries this
        # model binds to the device ONCE (share_state_dict_on_device, the
        # same core GLM-5's share_skeleton_on_device uses); every later
        # build's ``.to(device)`` then aliases the uploaded tensor, so the
        # kept prefill and decode models share one skeleton instead of
        # holding one each.
        device = self.engine_config.Basic_Config.device_torch
        bind_keys = {
            name
            for name, _ in self.model.named_parameters()
            if "experts" not in name
            and name not in self.state_dict_name_map
            and name in self.skeleton_state_dict
        }
        missing_upload = bind_keys - self._skeleton_uploaded_keys
        if missing_upload:
            self.skeleton_state_dict, uploaded, _ = share_state_dict_on_device(
                self.skeleton_state_dict, missing_upload, device
            )
            self._skeleton_uploaded_keys |= set(uploaded)
            logging.info(
                "[SKELETON] shared %d entries on device (%.3f GiB); both "
                "phase instances alias this one copy",
                len(uploaded),
                sum(uploaded.values()) / (1024 ** 3),
            )

        # Load only skeleton weights (NOT in state_dict_name_map)
        # Weights in state_dict_name_map are loaded dynamically via wrappers
        for name, param in self.model.named_parameters():
            if "experts" in name:
                continue  # Skip expert weights (loaded separately with MXFP4)

            # Skip weights that will be loaded via module_weights (in state_dict_name_map)
            if name in self.state_dict_name_map:
                skipped_module_weights += 1
                continue

            if name in self.skeleton_state_dict:
                skeleton_tensor = self.skeleton_state_dict[name]
                # Use direct assignment instead of copy_() because model params
                # are created with placeholder shape [1] due to memory optimization
                # in config_torch_module_initializer(). Binding to the shared
                # device tensor (not ``.to(param.device)``) keeps every phase
                # model aliasing the one uploaded copy.
                param.data = skeleton_tensor.to(device)
                loaded_count += 1
                logging.debug(f"Loaded skeleton weight: {name} shape={skeleton_tensor.shape}")
            else:
                logging.warning(f"Missing skeleton weight: {name}")
                missing_count += 1

        logging.info(f"Model skeleton loaded: {loaded_count} weights loaded, {missing_count} missing, {skipped_module_weights} skipped (will load via wrappers)")

    def _load_attn_module(self):
        """Load attention weights from core_engine for decode phase.

        Called when attention is persistent (decode mode).
        Loads weights directly to module parameters.

        Following DeepSeek pattern where attention weights are pre-loaded
        for decode phase instead of being fetched on-demand.
        """
        logging.info("Loading attention module weights...")
        device = self.engine_config.Basic_Config.device_torch

        for layer_idx in range(self.model_config.num_hidden_layers):
            attn_module = self.model.model.layers[layer_idx].self_attn
            module_key = f"attn_{layer_idx}"

            # Get weights from core_engine
            tensors = self.core_engine.get_tensor(module_key)



            # Load projection weights (packed QKV + O)
            if "qkv_proj.weight" in tensors:
                attn_module.qkv_proj.weight.data = tensors["qkv_proj.weight"].to(device)
            if "o_proj.weight" in tensors:
                attn_module.o_proj.weight.data = tensors["o_proj.weight"].to(device)

            # Load biases if present
            if "qkv_proj.bias" in tensors:
                attn_module.qkv_proj.bias.data = tensors["qkv_proj.bias"].to(device)
            if "o_proj.bias" in tensors:
                attn_module.o_proj.bias.data = tensors["o_proj.bias"].to(device)

            # Load sink tokens
            if "sinks" in tensors:
                attn_module.sinks.data = tensors["sinks"].to(device)

            logging.debug(f"Loaded attention weights for layer {layer_idx}")

        logging.info(f"Loaded attention weights for {self.model_config.num_hidden_layers} layers")

    def _load_expert_module(self):
        """Load MXFP4 expert weights to model for decode phase.

        Following DeepSeek pattern: load weights to model attributes ONCE,
        then wrapper caches pointers for fast access during forward.

        For MXFP4 format, we store packed weights and scales as module attributes
        (can't use .weight.data directly since MXFP4 is packed format).
        """
        logging.info("Loading MXFP4 expert module weights...")
        device = self.engine_config.Basic_Config.device_torch

        for layer_idx in range(self.model_config.num_hidden_layers):
            for expert_idx in range(self.model_config.num_local_experts):
                module_key = f"routed_expert_{layer_idx}_{expert_idx}"

                # Get MXFP4 weights from Weights_Storage
                tensors = self.core_engine.get_tensor(module_key)

                expert = self.model.model.layers[layer_idx].mlp.experts[expert_idx]

                # Store MXFP4 packed weights as module attributes
                expert.mxfp4_gate_packed = tensors["gate_proj.weight"].to(device)
                expert.mxfp4_gate_scales = tensors["gate_proj.weight_scales"].to(device)
                expert.mxfp4_up_packed = tensors["up_proj.weight"].to(device)
                expert.mxfp4_up_scales = tensors["up_proj.weight_scales"].to(device)
                expert.mxfp4_down_packed = tensors["down_proj.weight"].to(device)
                expert.mxfp4_down_scales = tensors["down_proj.weight_scales"].to(device)

                # Handle biases if present
                if "gate_proj.bias" in tensors:
                    expert.mxfp4_gate_bias = tensors["gate_proj.bias"].to(device)
                if "up_proj.bias" in tensors:
                    expert.mxfp4_up_bias = tensors["up_proj.bias"].to(device)
                if "down_proj.bias" in tensors:
                    expert.mxfp4_down_bias = tensors["down_proj.bias"].to(device)

        # Sync to ensure all H2D transfers complete
        torch.cuda.synchronize()

        total_experts = self.model_config.num_hidden_layers * self.model_config.num_local_experts
        logging.info(f"Loaded MXFP4 expert weights for all {total_experts} experts")

    def _load_expert_module_ep(self):
        """Load MXFP4 expert weights for EP mode (local experts only).

        Following DeepSeek pattern: only load experts owned by this rank.
        Expert range: [routed_expert_gpu_start_idx, routed_expert_gpu_end_idx)

        For MXFP4 format, we store packed weights and scales as module attributes.
        """
        logging.info(
            f"Loading MXFP4 expert module weights for EP mode. "
            f"Rank {self.rank}: experts [{self.routed_expert_gpu_start_idx}, {self.routed_expert_gpu_end_idx})"
        )
        device = self.engine_config.Basic_Config.device_torch
        loaded_count = 0

        for layer_idx in range(self.model_config.num_hidden_layers):
            # Only load GPU-resident experts for this rank
            for expert_idx in range(self.routed_expert_gpu_start_idx, self.routed_expert_gpu_end_idx):
                module_key = f"routed_expert_{layer_idx}_{expert_idx}"

                # Get MXFP4 weights from Weights_Storage
                tensors = self.core_engine.get_tensor(module_key)

                expert = self.model.model.layers[layer_idx].mlp.experts[expert_idx]

                # Store MXFP4 packed weights as module attributes
                expert.mxfp4_gate_packed = tensors["gate_proj.weight"].to(device)
                expert.mxfp4_gate_scales = tensors["gate_proj.weight_scales"].to(device)
                expert.mxfp4_up_packed = tensors["up_proj.weight"].to(device)
                expert.mxfp4_up_scales = tensors["up_proj.weight_scales"].to(device)
                expert.mxfp4_down_packed = tensors["down_proj.weight"].to(device)
                expert.mxfp4_down_scales = tensors["down_proj.weight_scales"].to(device)

                # Handle biases if present
                if "gate_proj.bias" in tensors:
                    expert.mxfp4_gate_bias = tensors["gate_proj.bias"].to(device)
                if "up_proj.bias" in tensors:
                    expert.mxfp4_up_bias = tensors["up_proj.bias"].to(device)
                if "down_proj.bias" in tensors:
                    expert.mxfp4_down_bias = tensors["down_proj.bias"].to(device)

                loaded_count += 1

        # Sync to ensure all H2D transfers complete
        torch.cuda.synchronize()

        logging.info(
            f"Loaded MXFP4 expert weights for {loaded_count} local experts "
            f"(EP mode, rank {self.rank})"
        )

    def _config_attn_module(self):
        """Configure attention modules with BatchGen wrappers.

        Following DeepSeek pattern:
        - persistent = module_key NOT IN weight_copy_task
        - In prefill: all modules in weight_copy_task → persistent=False → load from buffer
        - In decode: empty weight_copy_task → persistent=True → pre-loaded on GPU
        """
        logging.info("Configuring attention modules...")

        persistent_count = 0
        dynamic_count = 0

        for layer_idx in range(self.model_config.num_hidden_layers):
            attn = self.model.model.layers[layer_idx].self_attn
            module_key = f"attn_{layer_idx}"

            # persistent = NOT IN weight_copy_task (following DeepSeek pattern)
            persistent = module_key not in self.weight_copy_task.get("attn", [])

            if persistent:
                persistent_count += 1
            else:
                dynamic_count += 1

            # Wrap attention for BatchGen execution
            # GptOssAttnWrapper handles GQA and alternating sliding/full attention
            wrapped_attn = GptOssAttnWrapper(
                module=attn,
                layer_idx=layer_idx,
                core_engine=self.core_engine,
                engine_config=self.engine_config,
                model_config=self.model_config,
                persistent=persistent,  # Pass calculated persistent
            )
            self.model.model.layers[layer_idx].self_attn = wrapped_attn

        logging.info(
            f"Configured {self.model_config.num_hidden_layers} attention modules "
            f"({persistent_count} persistent, {dynamic_count} dynamic)"
        )

    def _config_expert_module(self):
        """Configure expert modules with MXFP4 dequantization."""
        logging.info("Configuring expert modules...")

        persistent_count = 0
        dynamic_count = 0

        # Determine expert range based on EP mode
        # EP mode only active when ranges are computed (decode phase)
        ep_enabled = self.world_size > 1 and self.routed_expert_gpu_start_idx is not None
        if ep_enabled:
            # EP mode: only configure this rank's experts. Its host-resident
            # ones stream through the weight ring, so they need a wrapper too.
            expert_start = self.routed_expert_gpu_start_idx
            expert_end = self.routed_expert_host_end_idx
        else:
            # Single GPU: configure all experts
            expert_start = 0
            expert_end = self.model_config.num_local_experts

        for layer_idx in range(self.model_config.num_hidden_layers):
            for expert_idx in range(expert_start, expert_end):
                expert = self.model.model.layers[layer_idx].mlp.experts[expert_idx]
                module_key = f"routed_expert_{layer_idx}_{expert_idx}"

                # Determine persistence: True if NOT in weight_copy_task (like DeepSeek)
                # When persistent, MXFP4 weights are stored on GPU; no buffer needed
                persistent = module_key not in self.weight_copy_task.get("routed_expert", [])

                # Wrap expert for BatchGen execution with MXFP4 support
                # GptOssExpertWrapper handles MXFP4 dequantization internally
                wrapped_expert = GptOssExpertWrapper(
                    module=expert,
                    layer_idx=layer_idx,
                    expert_idx=expert_idx,
                    core_engine=self.core_engine,
                    engine_config=self.engine_config,
                    model_config=self.model_config,
                    persistent=persistent,
                )

                # Register MXFP4 weight pointers for persistent experts
                # (Weights already loaded to model attrs by _load_expert_module())
                if persistent:
                    wrapped_expert._register_mxfp4_weights()
                    persistent_count += 1
                else:
                    dynamic_count += 1

                self.model.model.layers[layer_idx].mlp.experts[expert_idx] = wrapped_expert

        total_experts = self.model_config.num_hidden_layers * (expert_end - expert_start)
        logging.info(
            f"Configured {total_experts} expert modules "
            f"({persistent_count} persistent, {dynamic_count} dynamic)"
        )

    def _config_lm_head_hook(self):
        """Configure LM head for output processing."""
        logging.info("Configuring LM head...")
        # LM head is in BF16, no special handling needed for MXFP4

    def _clear_expert_stored_weights(self):
        """Clear stored MXFP4 weights from all expert wrappers.

        Call this before reconfiguring experts to free GPU memory.
        Prevents OOM during phase transitions (prefill -> decode).
        """
        log_gpu_memory("Before clearing expert weights")

        cleared_count = 0
        for layer_idx in range(self.model_config.num_hidden_layers):
            for expert_idx in range(self.model_config.num_local_experts):
                wrapper = self.model.model.layers[layer_idx].mlp.experts[expert_idx]
                if hasattr(wrapper, '_clear_stored_mxfp4_weights'):
                    wrapper._clear_stored_mxfp4_weights()
                    cleared_count += 1

        # Force garbage collection and CUDA cache cleanup
        gc.collect()
        torch.cuda.empty_cache()

        log_gpu_memory(f"After clearing {cleared_count} expert weights")

    def _setup_decode_moe(self, ep_enabled: bool, weight_format: str):
        """Set up unified GptOssMoEDecode for all layers.

        Creates GptOssMoEDecode per layer, configures persistent/non-persistent
        expert lists, and sets up grouped kernel pointer arrays.

        Args:
            ep_enabled: Whether Expert Parallelism is active (world_size > 1)
            weight_format: "mxfp4" or "bf16"
        """
        from .model import GptOssMoEDecode, _HAS_WGMMA_GROUPED
        from batchgen.ops.moe.mxfp4_grouped_gemm import setup_expert_weight_pointers

        device = self.engine_config.Basic_Config.device_torch

        if ep_enabled:
            expert_start = self.routed_expert_gpu_start_idx
            num_persistent = self.num_local_expert_per_layer
            num_total_per_rank = self.experts_per_rank
            # Non-persistent = host-resident experts on this rank
            persistent_indices = list(range(expert_start, expert_start + num_persistent))
            non_persistent_indices = list(range(
                expert_start + num_persistent,
                expert_start + num_total_per_rank
            ))
        else:
            expert_start = 0
            num_persistent = self.model_config.num_local_experts
            persistent_indices = list(range(num_persistent))
            non_persistent_indices = []

        for layer_idx in range(self.model_config.num_hidden_layers):
            old_moe = self.model.model.layers[layer_idx].mlp

            decode_moe = GptOssMoEDecode(
                self.loaded_model_config,
                ep_enabled=ep_enabled,
                comm=self.comm,
            )
            decode_moe.router = old_moe.router
            decode_moe.total_experts = 128 if ep_enabled else self.model_config.num_local_experts
            decode_moe.expert_start = expert_start
            decode_moe.num_local_experts = num_persistent + len(non_persistent_indices)
            decode_moe.persistent_expert_indices = persistent_indices
            decode_moe.non_persistent_expert_indices = non_persistent_indices
            decode_moe.weight_format = weight_format

            # Transfer expert wrappers (for non-persistent single-expert forward).
            # A non-persistent expert has no GPU copy: its wrapper leases it
            # from the weight ring.
            for idx in non_persistent_indices:
                expert = old_moe.experts[idx]
                if not isinstance(expert, GptOssExpertWrapper) or expert.persistent:
                    raise RuntimeError(
                        f"Rank {self.rank}: layer {layer_idx} expert {idx} is "
                        "offloaded but has no streamed GptOssExpertWrapper"
                    )
                decode_moe.experts[idx] = expert

            # Set up grouped kernel pointer arrays for persistent experts
            if num_persistent > 0 and weight_format == "mxfp4" and _HAS_WGMMA_GROUPED:
                gate_weights, gate_scales = [], []
                up_weights, up_scales = [], []
                down_weights, down_scales = [], []
                gate_biases, up_biases, down_biases = [], [], []
                has_biases = False

                for idx in persistent_indices:
                    wrapper = old_moe.experts[idx]
                    gate_weights.append(wrapper.mxfp4_gate_packed.contiguous())
                    gate_scales.append(wrapper.mxfp4_gate_scales.contiguous())
                    up_weights.append(wrapper.mxfp4_up_packed.contiguous())
                    up_scales.append(wrapper.mxfp4_up_scales.contiguous())
                    down_weights.append(wrapper.mxfp4_down_packed.contiguous())
                    down_scales.append(wrapper.mxfp4_down_scales.contiguous())

                    gb = getattr(wrapper, 'mxfp4_gate_bias', None)
                    if gb is not None:
                        has_biases = True
                        gate_biases.append(gb.contiguous())
                        up_biases.append(getattr(wrapper, 'mxfp4_up_bias').contiguous())
                        down_biases.append(getattr(wrapper, 'mxfp4_down_bias').contiguous())

                decode_moe.gate_ptrs, decode_moe.gate_scale_ptrs = setup_expert_weight_pointers(
                    gate_weights, gate_scales)
                decode_moe.up_ptrs, decode_moe.up_scale_ptrs = setup_expert_weight_pointers(
                    up_weights, up_scales)
                decode_moe.down_ptrs, decode_moe.down_scale_ptrs = setup_expert_weight_pointers(
                    down_weights, down_scales)

                decode_moe.gate_weight_ref = gate_weights[0]
                decode_moe.gate_scale_ref = gate_scales[0]
                decode_moe.down_weight_ref = down_weights[0]
                decode_moe.down_scale_ref = down_scales[0]

                # Keep references alive
                decode_moe._persistent_gate_weights = gate_weights
                decode_moe._persistent_gate_scales = gate_scales
                decode_moe._persistent_up_weights = up_weights
                decode_moe._persistent_up_scales = up_scales
                decode_moe._persistent_down_weights = down_weights
                decode_moe._persistent_down_scales = down_scales

                if has_biases:
                    decode_moe.gate_bias_ptrs = torch.tensor(
                        [b.data_ptr() for b in gate_biases], dtype=torch.int64, device=device)
                    decode_moe.up_bias_ptrs = torch.tensor(
                        [b.data_ptr() for b in up_biases], dtype=torch.int64, device=device)
                    decode_moe.down_bias_ptrs = torch.tensor(
                        [b.data_ptr() for b in down_biases], dtype=torch.int64, device=device)
                    decode_moe._persistent_gate_biases = gate_biases
                    decode_moe._persistent_up_biases = up_biases
                    decode_moe._persistent_down_biases = down_biases
            elif (
                num_persistent > 0
                and weight_format == "mxfp4"
                and not _HAS_WGMMA_GROUPED
                and torch.cuda.is_available()
                and torch.cuda.get_device_capability(device)[0] >= 10
            ):
                # Blackwell (SM10x): SM90 WGMMA MXFP4 is unavailable; dequantize
                # persistent local experts once via CuTe into stacked [E, K, N] BF16
                # tensors for zero-sync torch._grouped_mm decode.
                from batchgen.ops.moe.cute_mxfp4_dequant import mxfp4_dequant_single_expert_cute

                h_dim = self.model_config.hidden_size
                i_dim = self.model_config.intermediate_size
                gate_t = torch.empty((num_persistent, h_dim, i_dim), dtype=torch.bfloat16, device=device)
                up_t = torch.empty((num_persistent, h_dim, i_dim), dtype=torch.bfloat16, device=device)
                down_t = torch.empty((num_persistent, i_dim, h_dim), dtype=torch.bfloat16, device=device)
                tmp_ih = torch.empty((i_dim, h_dim), dtype=torch.bfloat16, device=device)
                tmp_hi = torch.empty((h_dim, i_dim), dtype=torch.bfloat16, device=device)
                gate_biases, up_biases, down_biases = [], [], []
                has_biases = False

                for local_idx, idx in enumerate(persistent_indices):
                    wrapper = old_moe.experts[idx]
                    mxfp4_dequant_single_expert_cute(
                        wrapper.mxfp4_gate_packed.contiguous(),
                        wrapper.mxfp4_gate_scales.T.contiguous(),
                        tmp_ih,
                    )
                    gate_t[local_idx].copy_(tmp_ih.T)
                    mxfp4_dequant_single_expert_cute(
                        wrapper.mxfp4_up_packed.contiguous(),
                        wrapper.mxfp4_up_scales.T.contiguous(),
                        tmp_ih,
                    )
                    up_t[local_idx].copy_(tmp_ih.T)
                    mxfp4_dequant_single_expert_cute(
                        wrapper.mxfp4_down_packed.contiguous(),
                        wrapper.mxfp4_down_scales.T.contiguous(),
                        tmp_hi,
                    )
                    down_t[local_idx].copy_(tmp_hi.T)
                    gb = getattr(wrapper, 'mxfp4_gate_bias', None)
                    if gb is not None:
                        has_biases = True
                        gate_biases.append(gb.to(device=device, dtype=torch.bfloat16).contiguous())
                        up_biases.append(wrapper.mxfp4_up_bias.to(device=device, dtype=torch.bfloat16).contiguous())
                        down_biases.append(wrapper.mxfp4_down_bias.to(device=device, dtype=torch.bfloat16).contiguous())

                decode_moe._bf16_gate_w_t = gate_t
                decode_moe._bf16_up_w_t = up_t
                decode_moe._bf16_down_w_t = down_t
                if has_biases:
                    decode_moe._bf16_gate_b = torch.stack(gate_biases, dim=0)
                    decode_moe._bf16_up_b = torch.stack(up_biases, dim=0)
                    decode_moe._bf16_down_b = torch.stack(down_biases, dim=0)
                del tmp_ih, tmp_hi

            decode_moe.to(device)

            if ep_enabled:
                from .planner import gpt_oss_verify_token_capacity
                decode_moe.init_num_tokens(gpt_oss_verify_token_capacity(
                    self.padding_bsz, self.max_draft_k,
                ))
                decode_moe.set_num_tokens_per_rank(self.padding_bsz)

            self.model.model.layers[layer_idx].mlp = decode_moe

        logging.info(
            f"Set up GptOssMoEDecode for {self.model_config.num_hidden_layers} layers "
            f"(EP={ep_enabled}, format={weight_format}, "
            f"persistent={len(persistent_indices)}, non-persistent={len(non_persistent_indices)})"
        )

    def _bind_prefill_expert_tensors(self, prefill_moe, per_expert) -> None:
        """Attach one layer's expert tensors and the pointer tables over them.

        ``per_expert`` is one dict per local expert of device-resident
        gate/up/down packed weights and scales, plus optional biases. The one
        binding implementation, shared by the first build
        (``_swap_to_prefill_moe``, reading the wrapper modules) and every
        later activation (``_reload_prefill_expert_weights``, reading the
        host store). Pure tensor bookkeeping — lists, ``torch.stack`` and
        ``data_ptr()`` pointer tensors; nothing here compiles, autotunes or
        captures.
        """
        from batchgen.models.openai.gpt_oss_120b.model import _HAS_WGMMA_GROUPED

        device = self.engine_config.Basic_Config.device_torch
        gate_weights = [e["gate_weight"] for e in per_expert]
        gate_scales = [e["gate_scale"] for e in per_expert]
        up_weights = [e["up_weight"] for e in per_expert]
        up_scales = [e["up_scale"] for e in per_expert]
        down_weights = [e["down_weight"] for e in per_expert]
        down_scales = [e["down_scale"] for e in per_expert]
        gate_biases = [e["gate_bias"] for e in per_expert if "gate_bias" in e]
        up_biases = [e["up_bias"] for e in per_expert if "up_bias" in e]
        down_biases = [e["down_bias"] for e in per_expert if "down_bias" in e]
        has_biases = bool(gate_biases)

        # Store weight lists (needed for per-expert fallback path)
        prefill_moe.gate_weights = gate_weights
        prefill_moe.gate_scales = gate_scales
        prefill_moe.up_weights = up_weights
        prefill_moe.up_scales = up_scales
        prefill_moe.down_weights = down_weights
        prefill_moe.down_scales = down_scales

        if has_biases:
            prefill_moe.gate_biases = torch.stack(gate_biases)
            prefill_moe.up_biases = torch.stack(up_biases)
            prefill_moe.down_biases = torch.stack(down_biases)

        # Set up grouped WGMMA pointer arrays for persistent experts
        if _HAS_WGMMA_GROUPED:
            # Import only where the kernels exist: the module imports triton.
            from batchgen.ops.moe.mxfp4_grouped_gemm import setup_expert_weight_pointers

            prefill_moe.gate_ptrs, prefill_moe.gate_scale_ptrs = setup_expert_weight_pointers(
                gate_weights, gate_scales)
            prefill_moe.up_ptrs, prefill_moe.up_scale_ptrs = setup_expert_weight_pointers(
                up_weights, up_scales)
            prefill_moe.down_ptrs, prefill_moe.down_scale_ptrs = setup_expert_weight_pointers(
                down_weights, down_scales)

            prefill_moe.gate_weight_ref = gate_weights[0]
            prefill_moe.gate_scale_ref = gate_scales[0]
            prefill_moe.down_weight_ref = down_weights[0]
            prefill_moe.down_scale_ref = down_scales[0]

            # Keep references alive so pointer arrays don't dangle
            prefill_moe._persistent_gate_weights = gate_weights
            prefill_moe._persistent_gate_scales = gate_scales
            prefill_moe._persistent_up_weights = up_weights
            prefill_moe._persistent_up_scales = up_scales
            prefill_moe._persistent_down_weights = down_weights
            prefill_moe._persistent_down_scales = down_scales

            if has_biases:
                prefill_moe.gate_bias_ptrs = torch.tensor(
                    [b.data_ptr() for b in gate_biases], dtype=torch.int64, device=device)
                prefill_moe.up_bias_ptrs = torch.tensor(
                    [b.data_ptr() for b in up_biases], dtype=torch.int64, device=device)
                prefill_moe.down_bias_ptrs = torch.tensor(
                    [b.data_ptr() for b in down_biases], dtype=torch.int64, device=device)
                prefill_moe._persistent_gate_biases = gate_biases
                prefill_moe._persistent_up_biases = up_biases
                prefill_moe._persistent_down_biases = down_biases

    def _swap_to_prefill_moe(self):
        """Swap GptOssMoE to GptOssMoEPrefill.

        Sets up grouped WGMMA for persistent experts and per-expert fallback
        for non-persistent experts. Currently called only when all experts are
        persistent (experts_need_offloading=False).
        """
        from batchgen.models.openai.gpt_oss_120b.model import GptOssMoEPrefill, _HAS_WGMMA_GROUPED

        device = self.engine_config.Basic_Config.device_torch
        num_experts = self.model_config.num_local_experts

        # All experts are persistent (this method is only called when not offloading)
        persistent_indices = list(range(num_experts))
        non_persistent_indices = []

        for layer_idx in range(self.model_config.num_hidden_layers):
            old_moe = self.model.model.layers[layer_idx].mlp

            prefill_moe = GptOssMoEPrefill(self.model_config)
            prefill_moe.router = old_moe.router
            prefill_moe.to(device)

            prefill_moe.persistent_expert_indices = persistent_indices
            prefill_moe.non_persistent_expert_indices = non_persistent_indices

            # Collect MXFP4 weights from the wrapped experts and bind them
            # through the one binding implementation.
            per_expert = []
            for expert_idx in range(num_experts):
                wrapper = old_moe.experts[expert_idx]
                entry = {
                    "gate_weight": wrapper.mxfp4_gate_packed.contiguous(),
                    "gate_scale": wrapper.mxfp4_gate_scales.contiguous(),
                    "up_weight": wrapper.mxfp4_up_packed.contiguous(),
                    "up_scale": wrapper.mxfp4_up_scales.contiguous(),
                    "down_weight": wrapper.mxfp4_down_packed.contiguous(),
                    "down_scale": wrapper.mxfp4_down_scales.contiguous(),
                }
                gb = getattr(wrapper, 'mxfp4_gate_bias', None)
                if gb is not None:
                    entry["gate_bias"] = gb.contiguous()
                    entry["up_bias"] = getattr(wrapper, 'mxfp4_up_bias').contiguous()
                    entry["down_bias"] = getattr(wrapper, 'mxfp4_down_bias').contiguous()
                per_expert.append(entry)
            self._bind_prefill_expert_tensors(prefill_moe, per_expert)

            self.model.model.layers[layer_idx].mlp = prefill_moe

        grouped_str = " + grouped WGMMA" if _HAS_WGMMA_GROUPED else ""
        logging.info(
            f"Swapped all {self.model_config.num_hidden_layers} layers to GptOssMoEPrefill"
            f" (persistent={len(persistent_indices)}{grouped_str})"
        )

    def _compute_expert_ranges(self):
        """Compute expert range assignment for Expert Parallelism (EP).

        Following DeepSeek pattern (lines 330-387):
        - Each rank owns 128 // world_size experts
        - GPU-resident experts: [gpu_start, gpu_end)
        - Host-resident experts: [host_start, host_end) if offloading enabled

        Sets:
            self.experts_per_rank: Number of experts per rank
            self.routed_expert_gpu_start_idx: First GPU-resident expert index
            self.routed_expert_gpu_end_idx: Last GPU-resident expert index (exclusive)
            self.routed_expert_host_start_idx: First host-resident expert index
            self.routed_expert_host_end_idx: Last host-resident expert index (exclusive)
            self.local_routed_experts: List of GPU-resident expert keys
            self.host_routed_experts: List of host-resident expert keys
        """
        # Same planner the reuse decision is made with before the first
        # configure, so the two can never disagree.
        (
            self.enable_ep_offloading,
            NUM_LOCAL_EXPERT_PER_LAYER,
            NUM_EXPERT_PER_RANK,
        ) = self._plan_local_expert_split()

        # Determine offloading behavior based on deployment scenario
        if self.world_size > 8:
            # Multi-node: all experts persistent (no offloading across nodes)
            logging.info(
                f"Rank {self.rank}: Multi-node mode (world_size={self.world_size}). "
                f"All {NUM_EXPERT_PER_RANK} experts per rank are persistent."
            )
        elif self.enable_ep_offloading:
            # Single-node with EP offloading
            logging.info(
                f"Rank {self.rank}: EP with offloading enabled. "
                f"Experts per rank: {NUM_EXPERT_PER_RANK}, "
                f"Persistent (GPU): {NUM_LOCAL_EXPERT_PER_LAYER}, "
                f"Offloaded (host): {NUM_EXPERT_PER_RANK - NUM_LOCAL_EXPERT_PER_LAYER}"
            )
        else:
            # Single-node without offloading: all experts persistent
            logging.info(
                f"Rank {self.rank}: EP without offloading. "
                f"All {NUM_LOCAL_EXPERT_PER_LAYER} experts persistent per rank."
            )

        # Store for later use
        self.num_local_expert_per_layer = NUM_LOCAL_EXPERT_PER_LAYER
        self.experts_per_rank = NUM_EXPERT_PER_RANK

        # Compute expert ranges for this rank
        self.routed_expert_gpu_start_idx = self.global_rank * NUM_EXPERT_PER_RANK
        self.routed_expert_gpu_end_idx = self.routed_expert_gpu_start_idx + NUM_LOCAL_EXPERT_PER_LAYER
        self.routed_expert_host_start_idx = self.routed_expert_gpu_end_idx
        self.routed_expert_host_end_idx = (self.global_rank + 1) * NUM_EXPERT_PER_RANK

        # Build expert lists for all layers
        self.local_routed_experts = []
        self.host_routed_experts = []

        for layer_idx in range(self.model_config.num_hidden_layers):
            # GPU-resident experts (persistent)
            for expert_idx in range(self.routed_expert_gpu_start_idx, self.routed_expert_gpu_end_idx):
                self.local_routed_experts.append(f"routed_expert_{layer_idx}_{expert_idx}")
            # Host-resident experts (offloaded)
            for expert_idx in range(self.routed_expert_host_start_idx, self.routed_expert_host_end_idx):
                self.host_routed_experts.append(f"routed_expert_{layer_idx}_{expert_idx}")

        logging.info(
            f"Rank {self.rank}: Expert range [{self.routed_expert_gpu_start_idx}, {self.routed_expert_host_end_idx}), "
            f"GPU experts: {len(self.local_routed_experts)}, Host experts: {len(self.host_routed_experts)}"
        )

    def configure_decoding(self, padding_bsz=None, comm=None) -> Tuple:
        """Configure model for decoding phase.

        For single GPU (world_size=1):
        - Mode 3 + EP-offloading disabled
        - All modules persistent, grouped GEMM

        For multi-GPU (world_size>1):
        - Expert Parallelism (EP) enabled
        - Each rank owns 128 // world_size experts
        - AllGather → Route → Process local experts → AllReduce

        Following DeepSeek pattern:
        1. Delete prefill model completely to free GPU memory
        2. Clear CUDA cache
        3. Create new model instance with decode config
        4. Re-load skeleton and configure modules

        Args:
            padding_bsz: Maximum batch size per rank (for EP token buffers)
            comm: MPI communicator (for EP communication)

        Returns:
            Tuple of (model, weight_copy_task)
        """
        log_gpu_memory("configure_decoding: START")

        logging.info("Configuring model for decoding phase...")

        # Store comm and padding_bsz for EP communication
        self.comm = comm
        self.padding_bsz = padding_bsz

        # Check if EP is enabled (world_size > 1)
        ep_enabled = self.world_size > 1
        if ep_enabled:
            logging.info(f"Expert Parallelism enabled: world_size={self.world_size}")
            self._compute_expert_ranges()

        # Step 1: Set phase to decode
        self.loaded_model_config.phase = "decode"

        # Step 2: Delete prefill model completely (DeepSeek pattern)
        # This releases all GPU memory held by the old model and its wrappers
        logging.info("Deleting prefill model to free GPU memory...")
        self.model = None
        gc.collect()
        torch.cuda.empty_cache()

        log_gpu_memory("configure_decoding: After deleting prefill model")

        # Step 3: Reset data structures
        self.state_dict_name_map = {}
        self.weight_copy_task = {}
        self.weight_copy_task["attn"] = []
        self.weight_copy_task["routed_expert"] = []

        # Step 4: Create new model instance with decode config
        logging.info("Creating new model instance for decode phase...")
        self.model = GptOss(self.loaded_model_config)

        log_gpu_memory("configure_decoding: After creating new model")

        # Step 5: Rebuild weight copy task mappings
        # For EP: only host-resident experts need dynamic loading
        # For single GPU: all modules persistent
        for layer_idx in range(self.model_config.num_hidden_layers):
            # Attention parameters (BF16, not quantized)
            for name, _ in self.model.model.layers[layer_idx].self_attn.named_parameters():
                tensor_full_name = f"model.layers.{layer_idx}.self_attn.{name}"
                self.state_dict_name_map[tensor_full_name] = {
                    "module_key": f"attn_{layer_idx}",
                    "tensor_key": name,
                }
            # Note: attn NOT added to weight_copy_task -> persistent=True

            # Routed experts (MXFP4 quantized) — use known param names directly
            _expert_param_names = [
                "gate_proj.weight", "gate_proj.bias",
                "up_proj.weight", "up_proj.bias",
                "down_proj.weight", "down_proj.bias",
            ]
            for expert_idx in range(self.model_config.num_local_experts):
                module_key = f"routed_expert_{layer_idx}_{expert_idx}"
                for name in _expert_param_names:
                    tensor_full_name = (
                        f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.{name}"
                    )
                    self.state_dict_name_map[tensor_full_name] = {
                        "module_key": module_key,
                        "tensor_key": name,
                    }

        # For EP with offloading: add host-resident experts to weight_copy_task
        if ep_enabled and self.enable_ep_offloading:
            self.weight_copy_task["routed_expert"] = self.host_routed_experts.copy()
            logging.info(
                f"EP offloading: {len(self.host_routed_experts)} host-resident experts "
                f"will be loaded dynamically"
            )

        # Step 6: Load skeleton weights
        torch.cuda.empty_cache()
        self._load_model_skeleton()

        # Step 6.5: Load attention weights (persistent for decode)
        # Following DeepSeek pattern where attention weights are pre-loaded
        self._load_attn_module()

        # Step 6.6: Load expert MXFP4 weights
        # For EP: only load local experts (GPU-resident)
        # For single GPU: load all experts
        # A kept decode instance takes the same bytes into fixed-address
        # arena rows instead, so its experts can be released for prefill and
        # refilled at the same addresses.
        reuse = self._instances_are_reused
        if reuse:
            self._load_local_routed_experts_into_arena()
        elif ep_enabled:
            self._load_expert_module_ep()
        else:
            self._load_expert_module()

        log_gpu_memory("configure_decoding: After loading skeleton, attention, and experts")

        # Step 7: Configure modules (all persistent for decode)
        self._config_attn_module()
        self._config_expert_module()
        self._config_lm_head_hook()

        # Step 7.5: Set up unified decode MoE
        # Determine MoE routed expert weight format
        pre_dequant = getattr(self.model_config, 'pre_dequantize_weights', False)
        if pre_dequant:
            weight_format = "bf16"
            logging.info(
                "MoE routed expert weights will be pre-dequantized from MXFP4 to BF16 "
                "(--pre-dequantize-weights). Other weights (attention, router, layernorm, lm_head) are unaffected."
            )
        else:
            weight_format = "mxfp4"
            logging.info(
                "MoE routed expert weights kept as MXFP4 (on-the-fly dequant via fused WGMMA kernels)."
            )

        self._setup_decode_moe(ep_enabled, weight_format)

        if weight_format == "bf16":
            self._dequant_experts_to_bf16()

        self.model.eval()
        self.model.to(self.engine_config.Basic_Config.device_torch)

        log_gpu_memory("configure_decoding: END")

        logging.info(
            f"Decoding configuration complete: "
            f"attn_tasks={len(self.weight_copy_task['attn'])}, "
            f"expert_tasks={len(self.weight_copy_task['routed_expert'])} "
            f"(EP={ep_enabled}, offloading={self.enable_ep_offloading if ep_enabled else False})"
        )

        if reuse:
            self.decode_instance = (self.model, self.weight_copy_task)
        return self.model, self.weight_copy_task

    def startup_decode_probe_step(self, padding_bsz: int) -> None:
        with self.prepare_startup_decode_probe(padding_bsz) as run_step:
            run_step()

    @contextmanager
    def prepare_startup_decode_probe(self, padding_bsz: int):
        """Prepare a reusable cap-width synthetic decode step for startup accounting.

        The worker owns real sequence admission and paged-KV pool pages.  At
        this seam those rows do not exist yet, so the probe creates a tiny
        in-memory paged-KV manager with one past token per row.  This runs the
        real paged decode kernel without allocating or mutating pool pages.
        It also runs every configured MoE layer, the cap-sized EP
        buffers/collectives, the LM head, and sampling.  Temporary metadata,
        graph state, and router overrides are restored before return.
        """
        if not torch.cuda.is_available():
            raise StartupDecodeProbeError(
                "startup decode probe requires CUDA; refusing to measure on CPU"
            )

        configured_cap = getattr(self, "padding_bsz", None)
        if configured_cap is None:
            raise StartupDecodeProbeError(
                "startup decode probe requires configure_decoding() to set a cap"
            )
        plan = plan_startup_decode_probe(padding_bsz, configured_cap)

        model = getattr(self, "model", None)
        if model is None:
            raise StartupDecodeProbeError(
                "startup decode probe requires a configured decode model"
            )
        if self.world_size > 1 and self.comm is None:
            raise StartupDecodeProbeError(
                "startup decode probe requires the configured EP communicator"
            )

        from batchgen.models.wrappers.attention import AttnWrapperBase
        if AttnWrapperBase.current_phase_state().phase != "decode":
            raise StartupDecodeProbeError(
                "startup decode probe requires the decode phase to be live"
            )

        layers = list(getattr(getattr(model, "model", None), "layers", ()))
        decode_moes = [
            layer.mlp
            for layer in layers
            if hasattr(getattr(layer, "mlp", None), "router")
        ]
        if not decode_moes:
            raise StartupDecodeProbeError(
                "startup decode probe found no configured decode MoE layers"
            )

        if any(moe.non_persistent_expert_indices for moe in decode_moes):
            raise StartupDecodeProbeError(
                "startup decode probe requires resident decode experts; "
                "offloaded experts require the worker's weight streamer"
            )

        saved_moe_counts = [(moe, moe.num_tokens_per_rank) for moe in decode_moes]
        plan_bsz = plan.batch_size
        query_length = self.max_draft_k + 1
        local_rank = getattr(self, "local_rank", None)
        if local_rank is None:
            local_rank = torch.cuda.current_device()
        device = torch.device("cuda", int(local_rank))
        try:
            hidden_dtype = next(model.parameters()).dtype
        except StopIteration as exc:
            raise StartupDecodeProbeError(
                "startup decode probe requires model parameters"
            ) from exc

        sample_attn = getattr(layers[0], "self_attn", None)
        num_kv_heads = int(
            getattr(
                sample_attn,
                "num_kv_heads",
                getattr(self.model_config, "num_key_value_heads", 0),
            )
        )
        head_dim = int(
            getattr(sample_attn, "head_dim", getattr(self.model_config, "head_dim", 0))
        )
        if num_kv_heads <= 0 or head_dim <= 0:
            raise StartupDecodeProbeError(
                "startup decode probe requires positive KV head geometry"
            )
        ps = AttnWrapperBase.current_phase_state()
        saved_attention_state = {
            name: getattr(ps, name)
            for name in (
                "gpu_paged_kv_manager",
                "cache_seqlens",
                "cache_seqlens_cpu",
                "flashinfer_plans",
                "max_seqlen",
                "cur_batch",
                "position_ids",
                "attention_mask",
                "kv_append_callback",
                "kv_append_callback_aux",
            )
        }
        saved_sinks = [
            (layer.self_attn, getattr(layer.self_attn, "sinks", None))
            for layer in layers
            if hasattr(layer, "self_attn")
        ]
        saved_graph_state = [
            (
                layer,
                getattr(layer, "cuda_graph_manager", None),
                getattr(layer, "_full_attn_segment_name", None),
                getattr(layer, "_moe_segment_name", None),
            )
            for layer in layers
        ]
        patched_routers = []

        probe_engine_config = self.engine_config

        class _SyntheticPagedKV:
            """Minimal paged KV surface consumed by the GPT-OSS wrapper."""

            def __init__(self):
                # The decode kernel supports only the deployment page size
                # (block_size); at this startup seam the wrapper's manager is
                # not installed yet, so the page size comes from the engine
                # config, with the live manager honored when present.
                source_manager = saved_attention_state["gpu_paged_kv_manager"]
                source_config = getattr(source_manager, "config", None)
                page_size = int(
                    getattr(source_config, "page_size_tokens", 0)
                    or getattr(
                        getattr(probe_engine_config, "Device_Paged_KV_Config", None),
                        "page_size",
                        0,
                    )
                    or 0
                )
                if page_size <= 0:
                    raise StartupDecodeProbeError(
                        "startup decode probe found no deployment page size"
                    )
                pages_per_row = (
                    plan.past_tokens + query_length + page_size - 1
                ) // page_size
                self.page_size = page_size
                from types import SimpleNamespace
                self.config = SimpleNamespace(page_size_tokens=page_size)
                self.page_table_cpu = torch.arange(
                    plan_bsz * pages_per_row,
                    dtype=torch.int32,
                ).view(plan_bsz, pages_per_row)
                self.page_table = self.page_table_cpu.to(device)
                self.page_table_slot_index_tensor = torch.arange(plan_bsz, dtype=torch.int32, device=device)
                self.k_cache = torch.zeros(
                    (
                        len(layers),
                        plan_bsz * pages_per_row,
                        page_size,
                        num_kv_heads,
                        head_dim,
                    ),
                    dtype=hidden_dtype,
                    device=device,
                )
                self.v_cache = torch.zeros_like(self.k_cache)

            def export_cpu_page_table(self, rows):
                if tuple(rows) != tuple(range(self.page_table_cpu.shape[0])):
                    raise ValueError("synthetic page-table row order differs from the probe batch")
                return self.page_table_cpu

            def get_active_page_table(self, rows):
                if tuple(rows) != tuple(range(self.page_table.shape[0])):
                    raise ValueError("synthetic page-table row order differs from the probe batch")
                return self.page_table

            def update_layer_decode_tokens(self, k, v, layer_idx, slots, *, token_indices, valid_token_widths):
                from batchgen.kv_cache.gpu_kv_kernels import run_paged_kv_token_update_fused
                run_paged_kv_token_update_fused(
                    k_cache=self.k_cache[layer_idx], v_cache=self.v_cache[layer_idx],
                    k_tokens=k.flatten(0, 1).flatten(1), v_tokens=v.flatten(0, 1).flatten(1),
                    page_table=self.page_table, slot_indices=slots.repeat_interleave(query_length),
                    token_indices=token_indices, page_size_tokens=self.page_size,
                )

            def get_layer_kv_with_page_table(self, layer_idx):
                return (
                    self.k_cache[layer_idx],
                    self.v_cache[layer_idx],
                    self.page_table,
                )

        try:
            # Disable graph replay for this eager probe.  The startup caller
            # captures graphs only after this step, and the original state is
            # restored below if a lifecycle already installed one.
            for layer, _manager, _attn_name, _moe_name in saved_graph_state:
                layer.cuda_graph_manager = None
                layer._full_attn_segment_name = None
                layer._moe_segment_name = None

            synthetic_kv = _SyntheticPagedKV()
            self.set_num_tokens_per_rank(plan_bsz * query_length)
            phase_state.bind_decode_entry(
                AttnWrapperBase, gpu_paged_kv_manager=synthetic_kv
            )
            phase_state.bind_step(
                AttnWrapperBase,
                cache_seqlens=torch.full(
                    (plan_bsz,), plan.past_tokens + query_length,
                    dtype=torch.int32,
                    device=device,
                ),
                cache_seqlens_cpu=(plan.past_tokens + query_length,) * plan_bsz,
                flashinfer_plans=None,
                max_seqlen=plan.past_tokens + query_length,
                cur_batch=tuple(range(plan_bsz)),
                position_ids=None,
                attention_mask=None,
            )
            phase_state.bind_kv_append(
                AttnWrapperBase,
                kv_append_callback=None,
                kv_append_callback_aux=None,
            )

            # Make the routed workload uniform without changing any router
            # parameters or retaining a probe-only module attribute.
            @cache
            def uniform_logits(rows, num_experts, top_k, dtype):
                assignments = uniform_expert_assignment(rows, num_experts, top_k, device=device)
                logits = torch.full((rows, num_experts), -1.0, dtype=dtype, device=device)
                return logits.scatter_(1, assignments, 1.0)

            for moe in decode_moes:
                router = moe.router
                rows = plan_bsz * query_length * moe.world_size
                logits = uniform_logits(rows, moe.total_experts, moe.num_experts_per_tok, router.weight.dtype)
                original = router.__dict__.get("forward", None)

                def _uniform_router_forward(hidden_states, *, _logits=logits):
                    return _logits

                router.__dict__["forward"] = _uniform_router_forward
                patched_routers.append((router, original))

            input_ids = torch.zeros(
                (plan_bsz, query_length), dtype=torch.long, device=device
            )
            position_ids = (torch.arange(query_length, device=device) + plan.past_tokens)[None, :].expand(plan_bsz, -1)
            from batchgen.ops.sampling import sample_tokens

            @torch.inference_mode()
            def run_step():
                outputs = model(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    past_key_values=None,
                    use_cache=False,
                    return_dict=True,
                    verify=query_length > 1,
                )
                logits = outputs.logits[:, -1, :]
                sampled_tokens = sample_tokens(
                    logits, temperature=1.0, top_p=1.0, top_k=0
                )
                del sampled_tokens, logits, outputs

            yield run_step
        finally:
            input_ids = position_ids = None
            for moe, count in saved_moe_counts:
                if count is not None:
                    moe.set_num_tokens_per_rank(count)
            for router, original in reversed(patched_routers):
                if original is None:
                    router.__dict__.pop("forward", None)
                else:
                    router.__dict__["forward"] = original
            for layer_attn, sinks in saved_sinks:
                layer_attn.sinks = sinks
            for layer, manager, attn_name, moe_name in saved_graph_state:
                layer.cuda_graph_manager = manager
                layer._full_attn_segment_name = attn_name
                layer._moe_segment_name = moe_name
            phase_state.restore_saved_state(AttnWrapperBase, saved_attention_state)

    def get_weight_copy_task(self) -> Dict[str, List[str]]:
        """Return the weight copy task mapping."""
        return self.weight_copy_task

    def get_state_dict_name_map(self) -> Dict[str, Dict[str, str]]:
        """Return the state dict name mapping."""
        return self.state_dict_name_map

    def set_num_tokens_per_rank(self, num_tokens_per_rank: int):
        """Bind the host-agreed token count within startup-allocated capacity.

        The serving control passes flattened verify tokens, not sequences.
        Phase entry passes the single-token decode width. Neither reallocates.
        """
        for layer_idx in range(self.model_config.num_hidden_layers):
            layer = self.model.model.layers[layer_idx].mlp
            if hasattr(layer, "set_num_tokens_per_rank"):
                layer.set_num_tokens_per_rank(num_tokens_per_rank)

    def _dequant_experts_to_bf16(self):
        """Pre-dequantize MXFP4 expert weights to BF16 for EP mode.

        Called when world_size >= 4 for better HBM utilization.
        Pre-dequantizing allows direct BF16 GEMM during inference,
        avoiding the overhead of per-forward MXFP4 dequantization.

        Memory impact for 4-way EP (32 experts per rank × 36 layers):
        - MXFP4 per expert: ~35 MB (gate + up + down in MXFP4)
        - BF16 per expert: ~142 MB (gate + up + down in BF16)
        - Total increase per rank: ~4.3 GB (acceptable with 4+ GPUs)
        """
        from batchgen.ops.quantization.mxfp4 import mxfp4_dequantize

        device = self.engine_config.Basic_Config.device_torch
        dequant_count = 0

        logging.info(
            f"Pre-dequantizing MXFP4 expert weights to BF16 for EP mode "
            f"(world_size={self.world_size}, {self.num_local_expert_per_layer} experts per layer)"
        )

        for layer_idx in range(self.model_config.num_hidden_layers):
            for local_e in range(self.num_local_expert_per_layer):
                global_e = self.routed_expert_gpu_start_idx + local_e
                expert_wrapper = self.model.model.layers[layer_idx].mlp.experts[global_e]

                # Dequant gate: [intermediate_size, hidden_size]
                gate_weight_bf16 = mxfp4_dequantize(
                    expert_wrapper.mxfp4_gate_packed,
                    expert_wrapper.mxfp4_gate_scales,
                    dtype=torch.bfloat16
                )
                # Dequant up: [intermediate_size, hidden_size]
                up_weight_bf16 = mxfp4_dequantize(
                    expert_wrapper.mxfp4_up_packed,
                    expert_wrapper.mxfp4_up_scales,
                    dtype=torch.bfloat16
                )
                # Dequant down: [hidden_size, intermediate_size]
                down_weight_bf16 = mxfp4_dequantize(
                    expert_wrapper.mxfp4_down_packed,
                    expert_wrapper.mxfp4_down_scales,
                    dtype=torch.bfloat16
                )

                # Store BF16 weights on the wrapper
                expert_wrapper.gate_weight_bf16 = gate_weight_bf16
                expert_wrapper.up_weight_bf16 = up_weight_bf16
                expert_wrapper.down_weight_bf16 = down_weight_bf16

                # Copy biases if present
                expert_wrapper.gate_bias = expert_wrapper.mxfp4_gate_bias
                expert_wrapper.up_bias = expert_wrapper.mxfp4_up_bias
                expert_wrapper.down_bias = expert_wrapper.mxfp4_down_bias

                # Free MXFP4 weights to reclaim memory
                del expert_wrapper.mxfp4_gate_packed
                del expert_wrapper.mxfp4_gate_scales
                del expert_wrapper.mxfp4_up_packed
                del expert_wrapper.mxfp4_up_scales
                del expert_wrapper.mxfp4_down_packed
                del expert_wrapper.mxfp4_down_scales

                # Mark wrapper as using BF16 weights
                expert_wrapper.use_bf16_weights = True

                dequant_count += 1

        # Force garbage collection and CUDA cache cleanup
        gc.collect()
        torch.cuda.empty_cache()

        logging.info(
            f"Pre-dequantized {dequant_count} experts to BF16 "
            f"({self.num_local_expert_per_layer} experts × {self.model_config.num_hidden_layers} layers)"
        )
    def phase_enter(self, key: PhaseKey, ctx: PhaseEnterContext):
        """Enter ``key.phase``; return its ``(model, weight_copy_task)``.

        Either phase resumes its kept instance when there is one, otherwise
        builds it (both-or-neither: the reuse gate publishes both).
        """
        if key.phase == "prefill":
            if self.prefill_instance is not None:
                return self.activate_prefill()
            return self.configure_prefill()
        if key.phase == "decode":
            if ctx.comm is None:
                raise ValueError(
                    "decode phase_enter requires PhaseEnterContext.comm"
                )
            if ctx.max_num_seq is None:
                raise ValueError(
                    "decode phase_enter requires PhaseEnterContext.max_num_seq"
                )
            if self.decode_instance is not None:
                # The kept instance's EP buffers and captured graphs were
                # built for one communicator and one per-rank width.
                if ctx.comm is not self.comm or ctx.max_num_seq != self.padding_bsz:
                    raise RuntimeError(
                        f"rank {self.rank}: decode activation context "
                        f"(max_num_seq={ctx.max_num_seq}, same comm="
                        f"{ctx.comm is self.comm}) differs from the kept "
                        f"instance's (padding_bsz={self.padding_bsz}); the "
                        "instance must be retired and rebuilt"
                    )
                return self.activate_decoding()
            return self.configure_decoding(
                padding_bsz=ctx.max_num_seq, comm=ctx.comm
            )
        raise ValueError(f"phase_enter: unsupported phase {key.phase!r}")

    def admit(self, key: PhaseKey, ctx: AdmitContext) -> None:
        """No manager-side admission work: experts are resident, there is no
        per-wave streamed state to reset, and KV allocation is worker-owned.
        """
        if key.phase not in ("prefill", "decode"):
            raise ValueError(f"admit: unsupported phase {key.phase!r}")

    def phase_exit(self, key: PhaseKey, mode: ExitMode) -> None:
        """Leave ``key.phase`` in ``mode`` (see ExitMode).

        SUSPEND of decode releases the routed experts' physical memory and
        keeps the instance, its graphs' addresses and the arena reservation.
        SUSPEND of prefill releases the replicated expert tensors and the
        pointer tables built from their addresses and keeps the instance
        (only the shared skeleton and the module tree stay resident).
        RETIRE of either phase retires BOTH kept instances — no hold may
        outlive the model the worker's deep free then drops — releasing the
        prefill expert tensors and unmapping the arena here, because
        dropping the model's references does not return VMM memory.
        """
        if key.phase not in ("prefill", "decode"):
            raise ValueError(f"phase_exit: unsupported phase {key.phase!r}")
        if mode is ExitMode.RETIRE:
            self._release_prefill_expert_weights()
            if self.decode_experts_resident:
                self.release_decode_routed_experts()
            self.prefill_instance = None
            self.decode_instance = None
            self.model = None
            self.weight_copy_task = {}
            return
        if mode is not ExitMode.SUSPEND:
            raise ValueError(f"phase_exit: unsupported mode {mode!r}")
        if key.phase == "prefill":
            if self.prefill_instance is None:
                raise RuntimeError(
                    f"rank {self.rank}: prefill SUSPEND needs a kept prefill "
                    "instance; a rank without one must RETIRE"
                )
            self._release_prefill_expert_weights()
            return
        if self.decode_instance is None or not self.decode_experts_resident:
            raise RuntimeError(
                f"rank {self.rank}: decode SUSPEND needs a resident reusable "
                "decode instance; a rank without one must RETIRE"
            )
        self.release_decode_routed_experts()

    def holds_instance(self, phase: str) -> bool:
        """Return whether a resumable instance is retained for ``phase``."""
        if phase == "prefill":
            return self.prefill_instance is not None
        if phase == "decode":
            return self.decode_instance is not None
        raise ValueError(f"holds_instance: unsupported phase {phase!r}")

    def configure_decode_dispatch_trace(self, debug, batch_sequences, rank) -> None:
        return None

    def flush_decode_dispatch_trace(self, reason, rank) -> None:
        return None

    def release_class_level_buffers(self) -> None:
        return None

    def prepare_model_attention_for_phase(self, model, phase) -> None:
        return None


    def prefill_profile_debug_key(self):
        return None

    def prefill_lmhead_fp32_debug_key(self):
        return None

    def reset_prefill_profile(self, enabled) -> None:
        return None

    def emit_prefill_profile_log(self, profile_topk, rank, local_rank, core_engine, weight_passes) -> None:
        return None

    def on_decode_step_metadata(self, cache_seqlens, index_topk) -> None:
        return None

    def on_decode_step_empty(self) -> None:
        return None

    def on_decode_round_cleanup(self) -> None:
        return None

    def log_prefill_timing(self) -> None:
        from batchgen.models.openai.gpt_oss_120b.wrappers import PrefillTimingStats

        if PrefillTimingStats.enabled:
            PrefillTimingStats.log_summary()
            PrefillTimingStats.reset()

    def log_decode_timing(self) -> None:
        from batchgen.models.openai.gpt_oss_120b.wrappers import DecodeTimingStats

        if DecodeTimingStats.enabled:
            DecodeTimingStats.log_summary()
            DecodeTimingStats.reset()
