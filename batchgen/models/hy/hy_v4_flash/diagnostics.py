"""Worker diagnostic hooks for Flash."""


class HyV4WorkerDiagnostics:
    """Required worker hooks for HY4 models without optional trace producers."""

    def configure_decode_dispatch_trace(self, debug, batch_sequences, rank) -> None:
        return None

    def flush_decode_dispatch_trace(self, reason, rank) -> None:
        return None

    def release_class_level_buffers(self) -> None:
        return None

    def prepare_model_attention_for_phase(self, model, phase) -> None:
        return None

    def legacy_decode_uses_mask_position_ids(self) -> bool:
        return False

    def prefill_profile_debug_key(self):
        return None

    def prefill_lmhead_fp32_debug_key(self):
        return None

    def reset_prefill_profile(self, enabled) -> None:
        return None

    def emit_prefill_profile_log(
        self, profile_topk, rank, local_rank, core_engine, weight_passes
    ) -> None:
        return None

    def on_decode_step_metadata(self, cache_seqlens, index_topk) -> None:
        return None

    def on_decode_step_empty(self) -> None:
        return None

    def on_decode_round_cleanup(self) -> None:
        return None

    def log_prefill_timing(self) -> None:
        return None

    def log_decode_timing(self) -> None:
        return None
