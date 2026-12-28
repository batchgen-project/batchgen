"""Interface-stability pins for batchgen/kv_cache/.

These signatures are load-bearing for downstream callers; changing one is
deliberate -- update this pin in the same PR and say why in the PR
description. Adding or removing a public method, renaming a parameter, and
dropping a return annotation all count.

PINS below is the frozen copy: for a function, its parameter names and
unparsed return annotation; for a class, its base classes, annotated field
names, class-level members, the set of public method names, and each of
those methods' parameters and return annotation.

Nothing here imports batchgen. ``gpu_paged_kv_manager.py`` imports torch at
module scope. Every assertion is therefore made against the defining
module's own AST, so this suite passes on a machine with no GPU toolchain
and costs milliseconds.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": "AST pins for the public KV cache interfaces.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Frozen by reading the defining sources' AST.
PINS = {
    "batchgen/kv_cache/position_mapped_gpu_paged_kv_manager.py": {
        "PositionMappedGPUPagedKVCacheManager": {
            "kind": "class",
            "bases": [
                "GPUPagedKVCacheManager"
            ],
            "fields": [],
            "members": {
                "manager_name": "'PositionMappedGPUPagedKVCacheManager'"
            },
            "public_methods": [
                "allocate_pages",
                "clear_page_table",
                "destroy",
                "ensure_cuda_graph_page_table",
                "free_pages_for_sequences",
                "get_context_kv_page_ptrs",
                "initialize",
                "prepare_decode_step",
                "rebuild_page_table",
                "update_layer_decode_tokens"
            ],
            "methods": {
                "initialize": {
                    "params": [
                        "self"
                    ],
                    "returns": "None"
                },
                "destroy": {
                    "params": [
                        "self",
                        "empty_cuda_cache"
                    ],
                    "returns": "None"
                },
                "allocate_pages": {
                    "params": [
                        "self",
                        "sequence_id",
                        "num_tokens"
                    ],
                    "returns": "list[int]"
                },
                "free_pages_for_sequences": {
                    "params": [
                        "self",
                        "sequence_ids"
                    ],
                    "returns": "None"
                },
                "rebuild_page_table": {
                    "params": [
                        "self",
                        "sequence_ids"
                    ],
                    "returns": "torch.Tensor"
                },
                "clear_page_table": {
                    "params": [
                        "self"
                    ],
                    "returns": "None"
                },
                "ensure_cuda_graph_page_table": {
                    "params": [
                        "self",
                        "sequence_ids"
                    ],
                    "returns": "torch.Tensor"
                },
                "prepare_decode_step": {
                    "params": [
                        "self",
                        "sequence_ids",
                        "raw_positions",
                        "refresh_page_table",
                        "use_cuda_graph_page_table"
                    ],
                    "returns": "None"
                },
                "get_context_kv_page_ptrs": {
                    "params": [
                        "self",
                        "sequence_id",
                        "layer_idx",
                        "context_length"
                    ],
                    "returns": None
                },
                "update_layer_decode_tokens": {
                    "params": [
                        "self",
                        "*args",
                        "**kwargs"
                    ],
                    "returns": "None"
                }
            }
        }
    },
    "batchgen/kv_cache/dual_host_kv_coordinator.py": {
        "async_append_decode_kv_to_host_variable_count_batched_kernel": {
            "kind": "function",
            "params": [
                "worker_view",
                "entries",
                "sequence_ids",
                "raw_start_positions",
                "token_counts"
            ],
            "returns": None
        },

        "DualAsyncKVTask": {
            "kind": "class",
            "bases": [],
            "fields": ["primary_task", "aux_task", "tensors", "abort_kda_restore"],
            "members": {},
            "public_methods": ["done", "result", "wait"],
            "methods": {
                "done": {
                    "params": ["self"],
                    "returns": "bool",
                },
                "result": {
                    "params": ["self"],
                    "returns": "None",
                },
                "wait": {
                    "params": ["self"],
                    "returns": "None",
                },
            },
        },
        "DualHostKVCoordinator": {
            "kind": "class",
            "bases": [],
            "fields": [],
            "members": {},
            "public_methods": [
                "allocate_pages_for_sequences",
                "async_append_decode_kv_to_host_variable_count_batched_kernel_dual",
                "async_load_layer_paged_kv_to_device",
                "async_load_layer_paged_kv_to_device_dual",
                "async_load_owned_kv_pages_to_device_dual",
                "async_offload_layer_kv_to_host",
                "build_host_configs",
                "create_managers",
                "from_budget",
                "get_stats",
                "grow_pages_for_sequences",
                "initialize",
                "register_sequences",
                "release_all_sequences",
                "release_sequence_pages",
                "require_auxiliary",
                "set_sequence_pages",
                "supports_flat_2d_load",
                "unregister_sequences",
                "views_by_group",
            ],
            "methods": {
                "async_append_decode_kv_to_host_variable_count_batched_kernel_dual": {
                    "params": [
                        "self",
                        "primary_entries",
                        "auxiliary_entries",
                        "sequence_ids",
                        "raw_start_positions",
                        "token_counts"
                    ],
                    "returns": "DualAsyncKVTask"
                },

                "build_host_configs": {
                    "params": [
                        "model_name",
                        "host_kv_cache_size",
                        "primary_shm_name",
                        "aux_shm_name",
                    ],
                    "returns": "Optional[Tuple[Any, Any]]",
                },
                "from_budget": {
                    "params": [
                        "cls",
                        "model_name",
                        "host_kv_cache_size",
                        "core_engine_module",
                        "enable_thp",
                        "memfd_creator_pid",
                        "memfd_fd",
                        "aux_memfd_fd",
                        "primary_shm_name",
                        "aux_shm_name",
                    ],
                    "returns": "Optional['DualHostKVCoordinator']",
                },
                "create_managers": {
                    "params": [
                        "cls",
                        "model_name",
                        "host_kv_cache_size",
                        "enable_thp",
                        "primary_shm_name",
                        "aux_shm_name",
                    ],
                    "returns": "Optional[Tuple[Any, Any]]",
                },
                "initialize": {
                    "params": ["self", "**kwargs"],
                    "returns": "None",
                },
                "require_auxiliary": {
                    "params": ["self", "context"],
                    "returns": None,
                },
                "views_by_group": {
                    "params": ["self"],
                    "returns": "dict",
                },
                "register_sequences": {
                    "params": ["self", "sequence_ids"],
                    "returns": "None",
                },
                "set_sequence_pages": {
                    "params": ["self", "sequence_id", "page_ids"],
                    "returns": "None",
                },
                "allocate_pages_for_sequences": {
                    "params": ["self", "seq_token_pairs"],
                    "returns": "None",
                },
                "grow_pages_for_sequences": {
                    "params": ["self", "seq_page_pairs"],
                    "returns": "None",
                },
                "release_sequence_pages": {
                    "params": ["self", "sequence_ids"],
                    "returns": "None",
                },
                "release_all_sequences": {
                    "params": ["self"],
                    "returns": "None",
                },
                "unregister_sequences": {
                    "params": ["self", "sequence_ids"],
                    "returns": "None",
                },
                "get_stats": {
                    "params": ["self"],
                    "returns": None,
                },
                "async_load_layer_paged_kv_to_device": {
                    "params": ["self", "**kwargs"],
                    "returns": None,
                },
                "async_load_layer_paged_kv_to_device_dual": {
                    "params": [
                        "self",
                        "sequence_ids",
                        "primary_active_page_counts",
                        "primary_k_device_ptrs",
                        "primary_v_device_ptrs",
                        "aux_active_page_counts",
                        "aux_k_device_ptrs",
                        "aux_v_device_ptrs",
                        "primary_total_pages_per_seq",
                        "aux_total_pages_per_seq",
                        "primary_host_page_offsets",
                        "aux_host_page_offsets",
                        "tensors",
                        "on_primary_launched",
                    ],
                    "returns": "DualAsyncKVTask | NoOpAsyncKVTask",
                },
                "async_offload_layer_kv_to_host": {
                    "params": ["self", "**kwargs"],
                    "returns": None,
                },
            },
        },
    },
    "batchgen/kv_cache/dual_kv_cache_coordinator.py": {
        "DualKVCacheCoordinator": {
            "kind": "class",
            "bases": [],
            "fields": [],
            "members": {},
            "public_methods": [
                "allocate_pages",
                "allocate_pages_for_sequences",
                # Added with GPU page-key dedup for DSA: both wrapped pools
                # deduplicate, each on its own Host region's page ids.
                "allocate_pages_for_sequences_with_page_keys",
                "assert_mirrored_state",
                "assert_pool_mapped",
                "capacity_snapshot",
                "clear_load_skip_leading_pages",
                "clear_page_table",
                "config",
                "copy_kv_to_tensor",
                "copy_tensor_to_kv",
                "count_exclusive_gpu_pages",
                "count_new_shared_pages",
                "destroy",
                "device",
                "export_active_sequence_page_counts",
                "export_layer_page_pointer_table",
                "extend_pages_for_sequence",
                "extend_pages_for_sequences",
                "free_page_count_fast",
                "free_pages_for_sequences",
                "geometry",
                "get_context_kv_page_ptrs",
                "get_flat_2d_page_pointers_for_sequences",
                "get_kv_tensors",
                "get_layer_kv_with_page_table",
                "get_load_skip_leading_pages",
                "get_padded_3d_page_pointers",
                "get_page_table_version",
                "get_prefix_gpu_share_stats",
                "get_sequence_layer_page_pointers",
                "get_stats",
                "grow_pages_for_sequences",
                "grow_sequence_pages",
                "has_shared_pages",
                "initialize",
                "is_initialized",
                "kv_ownership",
                "kv_ownership_rank",
                "owned_host_page_rows",
                "page_table_gpu_table",
                "page_table_slot_index_tensor",
                "page_table_slot_order",
                "pool_is_mapped",
                "rebuild_page_table",
                "reset_allocations",
                "trim_sequence_pages",
                "update_auxiliary_decode_tokens",
                "update_layer_decode_new_token",
                "update_layer_decode_tokens",
                "update_primary_decode_tokens",
                "uses_fixed_address_pool",
            ],
            "methods": {
                "update_primary_decode_tokens": {
                    "params": [
                        "self",
                        "k_tensor",
                        "v_tensor",
                        "layer_idx",
                        "slot_indices",
                        "token_start_positions",
                        "token_indices",
                        "valid_token_widths",
                        "num_valid_tokens"
                    ],
                    "returns": "None"
                },
                "update_auxiliary_decode_tokens": {
                    "params": [
                        "self",
                        "k_tensor",
                        "layer_idx",
                        "slot_indices",
                        "token_start_positions",
                        "token_indices",
                        "valid_token_widths",
                        "num_valid_tokens",
                        "scale_tensor"
                    ],
                    "returns": "None"
                },
                "update_layer_decode_tokens": {
                    "params": [
                        "self",
                        "*args",
                        "**kwargs"
                    ],
                    "returns": None
                },

                "free_page_count_fast": {
                    "params": ["self"],
                    "returns": "int",
                },
                "initialize": {
                    "params": ["self"],
                    "returns": "None",
                },
                "destroy": {
                    "params": ["self", "empty_cuda_cache"],
                    "returns": "None",
                },
                "is_initialized": {
                    "params": ["self"],
                    "returns": "bool",
                },
                "uses_fixed_address_pool": {
                    "params": ["self"],
                    "returns": "bool",
                },
                "pool_is_mapped": {
                    "params": ["self"],
                    "returns": "bool",
                },
                "assert_pool_mapped": {
                    "params": ["self", "context"],
                    "returns": "None",
                },
                "capacity_snapshot": {
                    "params": ["self"],
                    "returns": None,
                },
                "allocate_pages": {
                    "params": ["self", "sequence_id", "num_tokens"],
                    "returns": "List[int]",
                },
                "allocate_pages_for_sequences": {
                    "params": ["self", "sequence_ids", "num_tokens"],
                    "returns": "List[List[int]]",
                },
                "grow_sequence_pages": {
                    "params": ["self", "sequence_id", "additional_tokens"],
                    "returns": "List[int]",
                },
                "grow_pages_for_sequences": {
                    "params": ["self", "sequence_ids", "additional_tokens"],
                    "returns": "List[List[int]]",
                },
                "extend_pages_for_sequence": {
                    "params": ["self", "sequence_id", "new_total_tokens"],
                    "returns": "int",
                },
                "rebuild_page_table": {
                    "params": ["self", "sequence_ids"],
                    "returns": "torch.Tensor",
                },
                "clear_page_table": {
                    "params": ["self"],
                    "returns": "None",
                },
                "reset_allocations": {
                    "params": ["self"],
                    "returns": "None",
                },
                "free_pages_for_sequences": {
                    "params": ["self", "sequence_ids"],
                    "returns": "None",
                },
                "get_stats": {
                    "params": ["self"],
                    "returns": "GPUPagedKVStats",
                },
                "get_kv_tensors": {
                    "params": ["self"],
                    "returns": "Tuple[torch.Tensor, Optional[torch.Tensor]]",
                },
                "get_layer_kv_with_page_table": {
                    "params": ["self", "layer_idx"],
                    "returns": None,
                },
                "update_layer_decode_new_token": {
                    "params": ["self", "*args", "**kwargs"],
                    "returns": None,
                },
                "get_page_table_version": {
                    "params": ["self"],
                    "returns": "int",
                },
                "config": {
                    "params": ["self"],
                    "returns": "GPUPagedKVConfig",
                },
                "device": {
                    "params": ["self"],
                    "returns": None,
                },
                "copy_kv_to_tensor": {
                    "params": ["self", "sequence_id"],
                    "returns": "torch.Tensor",
                },
                "copy_tensor_to_kv": {
                    "params": ["self", "sequence_id", "k_tensor"],
                    "returns": "None",
                },
                "get_context_kv_page_ptrs": {
                    "params": ["self", "*args", "**kwargs"],
                    "returns": None,
                },
                "get_sequence_layer_page_pointers": {
                    "params": ["self", "*args", "**kwargs"],
                    "returns": None,
                },
                "export_layer_page_pointer_table": {
                    "params": ["self", "*args", "**kwargs"],
                    "returns": None,
                },
                "export_active_sequence_page_counts": {
                    "params": ["self"],
                    "returns": "torch.Tensor",
                },
                "get_padded_3d_page_pointers": {
                    "params": ["self", "*args", "**kwargs"],
                    "returns": None,
                },
                "assert_mirrored_state": {
                    "params": ["self", "op_name", "sequence_ids"],
                    "returns": "None",
                },
                # GPU page-key dedup for DSA. The keys argument is
                # DualPoolPageKeys, never a plain row list: the two pools are
                # separate Host KV regions, so one pool's Host page id says
                # nothing about the other's.
                "count_new_shared_pages": {
                    "params": [
                        "self",
                        "sequence_ids",
                        "num_tokens",
                        "page_keys_by_sequence",
                    ],
                    "returns": "int",
                },
                "allocate_pages_for_sequences_with_page_keys": {
                    "params": [
                        "self",
                        "sequence_ids",
                        "num_tokens",
                        "page_keys_by_sequence",
                    ],
                    "returns": "Dict[int, List[int]]",
                },
                "get_prefix_gpu_share_stats": {
                    "params": ["self"],
                    "returns": "PrefixGPUShareStats",
                },
                "has_shared_pages": {
                    "params": ["self"],
                    "returns": "bool",
                },
                "page_table_gpu_table": {
                    "params": ["self"],
                    "returns": None,
                },
                "page_table_slot_index_tensor": {
                    "params": ["self"],
                    "returns": None,
                },
                "page_table_slot_order": {
                    "params": ["self"],
                    "returns": None,
                },
            },
        },
        "DualPoolPageKeys": {
            "kind": "class",
            "bases": [],
            "fields": ["primary", "auxiliary"],
            "members": {},
            "public_methods": ["from_rows"],
            "methods": {
                "from_rows": {
                    "params": ["cls", "primary", "auxiliary"],
                    "returns": "'DualPoolPageKeys'",
                },
            },
        },
    },
    "batchgen/kv_cache/gpu_paged_kv_manager.py": {
        "GPUPagedKVCacheManager": {
            "kind": "class",
            "bases": [],
            "fields": [],
            "members": {},
            "public_methods": [
                "allocate_pages",
                "allocate_pages_for_sequences",
                "allocate_pages_for_sequences_with_page_keys",
                "allocated_sequence_ids",
                "append_layer_prefill_suffix_tokens",
                "assert_pool_mapped",
                "capacity_snapshot",
                "clear_load_skip_leading_pages",
                "clear_page_table",
                "copy_kv_to_tensor",
                "copy_tensor_to_kv",
                "count_exclusive_gpu_pages",
                "count_mapped_leading_shared_pages",
                "count_new_shared_pages",
                "decode_write_targets",
                "destroy",
                "ensure_cuda_graph_page_table",
                "export_active_sequence_page_counts",
                "export_cpu_page_table",
                "export_layer_page_pointer_table",
                "export_sequence_page_counts",
                "extend_pages_for_sequence",
                "extend_pages_for_sequences",
                "free_page_count",
                "free_page_count_fast",
                "free_pages_for_sequences",
                "geometry",
                "get_active_page_table",
                "get_context_kv_page_ptrs",
                "get_cuda_graph_page_table",
                "get_cuda_graph_page_table_state",
                "get_cuda_graph_page_table_storage",
                "get_flat_2d_page_pointers_for_sequences",
                "get_kv_tensors",
                "get_layer_kv_cache",
                "get_layer_kv_with_page_table",
                "get_layer_kv_with_scoring_page_table",
                "get_load_skip_leading_pages",
                "get_padded_3d_page_pointers",
                "get_padded_3d_page_pointers_for_sequences",
                "get_page_table_version",
                "get_prefix_gpu_share_stats",
                "get_sequence_layer_page_pointers",
                "get_stats",
                "grow_pages_for_sequences",
                "grow_sequence_pages",
                "has_sequence",
                "has_shared_page_keys",
                "initialize",
                "is_initialized",
                "is_shared_page_key_mapped",
                "kv_ownership",
                "kv_ownership_rank",
                "owned_host_page_rows",
                "page_table_gpu_table",
                "page_table_slot_index_tensor",
                "page_table_slot_order",
                "pool_is_mapped",
                "prepare_decode_token_write_plan",
                "prepare_prefill_suffix_append",
                "rebuild_page_table",
                "reset_allocations",
                "resolve_physical_layer",
                "trim_sequence_pages",
                "update_layer_decode_new_token",
                "update_layer_decode_tokens",
                "uses_fixed_address_pool",
                "uses_logical_layer_mapping",
                "zero_length_pad_page",
            ],
            "methods": {
                "update_layer_decode_tokens": {
                    "params": [
                        "self",
                        "k_tensor",
                        "v_tensor",
                        "layer_idx",
                        "slot_indices",
                        "token_start_positions",
                        "token_indices",
                        "valid_token_widths",
                        "num_valid_tokens",
                        "scale_tensor",
                        "prepared_write_plan"
                    ],
                    "returns": "None"
                },

                "free_page_count_fast": {
                    "params": ["self"],
                    "returns": "int",
                },
                "count_exclusive_gpu_pages": {
                    "params": ["self", "seq_id"],
                    "returns": "int",
                },
                "initialize": {
                    "params": ["self"],
                    "returns": "None",
                },
                "uses_fixed_address_pool": {
                    "params": ["self"],
                    "returns": "bool",
                },
                "pool_is_mapped": {
                    "params": ["self"],
                    "returns": "bool",
                },
                "assert_pool_mapped": {
                    "params": ["self", "context"],
                    "returns": "None",
                },
                "capacity_snapshot": {
                    "params": ["self"],
                    "returns": None,
                },
                "destroy": {
                    "params": ["self", "empty_cuda_cache"],
                    "returns": "None",
                },
                "allocate_pages": {
                    "params": ["self", "sequence_id", "num_tokens"],
                    "returns": "List[int]",
                },
                "allocate_pages_for_sequences": {
                    "params": ["self", "sequence_ids", "num_tokens"],
                    "returns": "Dict[int, List[int]]",
                },
                "count_new_shared_pages": {
                    "params": [
                        "self",
                        "sequence_ids",
                        "num_tokens",
                        "page_keys_by_sequence",
                    ],
                    "returns": "int",
                },
                # Added for shared-prefix-aware admission: decode admission
                # must charge a row only for the pages its pool does NOT
                # already hold, so it needs a read-only "how much of this page
                # table is already mapped" query.
                "count_mapped_leading_shared_pages": {
                    "params": ["self", "page_keys"],
                    "returns": "int",
                },
                # A caller that reserves pages a row will WRITE proves the
                # write head is private before handing the key in.
                "is_shared_page_key_mapped": {
                    "params": ["self", "page_key"],
                    "returns": "bool",
                },
                "allocate_pages_for_sequences_with_page_keys": {
                    "params": [
                        "self",
                        "sequence_ids",
                        "num_tokens",
                        "page_keys_by_sequence",
                    ],
                    "returns": "Dict[int, List[int]]",
                },
                "grow_sequence_pages": {
                    "params": ["self", "sequence_id", "num_pages"],
                    "returns": "List[int]",
                },
                "grow_pages_for_sequences": {
                    "params": ["self", "sequence_ids", "num_pages"],
                    "returns": "Dict[int, List[int]]",
                },
                "prepare_prefill_suffix_append": {
                    "params": [
                        "self",
                        "sequence_ids",
                        "prefix_lens",
                        "suffix_lens",
                        "rebuild_page_table",
                    ],
                    "returns": "GPUPagedKVSuffixAppendPlan",
                },
                "append_layer_prefill_suffix_tokens": {
                    "params": [
                        "self",
                        "k_tensor",
                        "v_tensor",
                        "append_plan",
                        "layer_idx",
                    ],
                    "returns": "None",
                },
                "clear_page_table": {
                    "params": ["self"],
                    "returns": "None",
                },
                "reset_allocations": {
                    "params": ["self"],
                    "returns": "None",
                },
                "rebuild_page_table": {
                    "params": ["self", "sequence_ids"],
                    "returns": "torch.Tensor",
                },
                "free_pages_for_sequences": {
                    "params": ["self", "sequence_ids"],
                    "returns": "None",
                },
                "get_context_kv_page_ptrs": {
                    "params": ["self", "sequence_id", "layer_idx", "context_length"],
                    "returns": "Tuple[List[int], Optional[List[int]]]",
                },
                "get_sequence_layer_page_pointers": {
                    "params": ["self", "sequence_id", "layer_idx"],
                    "returns": "Tuple[List[int], Optional[List[int]]]",
                },
                "update_layer_decode_new_token": {
                    "params": [
                        "self",
                        "k_tensor",
                        "v_tensor",
                        "sequence_lengths",
                        "layer_idx",
                        "batch_slice",
                        "slot_indices",
                    ],
                    "returns": "None",
                },
                "get_layer_kv_cache": {
                    "params": ["self", "layer_idx"],
                    "returns": "Tuple[torch.Tensor, Optional[torch.Tensor]]",
                },
                "get_layer_kv_with_page_table": {
                    "params": ["self", "layer_idx"],
                    "returns": "Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]",
                },
                "get_page_table_version": {
                    "params": ["self"],
                    "returns": "int",
                },
                "get_cuda_graph_page_table": {
                    "params": ["self"],
                    "returns": "torch.Tensor",
                },
                "get_cuda_graph_page_table_storage": {
                    "params": ["self"],
                    "returns": "torch.Tensor",
                },
                "ensure_cuda_graph_page_table": {
                    "params": ["self", "sequence_ids"],
                    "returns": "torch.Tensor",
                },
                "get_cuda_graph_page_table_state": {
                    "params": ["self"],
                    "returns": "CUDAGraphPageTableState",
                },
                "get_kv_tensors": {
                    "params": ["self"],
                    "returns": "Tuple[torch.Tensor, Optional[torch.Tensor]]",
                },
                "get_stats": {
                    "params": ["self"],
                    "returns": "GPUPagedKVStats",
                },
                "get_prefix_gpu_share_stats": {
                    "params": ["self"],
                    "returns": "PrefixGPUShareStats",
                },
                "copy_kv_to_tensor": {
                    "params": ["self", "sequence_id"],
                    "returns": "torch.Tensor",
                },
                "copy_tensor_to_kv": {
                    "params": ["self", "sequence_id", "k_tensor"],
                    "returns": "None",
                },
                "is_initialized": {
                    "params": ["self"],
                    "returns": "bool",
                },
                "uses_logical_layer_mapping": {
                    "params": ["self"],
                    "returns": "bool",
                },
                "resolve_physical_layer": {
                    "params": ["self", "logical_layer_id"],
                    "returns": "int",
                },
                "export_layer_page_pointer_table": {
                    "params": ["self"],
                    "returns": "Tuple[torch.Tensor, Optional[torch.Tensor]]",
                },
                "export_active_sequence_page_counts": {
                    "params": ["self"],
                    "returns": "torch.Tensor",
                },
                "get_padded_3d_page_pointers": {
                    "params": ["self"],
                    "returns": "Tuple[torch.Tensor, Optional[torch.Tensor]]",
                },
                "extend_pages_for_sequence": {
                    "params": ["self", "sequence_id", "new_total_tokens"],
                    "returns": "int",
                },
                "allocated_sequence_ids": {
                    "params": ["self"],
                    "returns": "set[int]",
                },
                "free_page_count": {
                    "params": ["self"],
                    "returns": "int",
                },
                "has_sequence": {
                    "params": ["self", "sequence_id"],
                    "returns": "bool",
                },
                "has_shared_page_keys": {
                    "params": ["self"],
                    "returns": "bool",
                },
                "page_table_gpu_table": {
                    "params": ["self"],
                    "returns": "Optional[torch.Tensor]",
                },
                "page_table_slot_index_tensor": {
                    "params": ["self"],
                    "returns": "Optional[torch.Tensor]",
                },
                "page_table_slot_order": {
                    "params": ["self"],
                    "returns": "Optional[List[int]]",
                },
                "prepare_decode_token_write_plan": {
                    "params": [
                        "self",
                        "slot_indices",
                        "token_start_positions",
                        "batch",
                        "width",
                        "token_indices",
                        "valid_token_widths",
                        "num_valid_tokens"
                    ],
                    "returns": "DecodeTokenWritePlan"
                },
                "get_layer_kv_with_scoring_page_table": {
                    "params": [
                        "self",
                        "layer_idx"
                    ],
                    "returns": "Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]"
                },
                "export_cpu_page_table": {
                    "params": [
                        "self",
                        "sequence_ids"
                    ],
                    "returns": "torch.Tensor"
                },
                "get_active_page_table": {
                    "params": [
                        "self",
                        "sequence_ids"
                    ],
                    "returns": "torch.Tensor"
                },
            },
        },
        "GPUPagedKVConfig": {
            "kind": "class",
            "bases": [],
            "fields": [
                "num_layers",
                "num_pages",
                "page_size_tokens",
                "num_k_heads",
                "k_head_dim",
                "num_v_heads",
                "v_head_dim",
                "kv_dtype",
                "cuda_graph_max_pages_per_sequence",
                "cuda_graph_max_slots",
                "logical_to_physical_layer",
                "max_model_len",
                "prefill_pool_dtype",
            ],
            "members": {},
            "public_methods": ["from_device_config", "from_engine", "has_v_cache"],
            "methods": {
                "from_device_config": {
                    "params": ["cls", "device_config", "model_config", "kv_dtype"],
                    "returns": "'GPUPagedKVConfig'",
                },
                "from_engine": {
                    "params": ["cls", "engine_config", "model_config"],
                    "returns": "'GPUPagedKVConfig'",
                },
                "has_v_cache": {
                    "params": ["self"],
                    "returns": "bool",
                },
            },
        },
        "GPUPagedKVStats": {
            "kind": "class",
            "bases": [],
            "fields": [
                "num_total_pages",
                "num_free_pages",
                "num_used_pages",
                "num_total_pages_allocated",
            ],
            "members": {},
            "public_methods": [],
            "methods": {},
        },
    },
    "batchgen/kv_cache/host_kv_mananger_config.py": {
        "apply_page_format": {
            "kind": "function",
            "params": ["config", "page_format"],
            "returns": "None",
        },
        "build_gpu_kv_config": {
            "kind": "function",
            "params": ["model_name", "sequence_tokens", "kv_dtype", "primary_kv_layout"],
            "returns": "GPUPagedKVConfig",
        },
        "build_gpu_kv_config_fixed_size": {
            "kind": "function",
            "params": ["model_name", "gpu_kv_cache_size_gb", "page_size_tokens", "kv_dtype", "primary_kv_layout"],
            "returns": "'GPUPagedKVConfig'",
        },
        "build_host_kv_config": {
            "kind": "function",
            "params": ["model_name", "host_kv_cache_size", "shm_name", "kv_dtype", "primary_kv_layout"],
            "returns": "Any",
        },
        "build_host_kv_worker_view": {
            "kind": "function",
            "params": ["core_engine_module", "config"],
            "returns": "Any",
        },
        "is_dsa_model": {
            "kind": "function",
            "params": ["model_name"],
            "returns": "bool",
        },
    },
}

# Named in the module's public surface but deliberately NOT pinned, and why:
SKIPPED = {
    "gpu_kv_kernels.run_paged_kv_token_update": "re-export; signature owned by batchgen_kernels",
    "gpu_kv_kernels.run_paged_kv_token_update_fused": "re-export; signature owned by batchgen_kernels",
    "KDAStateGPUConfig / KDAStateGPUManager": "slated to relocate",
}


# ---------------------------------------------------------------------------
# AST harness.  Duplicated verbatim in every tests/contracts/test_pin_*.py so
# that each pin file stands alone: reading one file tells you the whole frozen
# surface of one module, with no shared helper to chase.
# ---------------------------------------------------------------------------

def _params(fn) -> list:
    a = fn.args
    names = [p.arg for p in a.posonlyargs] + [p.arg for p in a.args]
    if a.vararg:
        names.append("*" + a.vararg.arg)
    names += [p.arg for p in a.kwonlyargs]
    if a.kwarg:
        names.append("**" + a.kwarg.arg)
    return names


def _returns(fn):
    return ast.unparse(fn.returns) if fn.returns is not None else None


def _class_actual(node: ast.ClassDef) -> dict:
    methods = {
        m.name: {"params": _params(m), "returns": _returns(m)}
        for m in node.body
        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not m.name.startswith("_")
    }
    return {
        "kind": "class",
        "bases": [ast.unparse(b) for b in node.bases],
        "fields": [
            m.target.id
            for m in node.body
            if isinstance(m, ast.AnnAssign)
            and isinstance(m.target, ast.Name)
            and not m.target.id.startswith("_")
        ],
        "members": {
            m.targets[0].id: ast.unparse(m.value)
            for m in node.body
            if isinstance(m, ast.Assign)
            and len(m.targets) == 1
            and isinstance(m.targets[0], ast.Name)
            and not m.targets[0].id.startswith("_")
        },
        "public_methods": sorted(methods),
        "methods": methods,
    }


def _actual(rel: str) -> dict:
    tree = ast.parse((REPO / rel).read_text())
    out: dict = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            out.setdefault(node.name, _class_actual(node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.setdefault(
                node.name,
                {
                    "kind": "function",
                    "params": _params(node),
                    "returns": _returns(node),
                },
            )
    return out


ACTUAL = {rel: _actual(rel) for rel in PINS}

_RULE = (
    "A pinned signature changed.  If that is intended, update this pin in "
    "the SAME pull request and say why in the PR description."
)


def test_every_pinned_symbol_is_still_defined_in_its_file():
    missing = [
        "%s::%s" % (rel, name)
        for rel, syms in PINS.items()
        for name in syms
        if name not in ACTUAL[rel]
    ]
    assert not missing, "pinned symbols are gone: %r\n%s" % (
        missing,
        _RULE,
    )


def test_pinned_kinds_and_base_classes_are_unchanged():
    bad = []
    for rel, syms in PINS.items():
        for name, pin in syms.items():
            got = ACTUAL[rel].get(name)
            if got is None:
                continue
            if got["kind"] != pin["kind"]:
                bad.append(
                    "%s::%s kind %s -> %s" % (rel, name, pin["kind"], got["kind"])
                )
            elif pin["kind"] == "class" and got["bases"] != pin["bases"]:
                bad.append(
                    "%s::%s bases %r -> %r"
                    % (rel, name, pin["bases"], got["bases"])
                )
    assert not bad, "%r\n%s" % (bad, _RULE)


def test_pinned_class_surfaces_are_unchanged():
    """Public method names, annotated field names, and enum/class members."""
    bad = []
    for rel, syms in PINS.items():
        for name, pin in syms.items():
            if pin["kind"] != "class":
                continue
            got = ACTUAL[rel].get(name)
            if got is None or got["kind"] != "class":
                continue
            for key in ("public_methods", "fields", "members"):
                if got[key] != pin[key]:
                    added = sorted(set(got[key]) - set(pin[key]))
                    removed = sorted(set(pin[key]) - set(got[key]))
                    bad.append(
                        "%s::%s %s added=%r removed=%r"
                        % (rel, name, key, added, removed)
                    )
    assert not bad, "%r\n%s" % (bad, _RULE)


def test_pinned_signatures_are_unchanged():
    """Parameter name tuples and unparsed return annotations."""
    bad = []
    for rel, syms in PINS.items():
        for name, pin in syms.items():
            got = ACTUAL[rel].get(name)
            if got is None or got["kind"] != pin["kind"]:
                continue
            if pin["kind"] == "function":
                pairs = [("", pin, got)]
            else:
                pairs = [
                    (".%s" % m, spec, got["methods"][m])
                    for m, spec in pin["methods"].items()
                    if m in got["methods"]
                ]
            for suffix, want, have in pairs:
                if have["params"] != want["params"]:
                    bad.append(
                        "%s::%s%s params %r -> %r"
                        % (rel, name, suffix, want["params"], have["params"])
                    )
                if have["returns"] != want["returns"]:
                    bad.append(
                        "%s::%s%s returns %r -> %r"
                        % (rel, name, suffix, want["returns"], have["returns"])
                    )
    assert not bad, "%r\n%s" % (bad, _RULE)
