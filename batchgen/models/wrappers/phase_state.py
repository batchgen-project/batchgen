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

"""Compatibility imports for model wrappers sharing the process phase state."""

from batchgen.contracts.phase_state import (
    PHASE_STATE_FIELDS,
    DebugState,
    DecodeEntryBinding,
    KVAppendBinding,
    ModelPhaseState,
    PhaseFlag,
    PrefillPoolBinding,
    PrepackMetadata,
    StepMetadata,
    bind_debug,
    bind_decode_entry,
    bind_kv_append,
    bind_phase,
    bind_prefill_pool,
    bind_prepack,
    bind_step,
    claim_process_phase_state,
    get_phase_state,
    materialized_prefix_host_pages,
    release_process_phase_state,
    restore_saved_state,
)

__all__ = [
    "PHASE_STATE_FIELDS",
    "DebugState",
    "DecodeEntryBinding",
    "KVAppendBinding",
    "ModelPhaseState",
    "PhaseFlag",
    "PrefillPoolBinding",
    "PrepackMetadata",
    "StepMetadata",
    "bind_debug",
    "bind_decode_entry",
    "bind_kv_append",
    "bind_phase",
    "bind_prefill_pool",
    "bind_prepack",
    "bind_step",
    "claim_process_phase_state",
    "get_phase_state",
    "materialized_prefix_host_pages",
    "release_process_phase_state",
    "restore_saved_state",
]
