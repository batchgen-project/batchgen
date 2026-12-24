"""Host-owned target features and tokens, independent of device row membership.

Responsibility: Keep captured target features available across row changes.
Owns: Host buffers, prefix entries and per-sequence cursors.
Depends on: Capture contracts and PyTorch tensors.
Out of scope: Draft generation and scheduler policy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from contextlib import contextmanager
from collections import OrderedDict

import torch

from batchgen.contracts.spec_algorithm import CaptureSpec, CapturedHiddenStates
from batchgen.sequence.multimodal import digest_bytes

MODULE_CONTRACT = {
    "purpose": "Retain committed target features on the host across phase changes and GPU eviction.",
    "state_lifetime": "process",
    "owned_mutable_state": ("SpecHiddenTapStore.entries", "SpecHiddenTapStore.staging",
                            "SpecHiddenTapStore.prefixes", "SpecTapEntry._buffers"),
    "allowed_collaborators": ("batchgen.contracts.spec_algorithm", "batchgen.sequence.multimodal"),
}


def _copy_host_bytes(destination, source):
    """Copy CPU tensors without entering PyTorch's parallel copy kernels.

    The extra unit-stride byte axis preserves arbitrary source/destination
    strides and supports dtypes NumPy cannot represent, including BF16.
    In particular, do not materialize a strided source with contiguous():
    that would reintroduce the CPU thread-pool copy we are avoiding.
    """
    destination.unsqueeze(-1).view(torch.uint8).numpy()[...] = (
        source.detach().unsqueeze(-1).view(torch.uint8).numpy()
    )


def _update_anchor(history, layer, latest):
    """Keep one owned row independent of the reusable staging slot."""
    existing = history.get(layer)
    if existing is not None and existing.shape == latest.shape and existing.dtype == latest.dtype:
        _copy_host_bytes(existing, latest)
    else:
        history[layer] = latest.clone()


@dataclass
class SpecTapEntry:
    # History is necessary to rebuild disposable autoregressive draft KV.
    hidden_history: dict[int, torch.Tensor]
    input_ids: torch.Tensor
    last_token: int
    selections: dict[int, torch.Tensor] = field(default_factory=dict)
    capture_spec: CaptureSpec | None = None
    image_digest: bytes | None = None
    _buffers: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    @torch.inference_mode()
    def append(self, key, prefix, suffix):
        """Append at a host cursor; geometric growth amortizes history copies.

        Public histories remain logical-length views. Prefix snapshots own
        their storage, and no append overwrites a previously committed token.
        """
        if prefix.dtype != suffix.dtype or prefix.shape[1:] != suffix.shape[1:]:
            raise ValueError("appended target history must preserve dtype and shape")
        start, end = prefix.shape[0], prefix.shape[0] + suffix.shape[0]
        buffer = self._buffers.get(key)
        host = prefix.device.type == suffix.device.type == "cpu"
        if buffer is None or buffer.shape[0] < end:
            capacity = max(1, start)
            while capacity < end:
                capacity *= 2
            buffer = prefix.new_empty((capacity, *prefix.shape[1:]))
            if start:
                if host and buffer.device.type == "cpu":
                    _copy_host_bytes(buffer[:start], prefix)
                else:
                    buffer[:start].copy_(prefix)
            self._buffers[key] = buffer
        if suffix.shape[0]:
            if host and buffer.device.type == "cpu":
                _copy_host_bytes(buffer[start:end], suffix)
            else:
                buffer[start:end].copy_(suffix)
        return buffer[:end]

    @property
    def hidden_taps(self):
        return {layer: values[-1] for layer, values in self.hidden_history.items()}


class SpecHiddenTapStore:
    def __init__(self, capture_layer_indices=(), *, capture_spec=None, prefix_capacity_bytes=256 << 20,
                 retain_hidden_history: bool = True, retain_selection_history: bool = True):
        self.capture_spec = capture_spec or CaptureSpec(tuple(capture_layer_indices))
        if capture_layer_indices and tuple(capture_layer_indices) != self.capture_spec.target_layer_ids:
            raise ValueError("store capture layer order differs from capture spec")
        self.capture_layer_indices = self.capture_spec.target_layer_ids
        self.retain_hidden_history = bool(retain_hidden_history)
        self.retain_selection_history = bool(retain_selection_history)
        self.entries: dict[str, SpecTapEntry] = {}
        self.staging = None
        self._staging_busy = set()
        self._staging_leases = {}
        self._staging_signature = None
        # A prefix hit is valid only when both KV and target features exist.
        # This disposable CPU cache has no sequence ownership; its eviction
        # makes subsequent composite lookups miss, just like KV eviction.
        self.prefixes = OrderedDict()
        self.prefix_capacity_bytes = prefix_capacity_bytes

    def configure_retention(self, *, retain_hidden_history: bool, retain_selection_history: bool):
        if (self.retain_hidden_history == retain_hidden_history
                and self.retain_selection_history == retain_selection_history):
            return
        if self.entries or self.prefixes or self.staging is not None or self._staging_signature is not None:
            raise RuntimeError("cannot change retention with stored entries, prefixes, or reserved staging")
        self.retain_hidden_history = retain_hidden_history
        self.retain_selection_history = retain_selection_history

    def _validate_spec(self, supplied):
        if supplied is None and self.capture_spec == CaptureSpec(self.capture_layer_indices):
            return
        if supplied != self.capture_spec:
            raise ValueError("hidden capture spec mismatch: layers, stream, width or provenance")

    def _validate_taps(self, taps):
        self._validate_spec(getattr(taps, "capture_spec", None))
        if set(taps) != set(self.capture_layer_indices):
            raise ValueError("hidden taps must cover every configured target layer")
        if any(t.ndim < 2 for t in taps.values()):
            raise ValueError("hidden taps require token and feature dimensions")
        if self.capture_spec.hidden_width is not None and any(t.shape[-1] != self.capture_spec.hidden_width for t in taps.values()):
            raise ValueError("hidden tap width differs from capture spec")

    def _validate_entry(self, entry):
        self._validate_spec(entry.capture_spec)
        if set(entry.hidden_history) != set(self.capture_layer_indices):
            raise ValueError("stored capture layers differ from capture spec")
        length = entry.input_ids.numel()
        if entry.input_ids.ndim != 1 or not length:
            raise ValueError("stored input IDs must be a nonempty vector")
        for t in entry.hidden_history.values():
            if t.ndim < 2 or not t.shape[0]:
                raise ValueError("stored hidden taps require nonempty token and feature dimensions")
            if t.shape[0] != length and (self.retain_hidden_history or t.shape[0] != 1):
                raise ValueError("stored hidden history length disagrees with tokens and retention policy")
        if self.capture_spec.hidden_width is not None and any(t.shape[-1] != self.capture_spec.hidden_width for t in entry.hidden_history.values()):
            raise ValueError("stored hidden width differs from capture spec")
        for sel in entry.selections.values():
            if sel.ndim != 2 or not sel.shape[0] or not sel.shape[1]:
                raise ValueError("stored selections require nonempty 2D token-by-topk shape")
            if sel.shape[0] != length and (self.retain_selection_history or sel.shape[0] != 1):
                raise ValueError("stored selection history length disagrees with tokens and retention policy")

    def remember_prefix(self, seq_uuid):
        entry = self.entries[seq_uuid]
        self._validate_entry(entry)
        key = tuple(entry.input_ids)
        # Python integer keys, never device scalars; this is prefill/retirement.
        key = tuple(int(token) for token in key)
        if entry.image_digest is not None:
            key = (entry.image_digest, *key)
        size = sum(t.numel() * t.element_size() for t in
                   (entry.input_ids, *entry.hidden_history.values(), *entry.selections.values()))
        if size > self.prefix_capacity_bytes:
            return
        # Store only logical bytes: retaining cursor-buffer views would charge
        # their lengths while keeping the larger backing allocations alive.
        snapshot = SpecTapEntry({layer: value.clone() for layer, value in entry.hidden_history.items()},
                                entry.input_ids.clone(), entry.last_token,
                                {layer: value.clone() for layer, value in entry.selections.items()}, entry.capture_spec, entry.image_digest)
        self.prefixes.pop(key, None)
        self.prefixes[key] = (snapshot, size)
        while sum(size for _, size in self.prefixes.values()) > self.prefix_capacity_bytes:
            self.prefixes.popitem(last=False)

    def seed_prefix(self, seq_uuid, prompt_tokens, *, image_digest=None):
        """Return the longest host-feature prefix eligible for a KV lookup."""
        best, best_length = None, 0
        candidates = [entry for entry, _ in self.prefixes.values()] + list(self.entries.values())
        prompt = torch.as_tensor(prompt_tokens, dtype=torch.int64, device="cpu")
        for entry in candidates:
            if entry.image_digest != image_digest:
                continue
            self._validate_entry(entry)
            length = min(prompt.numel(), entry.input_ids.numel())
            different = (prompt[:length] != entry.input_ids[:length]).nonzero()
            common = int(different[0, 0]) if different.numel() else length
            # A single tap represents only the final position of this entry.
            if (not self.retain_hidden_history and common < entry.input_ids.numel()
                    and any(t.shape[0] == 1 for t in entry.hidden_history.values())):
                continue
            if common > best_length:
                best, best_length = entry, common
        if best_length:
            sel = (
                {layer: values.clone() for layer, values in best.selections.items()}
                if not self.retain_selection_history and best_length == best.input_ids.numel()
                else ({layer: values[:best_length].clone() for layer, values in best.selections.items()}
                      if self.retain_selection_history else {})
            )
            taps = {}
            for layer, values in best.hidden_history.items():
                if self.retain_hidden_history:
                    taps[layer] = values[:best_length].clone()
                elif values.shape[0] == 1:
                    taps[layer] = values.clone()
                else:
                    taps[layer] = values[best_length - 1:best_length].clone()
            self.entries[seq_uuid] = SpecTapEntry(
                taps,
                best.input_ids[:best_length].clone(), int(prompt[best_length - 1]),
                sel,
                best.capture_spec, image_digest,
            )
        return best_length

    def mirror_payload(self, seq_uuids):
        return {uuid: self.entries[uuid] for uuid in seq_uuids if uuid in self.entries}

    def adopt_mirror(self, entries):
        for uuid, entry in entries.items():
            self._validate_entry(entry)
            if any(t.device.type != "cpu" for t in
                   (entry.input_ids, *entry.hidden_history.values(), *entry.selections.values())):
                raise ValueError("mirrored speculative histories must be host authoritative")
            self.entries[uuid] = entry

    def capture(self, seq_uuid, hidden_taps, input_ids, last_token, *, start=0):
        """Publish a prefill segment at a phase boundary, excluding padding.

        These copies are deliberately synchronous at prefill retirement. Decode
        uses stage/retire below and never copies device tensors synchronously.
        """
        if not self.capture_layer_indices:
            return
        self._validate_taps(hidden_taps)
        ids = input_ids.detach().to(device="cpu", dtype=torch.int64).clone().reshape(-1)
        if not ids.numel() or any(t.shape[0] != ids.numel() for t in hidden_taps.values()):
            raise ValueError("prefill features and tokens must have matching nonempty lengths")
        taps = {layer: (tensor if self.retain_hidden_history else tensor[-1:]).detach().to(device="cpu").clone()
                for layer, tensor in hidden_taps.items()}
        if start:
            old = self.entries[seq_uuid]
            self._validate_entry(old)
            if start < 0 or old.input_ids.numel() < start or (
                self.retain_hidden_history and any(t.shape[0] < start for t in old.hidden_history.values())
            ):
                raise ValueError("prefill capture leaves a gap in host target history")
            ids = torch.cat((old.input_ids[:start], ids))
            if self.retain_hidden_history:
                taps = {layer: torch.cat((old.hidden_history[layer][:start], tensor))
                        for layer, tensor in taps.items()}
        self.entries[seq_uuid] = SpecTapEntry(taps, ids, int(last_token), capture_spec=self.capture_spec)

    def set_last_token(self, seq_uuid, token):
        self.entries[seq_uuid].last_token = int(token)

    @contextmanager
    def prefill_capture(self, model, capture_factory, rows, input_ids, *, sequence_for=None):
        """rows = (uuid, flat start, flat end, absolute context start)."""
        if not self.capture_layer_indices:
            yield
            return
        capture_request = (self.capture_layer_indices if self.capture_spec == CaptureSpec(self.capture_layer_indices)
                           else self.capture_spec)
        with capture_factory(model, capture_request) as taps:
            yield
        self._validate_taps(taps)
        ids = input_ids.detach().to(device="cpu").reshape(-1)
        n = ids.numel()
        flat = {}
        for layer, value in taps.items():
            # Standard residuals [B,S,H], HY4 carriers [T,4,H].
            if value.numel() % n:
                raise ValueError("captured prefill features do not cover the input rows")
            if value.shape[-2] == 4 and (value.ndim == 4 or (value.ndim == 3 and value.shape[0] == n)):
                flat[layer] = value.reshape(n, 4, value.shape[-1])
            else:
                flat[layer] = value.reshape(n, value.shape[-1])
        for uuid, first, end, start in rows:
            old_selections = {} if start == 0 else self.entries[uuid].selections
            missing = old_selections.keys() - getattr(taps, "selections", {}).keys()
            if missing:
                raise ValueError(f"prefill continuation omitted sparse selection layers: {sorted(missing)}")
            self.capture(uuid, CapturedHiddenStates({layer: value[first:end] for layer, value in flat.items()},
                                                   capture_spec=self.capture_spec),
                         ids[first:end], int(ids[end - 1]), start=start)
            if sequence_for is not None:
                self.entries[uuid].image_digest = digest_bytes(sequence_for(uuid))
            for layer, (selected, key_slots, causal_starts) in getattr(taps, "selections", {}).items():
                selected = selected.detach().to(device="cpu")[first:end].clone()
                if causal_starts is not None:
                    starts = causal_starts.detach().to(device="cpu")[first:end]
                    if key_slots is None:
                        selected = torch.where(selected >= 0, selected - starts[:, None], -1)
                    else:
                        # Each pooled request has its own contiguous key slice,
                        # including its cached prefix. Shared physical slots may
                        # occur again in another request's slice. Invert only this
                        # request so sibling offsets cannot overwrite its history.
                        # starts is host metadata at this retired prefill boundary.
                        req_start = int(starts[0])
                        req_end = req_start + start + end - first
                        slots = key_slots.detach().to(device="cpu")[req_start:req_end]
                        size = int(slots.max()) + 1 if slots.numel() else 0
                        inverse = torch.full((size + 1,), -1, dtype=torch.int64)
                        inverse[slots.long()] = torch.arange(slots.numel())
                        in_range = (selected >= 0) & (selected < size)
                        logical = inverse[torch.where(in_range, selected.long(), size)]
                        context = start + torch.arange(end - first) + 1
                        selected = torch.where(in_range & (logical >= 0) & (logical < context[:, None]),
                                               logical, -1).to(selected.dtype)
                topk_width = getattr(model.config, "index_topk", selected.shape[1])
                if selected.shape[1] > topk_width:
                    raise ValueError("captured selection exceeds model index_topk")
                selected = torch.nn.functional.pad(selected, (0, topk_width - selected.shape[1]), value=-1)
                if not self.retain_selection_history:
                    self.entries[uuid].selections[layer] = selected[-1:].clone()
                    continue
                if start:
                    prefix = old_selections.get(layer)
                    if prefix is None:
                        if start > selected.shape[1]:
                            raise ValueError("native draft history omitted sparse prefix selections")
                        keys = torch.arange(selected.shape[1], dtype=selected.dtype)[None]
                        prefix = torch.where(keys <= torch.arange(start)[:, None], keys, -1)
                    selected = torch.cat((prefix[:start], selected))
                self.entries[uuid].selections[layer] = selected

    def restore(self, seq_uuids, *, device, include_ids=True):
        """Rebuild padded history only at a retired membership boundary."""
        if not self.retain_hidden_history:
            raise RuntimeError("cannot restore full hidden history when store retains anchor taps only")
        entries = [self.entries[uuid] for uuid in seq_uuids]
        if not entries:
            return {}, torch.empty((0, 0), dtype=torch.int64, device=device) if include_ids else None
        for entry in entries:
            self._validate_entry(entry)
        width = max(e.input_ids.numel() for e in entries)
        ids = torch.empty((len(entries), width), dtype=torch.int64) if include_ids else None
        taps = {layer: torch.empty((len(entries), width, *entries[0].hidden_history[layer].shape[1:]),
                                  dtype=entries[0].hidden_history[layer].dtype)
                for layer in self.capture_layer_indices}
        for row, entry in enumerate(entries):
            n = entry.input_ids.numel()
            if ids is not None:
                _copy_host_bytes(ids[row, :n], entry.input_ids.to(dtype=ids.dtype))
                if n < width:
                    ids[row, n:].numpy().fill(0)
            for layer, values in taps.items():
                source = entry.hidden_history[layer]
                if source.dtype != values.dtype or source.shape[1:] != values.shape[2:]:
                    raise ValueError("restored hidden taps must agree on dtype and shape")
                _copy_host_bytes(values[row, :n], source)
                if n < width:
                    values[row, n:].unsqueeze(-1).view(torch.uint8).numpy().fill(0)
        restored = CapturedHiddenStates({layer: values.to(device=device) for layer, values in taps.items()},
                                        capture_spec=self.capture_spec)
        return restored, ids.to(device=device) if ids is not None else None

    def reserve_staging(self, *, max_rows, max_width, tap_shapes, selection_widths, pin_memory):
        """Allocate the two in-flight decode slots at a retired membership boundary."""
        if set(tap_shapes) != set(self.capture_layer_indices):
            raise ValueError("staging must cover every capture layer")
        if self.capture_spec.hidden_width is not None and any(shape[-1] != self.capture_spec.hidden_width for shape, _ in tap_shapes.values()):
            raise ValueError("staging hidden width differs from capture spec")
        sel_max_width = 1 if not self.retain_selection_history else max_width
        signature = (max_rows, max_width, tap_shapes, selection_widths, pin_memory, self.capture_spec, sel_max_width)
        if self.staging is not None:
            if signature != self._staging_signature:
                raise ValueError("staging geometry or capture spec changed after reservation")
            return
        self._staging_signature = signature
        def allocate():
            def empty(shape, dtype, width=max_width):
                return torch.empty((max_rows, width, *shape), dtype=dtype,
                                   device="cpu", pin_memory=pin_memory)
            return ({layer: empty(shape, dtype) for layer, (shape, dtype) in tap_shapes.items()},
                    empty((), torch.int64),
                    {layer: empty((width,), torch.int32, width=sel_max_width) for layer, width in selection_widths.items()})
        with torch.inference_mode(False):
            self.staging = (allocate(), allocate())

    def stage(self, hidden_taps, input_ids, selections=None):
        """Lease preallocated host storage until the token-ring event retires."""
        if self.staging is None:
            raise RuntimeError("reserve speculative staging before decode")
        self._validate_taps(hidden_taps)
        if any(t.shape[:2] != input_ids.shape for t in hidden_taps.values()):
            raise ValueError("staged hidden taps must match input row and token dimensions")
        slot = next((i for i in range(2) if i not in self._staging_busy), None)
        if slot is None:
            raise RuntimeError("both speculative staging slots are still in flight")
        buffers, ids_buffer, selected_buffers = self.staging[slot]
        def copy(source, destination):
            if source.ndim != destination.ndim or source.dtype != destination.dtype or any(a > b for a, b in zip(source.shape, destination.shape)):
                raise ValueError(
                    "speculative staging capacity or dtype mismatch: "
                    f"source={tuple(source.shape)}/{source.dtype}, "
                    f"destination={tuple(destination.shape)}/{destination.dtype}"
                )
            # Keep staged host slices contiguous so pinned D2H copy_(..., non_blocking=True)
            # stays asynchronous even when active width < max_width.
            target = destination.reshape(-1)[:source.numel()].view(source.shape)
            if source.device.type == "cpu":
                _copy_host_bytes(target, source)
            else:
                src = source.detach()
                if not src.is_contiguous():
                    src = src.contiguous()
                target.copy_(src, non_blocking=True)
            return target
        staged = (CapturedHiddenStates({layer: copy(tensor, buffers[layer]) for layer, tensor in hidden_taps.items()},
                                       capture_spec=self.capture_spec),
                  copy(input_ids, ids_buffer),
                  {layer: copy(tensor, selected_buffers[layer]) for layer, tensor in (selections or {}).items()})
        self._staging_busy.add(slot)
        self._staging_leases[id(staged[1])] = (slot, self.capture_spec)
        return staged

    def retire(self, seq_uuids, staged, token_rows, counts, raw_counts=None):
        """Consume only ready host buffers and append precisely accepted inputs."""
        taps, ids, selections = staged
        self._validate_taps(taps)
        lease = self._staging_leases.get(id(ids))
        if lease is None or lease[1] != self.capture_spec:
            raise ValueError("staged capture lease is absent or has different provenance")
        if not len(seq_uuids) == len(counts) == len(token_rows) == ids.shape[0]:
            raise ValueError("retired capture row counts disagree")
        if raw_counts is not None and len(raw_counts) != len(counts):
            raise ValueError("raw capture row counts disagree")
        for row, (uuid, count, tokens) in enumerate(zip(seq_uuids, counts, token_rows)):
            self._validate_entry(self.entries[uuid])
            if type(count) is not int or not 0 <= count <= ids.shape[1] or count > len(tokens):
                raise ValueError("retired capture count exceeds verified inputs")
            if raw_counts is not None:
                raw = raw_counts[row]
                if type(raw) is not int or not count <= raw <= ids.shape[1]:
                    raise ValueError("raw capture count must cover committed inputs within verified width")
        if ids.device.type != "cpu" or any(t.device.type != "cpu" for t in taps.values()):
            raise ValueError("tap retirement requires host buffers")
        for row, (uuid, count) in enumerate(zip(seq_uuids, counts)):
            old = self.entries[uuid]
            shortened = raw_counts is not None and count < raw_counts[row]
            if not self.retain_selection_history and shortened:
                # The sole staged selection belongs to the GPU-accepted tail,
                # which CPU stopping did not commit. Never export it as a prefix.
                old.selections.clear()
            if not count:
                continue
            prev_len = old.input_ids.numel()
            for layer, tensor in taps.items():
                if self.retain_hidden_history:
                    old.hidden_history[layer] = old.append(("tap", layer), old.hidden_history[layer], tensor[row, :count])
                else:
                    _update_anchor(old.hidden_history, layer, tensor[row, count - 1:count])
            old.input_ids = old.append("ids", old.input_ids, ids[row, :count])
            old.last_token = int(token_rows[row][count - 1])
            if not self.retain_selection_history and shortened:
                continue
            for layer, values in selections.items():
                if not self.retain_selection_history:
                    latest = values[row, -1:] if values.shape[1] == 1 else values[row, count - 1:count]
                    _update_anchor(old.selections, layer, latest)
                    continue
                prefix = old.selections.get(layer)
                suffix = values[row, :count]
                if prefix is None:
                    if prev_len == 0:
                        prefix = suffix[:0]
                    elif prev_len <= suffix.shape[-1]:
                        keys = torch.arange(suffix.shape[-1], dtype=suffix.dtype)[None]
                        prefix = torch.where(keys <= torch.arange(prev_len)[:, None], keys, -1)
                    else:
                        raise ValueError(
                            f"retired selection missing sparse prefix of length {prev_len} > topk {suffix.shape[-1]}"
                        )
                old.selections[layer] = old.append(("selection", layer), prefix, suffix)

        self._staging_busy.remove(self._staging_leases.pop(id(ids))[0])

    def on_sequences_evicted(self, seq_uuids):
        # CPU history is authoritative; there is no retained device history.
        pass

    def on_sequences_finished(self, seq_uuids):
        self.on_sequences_evicted(seq_uuids)
        for uuid in seq_uuids:
            if uuid in self.entries:
                self.remember_prefix(uuid)
            self.entries.pop(uuid, None)
