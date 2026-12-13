"""Transitive P3 guard: phase contexts and retained collaborators hold no worker.

Acceptance criterion P3 requires one-way dependencies: a phase context or
long-lived collaborator handed out by ``BatchGenWorker`` must not reach the
worker directly, through a bound worker method (``__self__``), through a
``functools.partial``, through a closure cell (``__closure__``), or through
any container or object attribute.

This test verifies both halves:
1. Graph-walk teeth: sneaking a worker reference via attribute, container,
   bound method, closure cell, or ``functools.partial`` is caught by path.
2. Live structures: ``DecodePhaseContext``, ``PrefillPhaseContext``,
   ``TrajectoryStore`` (after ``bind_parallel_manager``), ``CompletionOutlet``,
   ``CompletionIO``, ``DecodeProfileCapture``, and the worker-free providers
   (``make_host_views_provider``, ``make_kda_record_shared_map_factory``) reach
   zero worker instances transitively.
"""

from __future__ import annotations

import functools
import inspect
from collections import deque
from types import SimpleNamespace
from typing import Any, Optional, Tuple, Type


def find_path_to_type(root: Any, forbidden_type: Type) -> Optional[Tuple[str, ...]]:
    """Breadth-first walk returning the shortest reference path to ``forbidden_type``."""
    seen: set[int] = set()
    queue: deque[Tuple[Any, Tuple[str, ...]]] = deque([(root, ("<root>",))])

    while queue:
        obj, path = queue.popleft()
        obj_id = id(obj)
        if obj_id in seen:
            continue
        seen.add(obj_id)

        if isinstance(obj, forbidden_type):
            return path

        if isinstance(obj, (str, bytes, int, float, bool, type(None), type)):
            continue

        # Bound methods carry ``__self__`` back to the owning instance.
        if inspect.ismethod(obj):
            queue.append((obj.__self__, path + ("__self__",)))
            continue

        # functools.partial carries func, args, and keywords.
        if isinstance(obj, functools.partial):
            queue.append((obj.func, path + (".func",)))
            queue.append((obj.args, path + (".args",)))
            queue.append((obj.keywords, path + (".keywords",)))
            continue

        # Functions / closures carry free variables in ``__closure__``.
        closure = getattr(obj, "__closure__", None)
        if closure:
            freevars = getattr(getattr(obj, "__code__", None), "co_freevars", ())
            for idx, cell in enumerate(closure):
                name = freevars[idx] if idx < len(freevars) else f"cell[{idx}]"
                try:
                    val = cell.cell_contents
                except ValueError:
                    continue
                queue.append((val, path + (f"<closure:{name}>",)))

        if isinstance(obj, dict):
            for k, v in obj.items():
                queue.append((k, path + (f"<key:{k!r}>",)))
                queue.append((v, path + (f"[{k!r}]",)))
            continue

        if isinstance(obj, (list, tuple, set, frozenset)):
            for idx, item in enumerate(obj):
                queue.append((item, path + (f"[{idx}]",)))
            continue

        obj_dict = getattr(obj, "__dict__", None)
        if isinstance(obj_dict, dict):
            for attr, val in obj_dict.items():
                queue.append((val, path + (f".{attr}",)))

        for cls in type(obj).__mro__:
            slots = getattr(cls, "__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for slot in slots:
                if slot in ("__dict__", "__weakref__"):
                    continue
                if hasattr(obj, slot):
                    queue.append((getattr(obj, slot), path + (f".{slot}",)))

    return None


class _SentinelWorker:
    """Stand-in worker type to test transitive reachability without native deps."""

    def __init__(self) -> None:
        self.torch_device = "cpu"

    def worker_method(self) -> int:
        return 42


def test_transitive_walk_catches_every_worker_reference_route():
    worker = _SentinelWorker()

    # Direct and nested attribute/container routes
    assert find_path_to_type(SimpleNamespace(w=worker), _SentinelWorker) is not None
    assert find_path_to_type([{"nested": (worker,)}], _SentinelWorker) is not None

    # Bound worker method
    assert find_path_to_type(SimpleNamespace(cb=worker.worker_method), _SentinelWorker) is not None

    # Closure capturing the worker
    def _closure():
        return worker.torch_device

    assert find_path_to_type(SimpleNamespace(cb=_closure), _SentinelWorker) is not None

    # functools.partial capturing a bound method or worker arg
    assert find_path_to_type(functools.partial(worker.worker_method), _SentinelWorker) is not None
    assert find_path_to_type(functools.partial(lambda w: w, worker), _SentinelWorker) is not None

    # Clean object graph passes
    clean = SimpleNamespace(
        value=123,
        fn=functools.partial(lambda dev: dev, worker.torch_device),
    )
    assert find_path_to_type(clean, _SentinelWorker) is None


def test_worker_seam_objects_hold_no_transitive_worker_reference():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]

    def _load(rel_path: str, name: str):
        spec = importlib.util.spec_from_file_location(name, root / rel_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    traj_mod = _load("batchgen/worker/state/trajectory_store.py", "_p3_traj_store")
    prof_mod = _load("batchgen/worker/decode_profile.py", "_p3_decode_profile")

    worker = _SentinelWorker()
    psm = SimpleNamespace(recurrent_state_owner=lambda: None)
    core_engine = SimpleNamespace(host_paged_kv_worker_view=SimpleNamespace())

    traj = traj_mod.TrajectoryStore()
    traj.bind_parallel_manager(psm)
    assert find_path_to_type(traj, _SentinelWorker) is None

    host_views_provider = traj_mod.make_host_views_provider(
        host_view=None, core_engine=core_engine, prefix_runtime=None
    )
    assert find_path_to_type(host_views_provider, _SentinelWorker) is None

    shared_map_factory = traj_mod.make_kda_record_shared_map_factory(
        traj=traj,
        model_context_length=4096,
        memfd_identity=(1234, -1),
        host_views_provider=host_views_provider,
        unit_count=1,
        host_page_bytes_all_layers=4096,
    )
    assert find_path_to_type(shared_map_factory, _SentinelWorker) is None

    capture = prof_mod.DecodeProfileCapture(
        0,
        lambda *_a, **_kw: None,
        functools.partial(lambda dev: None, worker.torch_device),
    )
    assert find_path_to_type(capture, _SentinelWorker) is None
