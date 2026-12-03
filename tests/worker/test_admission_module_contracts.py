"""Derive module input contracts from AST syntax only; never import the package.

Taint is function-local: parameters (including variadic parameters), plain-name
aliases of parameters or their attribute chains, loop elements of parameters or
tainted locals/attribute chains, and locals bound from a tainted receiver's
SHARED_STATE_ACCESSORS method call. Assign and AnnAssign bind aliases; For,
AsyncFor and comprehension generators bind elements. For enumerate(T) unpacking,
only the element is tainted, never the integer index. For zip(T1, T2) unpacking,
each target follows its corresponding iterable. Aliases can chain. Reads inside
lambda/nested-def closures inherit already-tainted free names, without deriving
new taint from bindings inside the closure. Shadowed names do not inherit taint.
Named functions are also analysed independently with their own parameters.
All four effect sets use the same input paths. self and paths rooted only at
self are excluded: engine-owned state has a separate ownership guard. An engine
can be intentionally stateless while writing mirrors on handed sequences.

Spelling is always the source path: .attr appends an attribute, [] denotes a
loop element or subscript (keys/slices are erased), and .<accessor>() denotes a
shared-state return. SHARED_STATE_ACCESSORS contains exactly get_sequence.
Reads inventory loaded attributes directly on tracked names, including method
names; an unaliased p.a.b contributes p.a, while alias = p.a; alias.b contributes
p.a.b. This is an attribute-on-tracked-name inventory, not every chain prefix.
Writes spell the full attribute/subscript target of Assign, AnnAssign, AugAssign
and Delete. A syntactic parameter root selects writes; a tainted-local root
selects writes_via_local, even though both use the expanded source path.
Mutates covers the explicit MUTATORS set and method names ending in a single
trailing underscore, excluding dunders (names starting and ending with __).

Bindings are unioned across each function, ignoring execution order, branches,
rebinding kills and comprehension scopes; recursive resolution cuts alias cycles.
This inventories syntax, not whether a path executes. Orderings are non-empty
prose checked for presence, not derived or proved.

Explicit exclusions and their reasons:
* Call returns other than SHARED_STATE_ACCESSORS: syntax cannot distinguish
  shared state from fresh objects. enumerate/zip only transfer iterable-element
  identity when unpacked as loop targets; they do not taint call-return aliases.
* Writes/mutator effects through closures: analysis belongs to the worker-capture
  guards. Closure reads are included, but closure bindings do not create taint.
* Computed getattr/setattr names: syntax cannot resolve dynamic field names.
  Literal getattr/setattr and delattr are also reflection, not attribute syntax.
* Aliases through containers (x = [ctx.a]; x[0].b) and locals bound from
  subscripts: object identity requires container-content analysis. Direct stores
  through subscripts of tracked names are included; subscript-only loads are not
  attribute reads, although their index expressions are visited.
* Inter-procedural flow: no callee body or effects are resolved at a call site.
* With targets: context-manager return identity requires protocol analysis.
* Names re-exported from other modules: no imports or cross-module resolution.
* Tuple/list/starred assignment unpacking, general loop unpacking other than
  enumerate/zip, named-expression and exception-handler bindings: there is no
  identity transfer rule for these bindings.
* Arithmetic, conditional expressions and container/comprehension construction
  results: mentioning a parameter does not establish shared object identity.
* Stores on unbound call results: shared-return tracking requires a local bind.
* Module/class initializers, decorators, defaults and annotations: this inventory
  covers named function bodies and their lambda/nested-def closure reads.
* Bare-name rebinding/deletion: it does not store through a handed object.
* Properties/descriptors, native code and methods outside the mutator convention:
  syntax cannot identify implicit effects. AugAssign's implicit read is not
  separately inventoried; its store is recorded.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = ROOT / "batchgen" / "worker" / "admission"

MUTATORS = {
    "add", "append", "clear", "discard", "extend", "insert", "pop", "popitem",
    "remove", "reverse", "setdefault", "sort", "update",
}
SHARED_STATE_ACCESSORS = {"get_sequence"}
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
SCOPES = FUNCTIONS + (ast.ClassDef,)


def _body_nodes(fn):
    """Visit body syntax, yielding nested scope roots but not their contents."""
    pending = [fn.body] if isinstance(fn, ast.Lambda) else list(reversed(fn.body))
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, SCOPES):
            pending.extend(reversed(list(ast.iter_child_nodes(node))))


def _parameters(fn):
    args = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
    args += [arg for arg in (fn.args.vararg, fn.args.kwarg) if arg is not None]
    return {arg.arg for arg in args}


def _input_paths(fn, params):
    """Resolve identity-preserving binds under one rule for all four fields."""
    bindings = {}

    def bind(target, source, element=False):
        if isinstance(target, ast.Name) and target.id != "self":
            bindings.setdefault(target.id, []).append((source, element))

    for node in _body_nodes(fn):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                bind(target, node.value)
        elif isinstance(node, ast.AnnAssign):
            bind(node.target, node.value)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            target, source = node.target, node.iter
            if (isinstance(target, (ast.Tuple, ast.List))
                    and isinstance(source, ast.Call)
                    and isinstance(source.func, ast.Name)):
                if source.func.id == "enumerate" and len(target.elts) == 2 and source.args:
                    bind(target.elts[1], source.args[0], True)
                elif source.func.id == "zip" and len(target.elts) == len(source.args):
                    for item, iterable in zip(target.elts, source.args):
                        bind(item, iterable, True)
            else:
                bind(target, source, True)

    def source_paths(node, resolving):
        if isinstance(node, ast.Name):
            return name_paths(node.id, resolving)
        if isinstance(node, ast.Attribute):
            return {f"{p}.{node.attr}" for p in source_paths(node.value, resolving)}
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in SHARED_STATE_ACCESSORS):
            return {f"{p}.{node.func.attr}()"
                    for p in source_paths(node.func.value, resolving)}
        return set()

    def name_paths(name, resolving):
        if name == "self" or name in resolving:
            return set()
        if name in params:
            return {name}
        paths = set()
        for source, element in bindings.get(name, ()):
            paths.update(p + "[]" if element else p
                         for p in source_paths(source, resolving | {name}))
        return paths

    return {name: paths for name in params | bindings.keys()
            if (paths := name_paths(name, set()))}


def _target_path(node):
    """Return the syntactic root and full attribute/subscript suffix."""
    if isinstance(node, ast.Name):
        return node.id, ""
    if isinstance(node, (ast.Attribute, ast.Subscript)):
        root, suffix = _target_path(node.value)
        return root, suffix + (f".{node.attr}" if isinstance(node, ast.Attribute) else "[]")
    return None, ""


def _closure_paths(fn, inherited):
    """Keep free, already-tainted names; never transfer bindings in a closure."""
    bound = _parameters(fn)
    nonlocals = set()
    for node in _body_nodes(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.Global):
            bound.update(node.names)
        elif isinstance(node, ast.Nonlocal):
            nonlocals.update(node.names)
    return {name: paths for name, paths in inherited.items()
            if name not in bound - nonlocals}


def _read_effects(fn, paths):
    for node in _body_nodes(fn):
        if isinstance(node, FUNCTIONS):
            yield from _read_effects(node, _closure_paths(node, paths))
        elif (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load)
                and isinstance(node.value, ast.Name)):
            for path in paths.get(node.value.id, ()):
                yield path + "." + node.attr, node


def _derive(path: Path, *, evidence=None):
    """Apply the taint, spelling and exclusion rules in the module docstring.

    Optional evidence records source line numbers, without affecting derivation.
    """
    tree = ast.parse(path.read_text(), filename=str(path))
    effects = {key: set() for key in ("reads", "writes", "writes_via_local", "mutates")}

    def record(key, names, node):
        effects[key].update(names)
        if evidence is not None:
            for name in names:
                evidence.setdefault(key, {}).setdefault(name, set()).add(node.lineno)

    for fn in (n for n in ast.walk(tree)
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
        params = _parameters(fn) - {"self"}
        paths = _input_paths(fn, params)
        for name, node in _read_effects(fn, paths):
            record("reads", {name}, node)
        for node in _body_nodes(fn):
            if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del)):
                root, suffix = _target_path(node)
                key = "writes" if root in params else "writes_via_local"
                record(key, {p + suffix for p in paths.get(root, ())}, node)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                method = node.func.attr
                dunder = method.startswith("__") and method.endswith("__")
                inplace = method.endswith("_") and not method.endswith("__")
                if not dunder and (method in MUTATORS or inplace):
                    root, suffix = _target_path(node.func.value)
                    record("mutates", {p + suffix + f".{method}()"
                                       for p in paths.get(root, ())}, node)
    return effects


# Modules outside admission with the same declared-input contract.
EXTRA_MODULES = tuple(
    ROOT / "batchgen" / "worker" / name
    for name in (
        "sync.py",
        "decode_engine.py",
        "graph_runtime.py",
        "kv_capacity_engine.py",
        "prefill_engine.py",
        "rank_sync_engine.py",
        "replica_transport_engine.py",
        "step_observability_engine.py",
        "worker_lifecycle_engine.py",
    )
)


def _modules():
    return sorted(PACKAGE_DIR.glob("*.py")) + list(EXTRA_MODULES)


def _contract(path: Path):
    """Read the declaration from the source, not by importing the module.

    This package's import pulls in native extensions, and a contract that only
    held once the native stack loaded would not be much of a contract.
    """
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        targets = (
            node.targets if isinstance(node, ast.Assign)
            else [node.target] if isinstance(node, ast.AnnAssign)
            else []
        )
        for target in targets:
            if isinstance(target, ast.Name) and target.id == "MODULE_CONTRACT":
                return ast.literal_eval(node.value)
    return None


def test_every_admission_module_declares_a_contract():
    missing = [path.name for path in _modules() if _contract(path) is None]
    assert not missing, (
        "these modules declare no MODULE_CONTRACT: "
        + ", ".join(missing)
    )


def _compare(key, label):
    wrong = []
    for path in _modules():
        declared = set(_contract(path)[key])
        actual = _derive(path)[key]
        for extra in sorted(actual - declared):
            wrong.append(f"{path.name}: {label} {extra}, not declared")
        for stale in sorted(declared - actual):
            wrong.append(f"{path.name}: declares {label} {stale}, it does not")
    return wrong


def test_each_declared_read_set_equals_what_the_source_reads():
    wrong = _compare("reads", "reads")
    assert not wrong, "\n  ".join(["read sets disagree with the source:"] + wrong)


def test_each_declared_write_set_equals_what_the_source_writes():
    wrong = _compare("writes", "writes")
    assert not wrong, "\n  ".join(["write sets disagree with the source:"] + wrong)


def test_each_declared_write_through_a_local_equals_the_source():
    wrong = _compare("writes_via_local", "writes through a local")
    assert not wrong, "\n  ".join(
        ["writes through a local disagree with the source:"] + wrong
    )


def test_each_declared_mutation_set_equals_what_the_source_mutates():
    wrong = _compare("mutates", "mutates")
    assert not wrong, "\n  ".join(
        ["mutation sets disagree with the source:"] + wrong
    )


def test_a_module_with_behaviour_says_what_it_relies_on_being_ordered():
    """Prose, so only presence is checked -- but a blank is a gap."""
    silent = []
    for path in _modules():
        contract = _contract(path)
        derived = _derive(path)
        if any(derived[k] for k in ("reads", "writes", "writes_via_local", "mutates")):
            if not contract["orderings"]:
                silent.append(path.name)
    assert not silent, (
        "these modules do work but say nothing about the orderings they rely "
        "on; '" + "', '".join(silent) + "' need a line each (write 'nothing: "
        "<why>' when there genuinely is no ordering)"
    )


def test_each_module_has_only_its_named_write_surface():
    """Pin input writes independently of the module declarations.

    Admission fills boundary timing records and mirrors sequence fields in
    the planner. Its candidate sort works on a newly concatenated local list.
    Each sibling's surface is named separately: these engines do mutate
    inputs even where the engine instance is stateless. Empty sets are an
    explicit claim too, not an exemption from this guard.
    """
    sibling_surfaces = {
        "sync.py": {
            "writes": set(),
            "writes_via_local": {"ctx.global_batch.get_sequence().eos_reached"},
            "mutates": set(),
        },
        "decode_engine.py": {
            # Stateless decode helpers write only caller-owned boundary timing,
            # graph capture-attempted flag, sequence EOS/repetition guards, and
            # the pinned token readback slot buffer.
            "writes": {
                "graph_state.glm5_whole_model_graph_capture_attempted_for_batch",
                "timing.barrier_ms",
                "timing.finalize_load_ms",
                "timing.moe_buffer_update_ms",
                "timing.num_kv_append_tasks",
                "timing.rebuild_ms",
                "timing.sync_decode_uuids_ms",
                "timing.total_active",
                "timing.total_completed_cumulative",
                "timing.total_ms",
                "timing.total_prefilled",
                "timing.wait_async_load_ms",
                "timing.wait_kv_append_ms",
            },
            "writes_via_local": {
                "global_batch.get_sequence()._rep_count",
                "global_batch.get_sequence()._rep_detected",
                "global_batch.get_sequence()._rep_last_token",
                "global_batch.get_sequence().eos_reached",
            },
            "mutates": {"new_tokens_pinned[].copy_()"},
        },
        "graph_runtime.py": {
            "writes": {
                "ctx._graph.cuda_graph_manager",
                "ctx._graph.glm5_whole_model_all_short",
                "ctx._graph.glm5_whole_model_capture_input_ids",
                "ctx._graph.glm5_whole_model_graph",
                "ctx._graph.glm5_whole_model_graph_capture_attempted_for_batch",
                "ctx._graph.glm5_whole_model_graph_signature",
                "ctx._graph.glm5_whole_model_graph_unavailable_reason",
                "ctx._graph.glm5_whole_model_index_topk",
                "ctx._graph.k25_whole_model_graph",
                "ctx._graph.whole_model_bucketing",
                "ctx._graph.whole_model_graph",
                "ctx._graph.whole_model_segment",
                "ctx._graph.whole_model_segment_name",
            },
            "writes_via_local": {
                "ctx.model.model.layers[]._moe_bucketing",
                "ctx.model.model.layers[]._moe_segment",
                "ctx.model.model.layers[]._graph_capture_mode",
                "ctx.model.model.layers[].self_attn.sinks",
            },
            "mutates": {"ctx._graph.glm5_whole_model_graph_failed_buckets.add()"},
        },
        "kv_capacity_engine.py": {
            "writes": {
                "async_load_tensors_ref[]",
                "ctx.core_engine.gpu_paged_kv_manager",
                "ctx.core_engine.gpu_paged_kv_manager_aux",
            },
            "writes_via_local": set(),
            "mutates": {
                "deferred_errors.clear()",
                "deferred_errors.extend()",
                "pending_migrated_query_book.pop()",
                "pending_tasks.append()",
                "pending_tasks.clear()",
                "pending_tensors.append()",
                "pending_tensors.clear()",
            },
        },
        "prefill_engine.py": {
            # Prefill engine is stateless on self; its writes land on the wave,
            # model wrapper, prefix/trajectory state, and sequence entries it is
            # handed by the worker.
            "writes": {
                "ctx.model.model._use_flash_attention_2",
                "prefix_states[]",
                "wave.executor",
                "wave.pool",
                "wave.probe_debug",
                "wave.probe_debug_read",
            },
            "writes_via_local": {
                "ctx._prefill_pool_wave.pool.indexer",
                "ctx._prefill_pool_wave.pool.k",
                "ctx._prefill_pool_wave.pool.kernel_dump",
                "ctx._prefill_pool_wave.pool.v",
                "ctx.pool.get_sequence().eos_reached",
                "global_batch.get_sequence()._rep_detected",
                "global_batch.get_sequence().eos_reached",
                "global_batch.get_sequence().evicted_token_ids",
                "global_batch.get_sequence().max_decode_length",
                "global_batch.get_sequence().reentry_decoded_baseline",
            },
            "mutates": set(),
        },
        "rank_sync_engine.py": {
            "writes": set(), "writes_via_local": set(),
            "mutates": {"decode_local_count_tensor.fill_()"},
        },
        "replica_transport_engine.py": {
            "writes": {"ctx.replica_block_cache[]"},
            "writes_via_local": set(), "mutates": set(),
        },
        "step_observability_engine.py": {
            "writes": {"graph_state.decode_graph_span_warn_monotonic"},
            "writes_via_local": set(), "mutates": set(),
        },
        "worker_lifecycle_engine.py": {
            # The decode-graph release resets the graph-state object it is
            # handed; installing a decode watchdog starts it disabled.
            "writes": {
                "graph.cuda_graph_manager",
                "graph.decode_graph_captures",
                "graph.glm5_whole_model_all_short",
                "graph.glm5_whole_model_capture_input_ids",
                "graph.glm5_whole_model_graph",
                "graph.glm5_whole_model_graph_capture_attempted_for_batch",
                "graph.glm5_whole_model_graph_failed_buckets",
                "graph.glm5_whole_model_graph_signature",
                "graph.glm5_whole_model_graph_state_change_after_capture_logged",
                "graph.glm5_whole_model_graph_unavailable_reason",
                "graph.glm5_whole_model_index_topk",
                "graph.k25_whole_model_graph",
                "graph.whole_model_bucketing",
                "graph.whole_model_graph",
                "graph.whole_model_segment",
                "graph.whole_model_segment_name",
                "watchdog._active",
            },
            "writes_via_local": set(), "mutates": set(),
        },
    }
    offenders = []
    for path in _modules():
        derived = _derive(path)
        if path.parent != PACKAGE_DIR:
            expected = sibling_surfaces[path.name]
            for key, allowed in expected.items():
                for name in sorted(derived[key] - allowed):
                    offenders.append(f"{path.name}: {key} {name}")
                for name in sorted(allowed - derived[key]):
                    offenders.append(f"{path.name}: no longer {key} {name}")
            continue
        for name in sorted(derived["writes"]):
            if not name.startswith("timing."):
                offenders.append(f"{path.name}: writes {name}")
        for name in sorted(derived["writes_via_local"]):
            if not (path.name == "boundary_planner.py"
                    and name.startswith("ctx.sched.pool.get_sequence().")):
                offenders.append(f"{path.name}: writes through a local {name}")
        for name in sorted(derived["mutates"]):
            offenders.append(f"{path.name}: mutates {name}")
    assert not offenders, "\n  ".join(
        ["modules write outside their named input surfaces:"] + offenders
    )


def _derive_example(tmp_path, source):
    path = tmp_path / "example.py"
    path.write_text(source)
    return _derive(path)


def test_reads_follow_attribute_aliases_and_loop_elements(tmp_path):
    actual = _derive_example(tmp_path, """
def f(ctx, pending_tasks):
    alias = ctx.weight_copy_task
    deeper: object = ctx.a.b
    chained = deeper
    chained.ready
    alias.values()
    tasks = pending_tasks
    for task in tasks:
        task.done()
        element_alias = task
        element_alias.cancelled
    [task.ready for task in pending_tasks]
""")
    assert actual["reads"] == {
        "ctx.weight_copy_task", "ctx.a", "ctx.a.b.ready",
        "ctx.weight_copy_task.values", "pending_tasks[].done",
        "pending_tasks[].cancelled", "pending_tasks[].ready",
    }
    assert not actual["writes"]
    assert not actual["writes_via_local"]
    assert not actual["mutates"]


def test_fresh_containers_and_opaque_results_are_not_input_aliases(tmp_path):
    actual = _derive_example(tmp_path, """
def f(ctx, pending_tasks):
    profiles = [ctx.profile]
    profiles.append(None)
    copies = list(pending_tasks)
    copies.clear()
    combined = pending_tasks + []
    combined.sort()
    made = ctx.lookup()
    indexed = pending_tasks[0]
    made.read
    indexed.read
    made.written = True
    alias = pending_tasks
    alias.append(None)
""")
    assert actual["reads"] == {"ctx.profile", "ctx.lookup", "pending_tasks.append"}
    assert actual["mutates"] == {"pending_tasks.append()"}
    assert not actual["writes_via_local"]


def test_attribute_targets_do_not_taint_their_receiver_or_self(tmp_path):
    actual = _derive_example(tmp_path, """
def f(self, backend):
    holder = object()
    holder.backend = backend
    holder.read
    holder.clear()
    holder.other = True
    self._backend = backend
    self.read
    self.clear()
    self.other = True
""")
    assert actual == {key: set() for key in actual}


def test_alias_alternatives_and_cycles_terminate_without_losing_sources(tmp_path):
    actual = _derive_example(tmp_path, """
def f(left, right, choose):
    if choose:
        alias = left.a
    else:
        alias = right.b
    alias.ready
    cycle = cycle.child
    cycle.ready
    end = middle
    middle = start
    start = left
    end.done()
""")
    assert actual["reads"] == {
        "left.a", "right.b", "left.a.ready", "right.b.ready", "left.done",
    }


def test_attribute_chain_store(tmp_path):
    actual = _derive_example(tmp_path, """
def f(ctx):
    ctx.core_engine.gpu_paged_kv_manager = None
    alias = ctx.core_engine
    alias.gpu_paged_kv_manager = None
""")
    assert actual["writes"] == {"ctx.core_engine.gpu_paged_kv_manager"}
    assert actual["writes_via_local"] == {"ctx.core_engine.gpu_paged_kv_manager"}


def test_subscript_store(tmp_path):
    actual = _derive_example(tmp_path, """
def f(ctx, key):
    ctx.replica_block_cache[key] = None
    alias = ctx.replica_block_cache
    alias[key].ready = True
""")
    assert actual["writes"] == {"ctx.replica_block_cache[]"}
    assert actual["writes_via_local"] == {"ctx.replica_block_cache[].ready"}


def test_augassign_store(tmp_path):
    actual = _derive_example(tmp_path, """
def f(ctx):
    ctx.core.count += 1
    alias = ctx.core
    alias.count += 1
""")
    assert actual["writes"] == {"ctx.core.count"}
    assert actual["writes_via_local"] == {"ctx.core.count"}


def test_annassign_store(tmp_path):
    actual = _derive_example(tmp_path, """
def f(ctx):
    ctx.core.count: int = 1
    alias: object = ctx.core
    alias.count: int = 2
""")
    assert actual["writes"] == {"ctx.core.count"}
    assert actual["writes_via_local"] == {"ctx.core.count"}


def test_del_store(tmp_path):
    actual = _derive_example(tmp_path, """
def f(ctx):
    del ctx.core.count, ctx.cache[0]
    alias = ctx.core
    del alias.count, alias.cache[0]
""")
    assert actual["writes"] == {"ctx.core.count", "ctx.cache[]"}
    assert actual["writes_via_local"] == {"ctx.core.count", "ctx.core.cache[]"}


def test_loop_element_store(tmp_path):
    actual = _derive_example(tmp_path, """
def f(ctx):
    items = ctx.items
    for item in items:
        item.ready = True
        alias = item.state
        alias.count = 1
""")
    assert not actual["writes"]
    assert actual["writes_via_local"] == {"ctx.items[].ready", "ctx.items[].state.count"}


def test_enumerate_unpacking_taints_element_not_index(tmp_path):
    actual = _derive_example(tmp_path, """
def f(ctx):
    for i, layer in enumerate(ctx.layers):
        i.read
        i.written = True
        i.clear()
        layer.ready
        layer.segment = None
        layer.fill_(0)
""")
    assert actual["reads"] == {"ctx.layers", "ctx.layers[].ready", "ctx.layers[].fill_"}
    assert not actual["writes"]
    assert actual["writes_via_local"] == {"ctx.layers[].segment"}
    assert actual["mutates"] == {"ctx.layers[].fill_()"}


def test_zip_unpacking_taints_corresponding_elements(tmp_path):
    actual = _derive_example(tmp_path, """
def f(left, ctx):
    right = ctx.items
    for a, b in zip(left, right):
        a.ready
        b.ready
        a.value = 1
        b.value = 2
""")
    assert actual["reads"] == {"ctx.items", "left[].ready", "ctx.items[].ready"}
    assert not actual["writes"]
    assert actual["writes_via_local"] == {"left[].value", "ctx.items[].value"}


def test_closure_reads_count_for_lambda_and_nested_def(tmp_path):
    actual = _derive_example(tmp_path, """
def f(ctx, tasks):
    alias = ctx.state
    for task in tasks:
        probe = lambda: task.done()
    def nested():
        alias.ready
        def deeper():
            return ctx.active
        return lambda: alias.valid
""")
    assert actual["reads"] == {
        "ctx.state", "tasks[].done", "ctx.state.ready", "ctx.active", "ctx.state.valid",
    }


def test_closure_bound_names_do_not_acquire_taint(tmp_path):
    actual = _derive_example(tmp_path, """
def f(ctx):
    shadow = ctx.state
    probe = lambda ctx: ctx.hidden
    def nested():
        local = ctx.state
        local.hidden
        shadow = object()
        shadow.hidden
    local.hidden
""")
    assert actual["reads"] == {"ctx.state"}


def test_closure_writes_are_not_counted(tmp_path):
    actual = _derive_example(tmp_path, """
def f(ctx):
    alias = ctx.state
    probe = lambda: alias.fill_(0)
    def nested():
        ctx.count = 1
        del alias.count
        alias.clear()
""")
    assert actual["reads"] == {"ctx.state", "ctx.state.fill_", "ctx.state.clear"}
    assert not actual["writes"]
    assert not actual["writes_via_local"]
    assert not actual["mutates"]


def test_accessor_bound_local_write(tmp_path):
    actual = _derive_example(tmp_path, """
def f(ctx, key):
    pool = ctx.sched.pool
    seq = pool.get_sequence(key)
    seq.prompt_length
    seq._buffer_slot = 2
    alias = seq.metadata
    alias.valid = True
    alias.clear()
""")
    assert actual["reads"] == {
        "ctx.sched", "ctx.sched.pool.get_sequence",
        "ctx.sched.pool.get_sequence().prompt_length",
        "ctx.sched.pool.get_sequence().metadata",
        "ctx.sched.pool.get_sequence().metadata.clear",
    }
    assert not actual["writes"]
    assert actual["writes_via_local"] == {
        "ctx.sched.pool.get_sequence()._buffer_slot",
        "ctx.sched.pool.get_sequence().metadata.valid",
    }
    assert actual["mutates"] == {"ctx.sched.pool.get_sequence().metadata.clear()"}


def test_non_accessor_call_return_is_not_tainted(tmp_path):
    actual = _derive_example(tmp_path, """
def f(ctx):
    made = ctx.make()
    made.read
    made.written = True
    made.add_(1)
""")
    assert actual == {
        "reads": {"ctx.make"}, "writes": set(),
        "writes_via_local": set(), "mutates": set(),
    }


def test_single_trailing_underscore_mutator(tmp_path):
    actual = _derive_example(tmp_path, """
def f(ctx):
    alias = ctx.tensor
    alias.fill_(0)
    ctx.tensor.copy_(None)
    alias.add_(1)
    alias.custom__()
""")
    assert actual["mutates"] == {
        "ctx.tensor.fill_()", "ctx.tensor.copy_()", "ctx.tensor.add_()",
    }


def test_dunder_method_is_not_a_mutator(tmp_path):
    actual = _derive_example(tmp_path, """
def f(ctx):
    ctx.__setitem__(0, 1)
    ctx.__iadd__(1)
""")
    assert actual["reads"] == {"ctx.__setitem__", "ctx.__iadd__"}
    assert not actual["mutates"]


def test_shared_state_accessors_are_exactly_get_sequence():
    assert SHARED_STATE_ACCESSORS == {"get_sequence"}
