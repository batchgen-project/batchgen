"""Supervise a worker from startup through shutdown.

Responsibility: Coordinate initialization, readiness, execution and teardown.
Owns: The worker's run-lock file for the lifetime of the process.
Depends on: Worker engines, shared runtime contracts, event logging and PyTorch.
Out of scope: Server admission, process spawning and request scheduling.
"""

MODULE_CONTRACT = {
    "purpose": "Run and supervise a worker process from startup through cohort teardown.",
    "state_lifetime": "process",
    "owned_mutable_state": (
        "_run_lock_file",
        "worker._runtime_shutdown_complete",
    ),
    "allowed_collaborators": (
        "batchgen.worker.engine.batchgen_worker",
        "batchgen.worker.engine.composition_root",
        "batchgen.contracts.phase_state",
        "batchgen.contracts.deprecation",
        "batchgen.eventlog.process",
        "batchgen.runtime.kernel_compat",
        "batchgen.worker.code_identity",
        "batchgen.worker.process_lifecycle",
        "batchgen.worker.readiness",
        "batchgen.worker.startup_phases",
        "batchgen.worker.worker_lifecycle_engine",
    ),
}

import gc
import json
import logging
import os
import sys
import threading
import time
import traceback
from datetime import timedelta
from typing import Any, List, Optional

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from batchgen.runtime.kernel_compat import check_kernels_version

# Spawned workers import this module to unpickle their target, so this runs
# before batchgen_worker below loads any batchgen_kernels extension.
check_kernels_version()

from batchgen.worker.engine.batchgen_worker import BatchGenWorker, BatchGenWorkerArgs
from batchgen.worker.engine.composition_root import runs_startup_before_readiness
from batchgen.contracts.phase_state import release_process_phase_state
from batchgen.contracts.run_lock import hold_run_lock
from batchgen.contracts.watchdog import Watchdog
from batchgen.contracts.deprecation import LegacyInferenceDeprecated
from batchgen.eventlog import flight_recorder
from batchgen.eventlog import process as eventlog_process
from batchgen.eventlog.process import (
	EXIT_PATH_ABORT,
	EXIT_PATH_DECODE_BOUNDARY,
	EXIT_PATH_FLAG,
	EXIT_PATH_SELF_EXIT,
	EXIT_PATH_SENTINEL,
	WORKER_SELF_EXIT_CODE,
	flush_logs_before_exit,
)
from batchgen.worker.code_identity import compute_code_identity
from batchgen.worker.process_lifecycle import (
	die_with_parent,
	install_worker_signal_handlers,
)
from batchgen.worker.readiness import _signal_local_worker_manager_ready
from batchgen.worker.startup_phases import (
	NULL_STARTUP_PHASE_REPORTER,
	PHASE_COMMUNICATOR_INIT,
	PHASE_MODEL_BUILD,
	startup_phase_slot,
)

_WORKER_FATAL_STORE_KEY = "batchgen_worker_fatal_v1"
_WORKER_FATAL_ACK_TIMEOUT_S = 5.0
_WORKER_FATAL_STORE_TIMEOUT_S = 1.0

# How long the shutdown watchdog lets the graceful path finish before it aborts
# this worker's communicators.  A worker that is NOT stuck leaves the main loop
# well inside this window (it sees the shutdown flag at the loop boundary, or
# consumes the queue sentinel) and the watchdog then does nothing at all.  A
# worker blocked inside a collective because a peer died cannot reach either,
# and only an abort makes that collective return.
_SHUTDOWN_ABORT_GRACE_S = 5.0

# How often the watchdog loads the cohort shutdown flag.  The flag carries no
# wake handshake by design (see WorkerManager._create_worker_channels), so it
# is polled rather than waited on.
_SHUTDOWN_FLAG_POLL_S = 0.25

# How long the watchdog waits for the main loop to retire on its own AFTER the
# aborts were issued, before it ends this process itself.
#
# The abort frees a rank blocked in a collective within milliseconds, but the
# release is silent: the blocked sync returns normally and, when the collective
# was captured in a CUDA graph, nothing ever raises.  A freed rank therefore
# leaves only by testing the cohort flag on its own execution path, and it has a
# FINITE window in which to do so -- a graph-mode rank measured in the W5 bench
# resumed for a few hundred replays and then re-wedged permanently with no
# exception at all.  A rank that misses that window (or was never freed, for
# example because it is parked in a sync that is not a collective) would
# otherwise hold the whole teardown until the manager's grace expires and it is
# SIGKILLed.  Ending the process here instead keeps the worst case bounded at
# this window rather than that grace, and is the only mechanism proven to end a
# rank in that state.
_SHUTDOWN_SELF_EXIT_GRACE_S = 20.0
_SHUTDOWN_PRE_EXIT_DIAG_TIMEOUT_S = 2.0

# The worker exit protocol -- the self-exit status, the exit-path markers and
# the pre-exit log flush -- is defined in batchgen.eventlog.process, shared
# with the worker's own quiesce self-exit.

# This worker's share of the run's liveness lock.  It is module state, not a
# local, because it must outlive every function here: the kernel releases the
# lock only when this process's last descriptor closes, which is what proves to
# the next run of this instance that the run is dead.
_run_lock_file = None


def _drop_worker_model_and_kv(clear_attributes_fn, worker) -> None:
	clear_attributes_fn(
		worker,
		(
			"model",
			"parallel_manager",
			"gpu_paged_kv_cache_manager",
			"host_paged_kv_worker_view",
			"host_paged_kv_worker_view_aux",
		),
		only_existing=True,
	)
	kv_state = getattr(worker, "_kv_state", None)
	if kv_state is not None and hasattr(kv_state, "drop_refs_for_shutdown"):
		kv_state.drop_refs_for_shutdown()
	phase_runtime = getattr(worker, "_phase_runtime", None)
	if phase_runtime is not None and hasattr(phase_runtime, "exit_decode_phase"):
		phase_runtime.exit_decode_phase()


def _drop_worker_buffers_and_state(clear_attributes_fn, worker) -> None:
	clear_attributes_fn(
		worker,
		(
			"_buffer_pool",
			"_retired_buffer_pools",
			"skeleton_state_dict",
			"global_batch",
		),
		only_existing=True,
	)
	traj = getattr(worker, "_traj", None)
	if traj is not None and hasattr(traj, "drop_refs_for_shutdown"):
		traj.drop_refs_for_shutdown()


def _drop_worker_engine_refs(clear_attributes_fn, worker) -> None:
	prefill_engine = getattr(worker, "_prefill_engine", None)
	if prefill_engine is not None and hasattr(prefill_engine, "bind_runtime"):
		prefill_engine.bind_runtime(
			model=None,
			parallel_manager=None,
			core_engine=None,
			global_batch=None,
			query_book=None,
			weight_passes=None,
			model_binder=None,
		)
	clear_attributes_fn(worker, ("initializer", "core_engine"))
	clear_attributes_fn(worker, ("_prefill_engine", "_weight_passes"), only_existing=True)


def _shutdown_worker_runtime(worker) -> None:
	"""Release the engine before the worker-owned weight mapping.

	Delegates the ordered teardown protocol (native engine -> graph ->
	model/KV -> buffer pools -> engine refs + GC -> weights_storage + GC) to
	``worker_lifecycle_engine.teardown_runtime_resources`` while preserving
	idempotency and keeping server-owned resources intact across cohort restart.
	"""
	if getattr(worker, "_runtime_shutdown_complete", False):
		return
	worker._runtime_shutdown_complete = True

	from functools import partial

	from batchgen.worker.worker_lifecycle_engine import (
		RuntimeTeardownTargets,
		clear_attributes,
		teardown_runtime_resources,
	)

	teardown_runtime_resources(
		RuntimeTeardownTargets(
			rank=getattr(worker, "rank", "unknown"),
			core_engine=getattr(worker, "core_engine", None),
			graph=getattr(worker, "_graph", None),
			drop_model_and_kv=partial(_drop_worker_model_and_kv, clear_attributes, worker),
			drop_buffers_and_state=partial(_drop_worker_buffers_and_state, clear_attributes, worker),
			drop_engine_refs=partial(_drop_worker_engine_refs, clear_attributes, worker),
			drop_weights_storage=partial(
				clear_attributes,
				worker,
				("weights_storage",),
			),
			collect_garbage=gc.collect,
		)
	)


def _format_worker_fatal(
	rank_idx: int,
	global_rank: Optional[int],
	error: BaseException,
	traceback_text: str,
) -> str:
	return json.dumps({
		"rank_idx": rank_idx,
		"global_rank": global_rank,
		"error_type": type(error).__name__,
		"error": str(error),
		"traceback": traceback_text,
	}, ensure_ascii=False)


def _bounded_worker_fatal(rank_idx: int, global_rank: Optional[int], error: BaseException) -> str:
	# A custom metaclass or exception formatter must not hold up fatal delivery.
	name = type(error).__name__ if type(type(error)) is type else "Exception"
	safe_type = name if type(name) is str and name.isascii() else "Exception"
	message = ""

	def format_message():
		nonlocal message
		traceback_text = "".join(traceback.format_exception(error))
		message = _format_worker_fatal(rank_idx, global_rank, error, traceback_text)

	if eventlog_process.run_bounded_diagnostic(format_message, name="worker-fatal-format") and message:
		return message
	return json.dumps({
		"rank_idx": rank_idx, "global_rank": global_rank, "error_type": safe_type,
		"error": f"worker fatal ({safe_type})", "traceback": "",
	})


def _publish_worker_fatal_to_store(message: str) -> None:
	"""Publish the first Python fatal without using an NCCL collective."""
	try:
		from torch.distributed.distributed_c10d import _get_default_store
		store = _get_default_store()
		store.compare_set(_WORKER_FATAL_STORE_KEY, "", message)
	except Exception:
		eventlog_process.log_bounded(
			logging.ERROR, "Failed to publish worker fatal through TCPStore", exc_info=sys.exc_info(),
		)


def _send_worker_fatal_to_local_server(
	response_queue: mp.Queue,
	message: str,
	ready_event: Optional[mp.Event],
	fatal_ack_event: Optional[mp.Event],
) -> None:
	"""Send the exact fatal to this node's scheduler before worker exit."""
	try:
		response_queue.put({"type": "pool_shutdown", "error": message})
	except Exception:
		eventlog_process.log_bounded(
			logging.ERROR, "Failed to enqueue worker fatal for the local server", exc_info=sys.exc_info(),
		)
		return

	# During startup the scheduler does not exist yet, so WorkerManager must
	# observe the process exit. Once ready, wait briefly for the scheduler to
	# persist active batches as failed before the worker disappears.
	if (
		ready_event is not None
		and ready_event.is_set()
		and fatal_ack_event is not None
	):
		if not fatal_ack_event.wait(timeout=_WORKER_FATAL_ACK_TIMEOUT_S):
			eventlog_process.log_bounded(
				logging.ERROR, "Timed out waiting for local server to acknowledge worker fatal"
			)


def _start_worker_fatal_monitor(
	global_rank: int,
	response_queue: mp.Queue,
	ready_event: Optional[mp.Event],
	fatal_ack_event: Optional[mp.Event],
) -> None:
	"""Relay a remote-rank TCPStore fatal to the rank-0 HTTP launcher."""
	if global_rank != 0:
		return

	from torch.distributed.distributed_c10d import _get_default_store
	store = _get_default_store()

	def _monitor() -> None:
		try:
			while True:
				if store.check([_WORKER_FATAL_STORE_KEY]):
					message = store.get(_WORKER_FATAL_STORE_KEY).decode("utf-8")
					_send_worker_fatal_to_local_server(
						response_queue,
						message,
						ready_event,
						fatal_ack_event,
					)
					eventlog_process.log_bounded(logging.ERROR, "Remote worker Python fatal: %s", message)
					eventlog_process.exit_process(1, "remote worker fatal relayed")
				time.sleep(0.1)
		except Exception:
			eventlog_process.exit_process(
				1, "worker fatal TCPStore monitor failed", exc_info=True
			)

	threading.Thread(
		target=_monitor,
		name="worker-fatal-monitor",
		daemon=True,
	).start()


def _shutdown_requested(shutdown_flag: Optional[Any]) -> bool:
	"""Load the cohort teardown flag.

	A plain load out of lock-free shared memory: no lock is taken and no peer
	is woken, so this is safe to call from the main loop's hot boundary and
	from the watchdog thread at the same time.
	"""
	return shutdown_flag is not None and bool(shutdown_flag.value)


def _live_process_groups() -> List[Any]:
	"""Snapshot the process groups this rank is a member of.

	Grounded in torch's own internals, which both the all-groups abort and
	``destroy_process_group`` walk the same way:
	``torch.distributed.distributed_c10d._world.pg_names`` maps each
	ProcessGroup this rank joined to its name string
	(torch 2.8.0 ``distributed_c10d.py:2271-2273``; torch 2.14.1
	``distributed_c10d.py:3136-3139``; torch 2.9.0, the production version,
	``distributed_c10d.py:2280-2283``).  Groups this rank is not a member of
	never enter it, so this is exactly "this worker's live communicators".

	The result is a list, not the live mapping: the aborts below run
	concurrently and torch mutates ``_world`` as groups go away.
	"""
	from torch.distributed.distributed_c10d import _world
	return list(_world.pg_names)


def _abort_one_process_group(group: Any) -> None:
	"""Abort exactly ONE communicator -- the group handed in, nothing else.

	``group`` is a required argument with no default, which is the point: the
	all-groups form of this operation is the bug this watchdog exists to avoid
	and it must be unreachable from here.  Asking torch to abort every group in
	one call makes it walk them in reverse *name* order inside one
	``ncclGroupStart``/``ncclGroupEnd`` region, and ``ProcessGroupNCCL::abort``
	then blocks in ``waitForFutureOrTimeout`` on the first communicator it
	reaches -- which is generally NOT the one carrying the wedged collective, so
	it never gets there and the blocked rank stays blocked.  Asking for the
	default group explicitly is the same branch by another name: torch tests
	``group is None or group == GroupMember.WORLD`` and ``GroupMember.WORLD`` IS
	the default group.

	``ProcessGroup.abort()`` is that same primitive without the ordering: it is
	the frame directly under torch's own per-group branch
	(torch 2.8.0 ``distributed_c10d.py:2298``; torch 2.14.1
	``distributed_c10d.py:3161``), reached through a pybind binding declared
	``call_guard<gil_scoped_release>``, so it does not hold the GIL while it
	blocks and the main thread can be released while this call is still in
	flight.
	"""
	if group is None:
		# Never degrade to "abort whatever torch thinks is current": that is
		# the all-groups form by another name.
		raise RuntimeError(
			"the shutdown abort needs an explicit process group; refusing to "
			"abort an unspecified group"
		)
	group.abort()


def _start_shutdown_abort_watchdog(
	global_rank: int,
	shutdown_flag: Optional[Any],
	loop_exited: threading.Event,
	aborted: threading.Event,
	live_process_groups: Optional[Any] = None,
	abort_one_group: Optional[Any] = None,
	exit_process: Optional[Any] = None,
	teardown_lock: Optional[Any] = None,
	teardown_state: Optional[dict[str, bool]] = None,
) -> Optional[threading.Thread]:
	"""Let a collective blocked at teardown return instead of hanging.

	The only thing this thread ever reacts to is the cohort shutdown flag,
	which nothing but ``WorkerManager._stop_workers`` sets.  It therefore
	cannot fire during healthy serving: there is no timeout and no heartbeat in
	this path.  Once teardown has set the flag the graceful path still gets
	``_SHUTDOWN_ABORT_GRACE_S`` to leave the main loop on its own, and only a
	loop still running after that window is aborted.

	The abort runs on ONE THROWAWAY DAEMON THREAD PER COMMUNICATOR, started
	concurrently and never joined.  Both halves of that are load-bearing: a
	per-group abort whose group is not the wedged one blocks indefinitely, so
	no thread may stand in front of another's call and nothing may wait on any
	of them.  Fired concurrently, the thread that happens to hold the wedged
	communicator releases the main thread regardless of what the others are
	doing, and this watchdog thread exits as soon as they are all launched.

	Having issued the aborts, this thread stays alive for one last job: it waits
	``_SHUTDOWN_SELF_EXIT_GRACE_S`` for the main loop to retire on its own and,
	if it has not, ends the process.  That wait is not a join on an abort (the
	abort never returns in the shape this exists for) -- it is a wait on the
	main loop's own exit, which is the thing being given a last chance.
	"""
	if shutdown_flag is None:
		return None
	handoff_lock = teardown_lock if teardown_lock is not None else threading.Lock()
	enumerate_groups = live_process_groups or _live_process_groups
	abort_group = abort_one_group or _abort_one_process_group
	def _record_and_exit(code: int) -> None:
		try:
			eventlog_process.record_exit(code, EXIT_PATH_SELF_EXIT)
		except BaseException:
			pass
		os._exit(code)

	self_exit = exit_process or _record_and_exit

	def _log_nonblocking(fn: Any, label: str) -> None:
		def _run() -> None:
			try:
				fn()
			except BaseException:
				pass

		try:
			threading.Thread(
				target=_run,
				name=f"worker-shutdown-log-{global_rank}-{label}",
				daemon=True,
			).start()
		except BaseException:
			pass

	def _log_bounded(fn: Any, label: str) -> None:
		done = threading.Event()

		def _run() -> None:
			try:
				fn()
			except BaseException:
				pass
			finally:
				done.set()

		try:
			threading.Thread(
				target=_run,
				name=f"worker-shutdown-log-{global_rank}-{label}",
				daemon=True,
			).start()
			done.wait(timeout=_SHUTDOWN_PRE_EXIT_DIAG_TIMEOUT_S)
		except BaseException:
			pass

	def _abort_entry(group: Any, label: str) -> None:
		# Publish abort before abort_group runs so a freed main loop always
		# observes aborted.is_set() == True, while a failed Thread.start()
		# never publishes a false abort.
		aborted.set()
		started = time.monotonic()
		_log_nonblocking(
			lambda: logging.warning(
				"[shutdown] rank %s aborting process group %s", global_rank, label
			),
			f"abort-begin-{label}",
		)
		try:
			abort_group(group)
		except BaseException:
			exc = sys.exc_info()
			_log_nonblocking(
				lambda: logging.exception(
					"[shutdown] rank %s abort of process group %s raised",
					global_rank,
					label,
					exc_info=exc,
				),
				f"abort-err-{label}",
			)
			return
		elapsed = time.monotonic() - started
		_log_nonblocking(
			lambda: logging.warning(
				"[shutdown] rank %s abort of process group %s returned "
				"elapsed=%.3fs",
				global_rank,
				label,
				elapsed,
			),
			f"abort-end-{label}",
		)

	def _watch() -> None:
		# Poll the flag; the same timed wait notices a loop that left on its
		# own, so a healthy teardown costs one extra wakeup at most.
		while not _shutdown_requested(shutdown_flag):
			if loop_exited.wait(timeout=_SHUTDOWN_FLAG_POLL_S):
				return
		if loop_exited.wait(timeout=_SHUTDOWN_ABORT_GRACE_S):
			# The main loop retired at its own boundary check or consumed the
			# sentinel; there is nothing wedged to abort.
			return
		try:
			groups = list(enumerate_groups())
		except BaseException:
			exc = sys.exc_info()
			_log_bounded(
				lambda: logging.exception(
					"[shutdown] rank %s could not enumerate its process groups; "
					"the manager's signal fallback still covers this worker",
					global_rank,
					exc_info=exc,
				),
				"enum-err",
			)
			return
		if not groups:
			# Nothing to abort, so claim nothing: the exit-path marker must not
			# say an abort freed this rank when none was issued.
			_log_bounded(
				lambda: logging.warning(
					"[shutdown] rank %s main loop still running %.1fs after "
					"shutdown was requested, but it holds no live process group; "
					"the manager's signal fallback still covers this worker",
					global_rank,
					_SHUTDOWN_ABORT_GRACE_S,
				),
				"no-groups",
			)
			return
		# Atomically claim abort dispatch against normal teardown: if the main
		# loop already retired under handoff_lock, skip abort dispatch so normal
		# _destroy_process_groups_in_creation_order never races an abort thread.
		# Publish aborted only once a thread actually starts (and inside
		# _abort_entry before abort_group runs) so a failed Thread.start()
		# can never expose a transient false-positive aborted window. Never log
		# or perform blocking I/O while holding handoff_lock.
		started_aborts = 0
		start_errors = []
		with handoff_lock:
			if teardown_state is not None:
				teardown_state["abort_dispatching"] = True
			if loop_exited.is_set() or (
				teardown_state is not None
				and teardown_state.get("destroy_started", False)
			):
				if teardown_state is not None:
					teardown_state["abort_dispatching"] = False
				return
			try:
				for index, group in enumerate(groups):
					try:
						threading.Thread(
							target=_abort_entry,
							args=(group, str(index)),
							name=f"worker-shutdown-abort-{global_rank}-{index}",
							daemon=True,
						).start()
						aborted.set()
						started_aborts += 1
					except BaseException:
						start_errors.append((index, sys.exc_info()))
			finally:
				if teardown_state is not None and started_aborts == 0:
					teardown_state["abort_dispatching"] = False
		for index, exc in start_errors:
			_log_nonblocking(
				lambda idx=index, err=exc: logging.warning(
					"[shutdown] rank %s failed to start abort thread for process group %s",
					global_rank,
					idx,
					exc_info=err,
				),
				f"abort-start-err-{index}",
			)
		if started_aborts > 0:
			_log_nonblocking(
				lambda count=started_aborts: logging.warning(
					"[shutdown] rank %s main loop still running %.1fs after shutdown "
					"was requested; aborting %d process group(s) so the blocked "
					"collective returns",
					global_rank,
					_SHUTDOWN_ABORT_GRACE_S,
					count,
				),
				"abort-start",
			)
		# The aborts are away.  A rank they freed leaves through the decode-step
		# boundary check or the loop boundary within its working window; a rank
		# they did not free never will, and holding the teardown open for it
		# only trades this window for the manager's much longer grace and a
		# SIGKILL.  So give the loop that window and then end this process.
		if loop_exited.wait(timeout=_SHUTDOWN_SELF_EXIT_GRACE_S):
			return
		diag_done = threading.Event()

		def _emit_self_exit_diagnostics() -> None:
			try:
				try:
					logging.error(
						"[shutdown] worker exit path=%s rank=%s pid=%s",
						EXIT_PATH_SELF_EXIT,
						global_rank,
						os.getpid(),
					)
				except BaseException:
					pass
				# The main loop is wedged: keep its stack and the last events before
				# this process ends itself.  Bounded, and never raises.
				try:
					flight_recorder.dump(
						flight_recorder.TRIGGER_HANG,
						"main loop did not retire after the shutdown abort",
					)
				except BaseException:
					pass
				# os._exit runs no handler and flushes nothing, so the marker above has
				# to reach the log first or the exit is unattributable.
				try:
					flush_logs_before_exit()
				except BaseException:
					pass
			finally:
				diag_done.set()

		try:
			threading.Thread(
				target=_emit_self_exit_diagnostics,
				name=f"worker-self-exit-diag-{global_rank}",
				daemon=True,
			).start()
			diag_done.wait(timeout=_SHUTDOWN_PRE_EXIT_DIAG_TIMEOUT_S)
		except BaseException:
			pass
		self_exit(WORKER_SELF_EXIT_CODE)

	thread = threading.Thread(
		target=_watch,
		name=f"worker-shutdown-abort-{global_rank}",
		daemon=True,
	)
	thread.start()
	return thread


def _resolve_main_loop_exit(
	global_rank: int,
	shutdown_flag: Optional[Any],
	error: BaseException,
	worker,
) -> str:
	"""Classify an error out of the main loop: this cohort's teardown, or fatal.

	The secondary exit.  The wedged collective itself returns NORMALLY once its
	communicator is aborted: the kernel exits, the event fires, and the rank is
	back in Python with no error at all, so the boundary check in the loop is
	what usually retires a worker.  The NEXT collective after an abort does
	raise, which is how a worker deep inside ``generate_persistent()`` gets out,
	and this is that path.

	An abort cannot be told from a real communicator failure by exception type:
	both arrive as an error from a collective.  The cohort shutdown flag is the
	only thing that separates them, and nothing but teardown sets it. Fatal
	errors with in-flight DMA or deferred DMA wait errors log their full
	traceback and flush handlers first, then run bounded quiesce before
	teardown (self-exiting only if DMA cannot drain). Otherwise the original
	error is re-raised untouched, including after a successful quiesce.
	"""
	# A boundary collective may fail after the local KV load was
	# launched but before its handle returns to the decode loop.
	async_dma = worker._ensure_async_dma()
	if async_dma.needs_shutdown_quiesce():
		if not _shutdown_requested(shutdown_flag):
			def _emit_fatal_before_quiesce() -> None:
				try:
					logging.error(
						"Rank %d: fatal main-loop error before DMA quiesce: %s",
						global_rank, error,
						exc_info=(type(error), error, error.__traceback__),
					)
				except BaseException:
					pass
				try:
					flush_logs_before_exit()
				except BaseException:
					pass

			try:
				diag = threading.Thread(
					target=_emit_fatal_before_quiesce,
					name=f"worker-fatal-diag-{global_rank}",
					daemon=True,
				)
				diag.start()
				diag.join(timeout=_SHUTDOWN_PRE_EXIT_DIAG_TIMEOUT_S)
			except BaseException:
				pass
		worker._quiesce_decode_for_cohort_shutdown()
	if not _shutdown_requested(shutdown_flag):
		raise error
	abort_warn_done = threading.Event()

	def _emit_abort_warning() -> None:
		try:
			logging.warning(
				"Rank %s: main loop left through the shutdown abort; running the "
				"ordered teardown",
				global_rank,
				exc_info=error,
			)
		except BaseException:
			pass
		finally:
			abort_warn_done.set()

	try:
		threading.Thread(
			target=_emit_abort_warning,
			name=f"worker-abort-warn-{global_rank}",
			daemon=True,
		).start()
		abort_warn_done.wait(timeout=_SHUTDOWN_PRE_EXIT_DIAG_TIMEOUT_S)
	except BaseException:
		pass
	return EXIT_PATH_ABORT


def _destroy_process_groups_in_creation_order() -> None:
	"""Destroy torch.distributed subgroups in reverse numeric creation order.

	PyTorch's ``destroy_process_group(None)`` sorts ``_world.pg_names`` as
	strings (``"2" > "11" > "1"``). On 2D meshes with >= 10 subgroups (such as
	4x8 TP+DP deployments), node 0's TP group (``"1"``) sorts after DP groups
	``"10".."20"`` while nodes 1..3's TP groups (``"2".."4"``) sort before
	them, causing an AB-BA deadlock inside ``ncclCommDestroy`` during
	``/v1/workers/restart``. Destroying non-WORLD subgroups in reverse numeric
	creation order first establishes one globally acyclic teardown order across
	every rank before tearing down WORLD.
	"""
	c10d = sys.modules.get("torch.distributed.distributed_c10d")
	if c10d is None:
		dist.destroy_process_group()
		return
	GroupMember = c10d.GroupMember
	_world = c10d._world

	world_pg = GroupMember.WORLD
	subgroups = [
		(pg, name)
		for pg, name in list(_world.pg_names.items())
		if pg is not world_pg
	]

	def _creation_sort_key(item):
		_, name = item
		try:
			return (1, int(name), "")
		except (TypeError, ValueError):
			return (0, 0, str(name))

	for pg, _ in sorted(subgroups, key=_creation_sort_key, reverse=True):
		dist.destroy_process_group(pg)
	dist.destroy_process_group()


def _worker_shutdown_callback_impl(
	aborted: Optional[threading.Event] = None,
	shutdown_flag: Optional[Any] = None,
	teardown_state: Optional[dict[str, bool]] = None,
) -> None:
	"""Shared signal-callback teardown of process groups.

	Invoked inside a POSIX signal handler immediately before ``os._exit`` and
	therefore MUST NOT acquire non-reentrant locks.  Skip destruction whenever
	abort dispatch is active or completed, whenever cohort shutdown is active
	(watchdog armed), or whenever destruction has already started, preventing
	concurrent abort-vs-destroy races and c10d re-entrancy deadlocks.
	"""
	if (
		(aborted is not None and aborted.is_set())
		or (shutdown_flag is not None and _shutdown_requested(shutdown_flag))
		or (
			teardown_state is not None
			and (
				teardown_state.get("abort_dispatching", False)
				or teardown_state.get("destroy_started", False)
			)
		)
	):
		return
	if teardown_state is not None:
		teardown_state["destroy_started"] = True
		if (
			(aborted is not None and aborted.is_set())
			or (shutdown_flag is not None and _shutdown_requested(shutdown_flag))
			or teardown_state.get("abort_dispatching", False)
		):
			return
	try:
		if dist.is_available() and dist.is_initialized():
			_destroy_process_groups_in_creation_order()
	except BaseException:
		pass


def _setup_nccl_env():
	"""
	Set up NCCL environment variables for better reliability in multi-node setups.
	These should be set before any NCCL operations.
	"""
	# Increase connection timeout and retry attempts
	# NCCL_SOCKET_TIMEOUT: timeout in milliseconds for socket operations (default: varies)
	if "NCCL_SOCKET_TIMEOUT" not in os.environ:
		os.environ["NCCL_SOCKET_TIMEOUT"] = "300000"  # 5 minutes in ms

	# NCCL_NET_RETRY_COUNT: number of retries for network operations
	if "NCCL_NET_RETRY_COUNT" not in os.environ:
		os.environ["NCCL_NET_RETRY_COUNT"] = "100"  # More retries (default is ~10)

	# TORCH_NCCL_ENABLE_MONITORING: Disable NCCL HeartbeatMonitor entirely
	# The default 60s timeout can cause false positives during CPU-bound operations
	# (e.g., tokenizing large batches). Setting TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=0
	# does NOT disable it - it sets timeout to 0 which fails immediately.
	# Use TORCH_NCCL_ENABLE_MONITORING=0 to actually disable monitoring.
	if os.environ.get("TORCH_NCCL_ENABLE_MONITORING") is None:
		os.environ["TORCH_NCCL_ENABLE_MONITORING"] = "0"
		logging.info("Disabled NCCL HeartbeatMonitor (TORCH_NCCL_ENABLE_MONITORING=0)")

	# NCCL_BUFFSIZE: buffer size for NCCL operations (default: 4MB)
	# Larger buffer improves throughput for multi-node communication
	if "NCCL_BUFFSIZE" not in os.environ:
		os.environ["NCCL_BUFFSIZE"] = "16777216"  # 16MB buffer size

	# NCCL_ALGO: force deterministic tree algorithm only when
	# BATCHGEN_DETERMINISTIC is set. Tree has fixed reduction order but
	# ~1.3-2× slower than ring on intra-node NVLink for the ~1.5 MiB MoE
	# allreduce payloads we issue per layer. Default (unset) lets NCCL
	# auto-select per payload size — measured 49 ms/step → expected
	# 20-30 ms/step on the MoE allreduce tail.
	# Enable BATCHGEN_DETERMINISTIC=1 to re-pin tree for repetition-
	# regression reproductions.
	_deterministic = os.environ.get("BATCHGEN_DETERMINISTIC", "0").lower() in (
		"1", "true", "yes", "on")
	if _deterministic:
		os.environ.setdefault("NCCL_ALGO", "allreduce:tree")
		logging.info(
			"BATCHGEN_DETERMINISTIC=1 → NCCL_ALGO=allreduce:tree "
			"(deterministic reductions)")
	else:
		logging.info(
			"NCCL_ALGO not forced — NCCL auto-select "
			"(ring/tree per payload; ~1.3-2× faster than pinned tree)")

	# NCCL_NVLS_ENABLE: disable NVLS (NVLink-SHARP, in-switch reduction) by
	# default. NVLS requires multicast buffer registration, and NCCL registers
	# buffers *during CUDA-graph capture*. Our decode path captures allreduce
	# across all MoE layers for every bucket (e.g. K2.5 / GLM-5 whole-model
	# graph = 16 buckets × 60 layers), so NVLS adds ~88 ms/op of multicast
	# registration → ~5.5 s/bucket, ~80 s total capture. NVLS gives no runtime
	# benefit at our small decode allreduce sizes (≤7 MB; measured replay equal
	# or slightly faster with NVLS off), so it is pure cost here. Disabling it
	# cuts whole-model capture ~80 s → ~4 s with no decode-throughput/accuracy
	# regression (validated on K2.5 L2). NVLS targets large-tensor training
	# allreduce; export NCCL_NVLS_ENABLE=1 to re-enable for such workloads.
	# Must be set before NCCL comm init (ncclCommInitRank reads it per-comm).
	if os.environ.get("NCCL_NVLS_ENABLE") is None:
		os.environ["NCCL_NVLS_ENABLE"] = "0"
		logging.info(
			"NCCL_NVLS_ENABLE=0 (NVLS off — avoids multicast registration cost "
			"during CUDA-graph capture; export NCCL_NVLS_ENABLE=1 to re-enable)")

	# NCCL_GRAPH_REGISTER: disable automatic CUDA-graph user-buffer registration
	# by default. On NCCL 2.27+ with PyTorch expandable_segments:True VMM pools,
	# automatic graph registration registers 20 MiB virtual-memory segments over
	# InfiniBand (e.g. multi-node DP-full AllGather >= 2 MiB), which can deadlock
	# in recvProxyProgress (reg=1, posted>0, received=0) on graph replay while
	# adding IB MR registration overhead during capture. Disabling it matches or
	# beats replay latency with zero user-buffer MR registrations; export
	# NCCL_GRAPH_REGISTER=1 to opt back in explicitly. Must be set before NCCL
	# communicator initialization.
	if os.environ.get("NCCL_GRAPH_REGISTER") is None:
		os.environ["NCCL_GRAPH_REGISTER"] = "0"
		logging.info(
			"NCCL_GRAPH_REGISTER=0 (graph auto-registration off — avoids "
			"NCCL IB recvProxyProgress deadlocks under expandable_segments VMM "
			"pools; export NCCL_GRAPH_REGISTER=1 to re-enable)")


def server_worker_main(
	rank_idx: int,
	request_queue: mp.Queue,
	response_queue: mp.Queue,
	args: BatchGenWorkerArgs,
	ready_event: Optional[mp.Event] = None,
	fatal_ack_event: Optional[mp.Event] = None,
	shutdown_flag: Optional[Any] = None,
	rendezvous_flag: Optional[Any] = None,
	phase_record: Optional[Any] = None,
):
	from batchgen.worker.engine.composition_root import ensure_kv_catalog_initialized

	ensure_kv_catalog_initialized()
	try:
		_server_worker_main_impl(
			rank_idx,
			request_queue,
			response_queue,
			args,
			ready_event,
			fatal_ack_event,
			shutdown_flag,
			rendezvous_flag,
			phase_record,
		)
	except Exception as e:
		global_rank = getattr(args, "global_rank", None)
		message = _bounded_worker_fatal(rank_idx, global_rank, e)
		publisher = None
		publisher_error = None
		if dist.is_available() and dist.is_initialized():
			try:
				publisher = threading.Thread(
					target=_publish_worker_fatal_to_store, args=(message,),
					name="worker-fatal-store", daemon=True,
				)
				publisher.start()
			except Exception:
				publisher_error = sys.exc_info()
		_send_worker_fatal_to_local_server(
			response_queue,
			message,
			ready_event,
			fatal_ack_event,
		)
		if publisher_error is not None:
			eventlog_process.log_bounded(
				logging.ERROR, "Failed to start worker fatal TCPStore publisher", exc_info=publisher_error,
			)
		elif publisher is not None:
			publisher.join(timeout=_WORKER_FATAL_STORE_TIMEOUT_S)
			if publisher.is_alive():
				eventlog_process.log_bounded(logging.ERROR, "Timed out publishing worker fatal through TCPStore")
		eventlog_process.log_bounded(
			logging.CRITICAL, "[FATAL] Unhandled exception in worker rank_idx=%s, global_rank=%s: %s",
			rank_idx, global_rank, e, exc_info=sys.exc_info(),
		)
		eventlog_process.run_bounded_diagnostic(
			lambda error=e: flight_recorder.dump(
				flight_recorder.TRIGGER_EXCEPTION, "unhandled worker exception", error
			),
			name="worker-fatal-dump",
		)
		# Do not enter distributed teardown after a rank fatal: peers may already
		# be stuck in a collective. The two launchers own process-tree cleanup.
		eventlog_process.flush_failed_startup_logs(timeout_s=0.05)
		eventlog_process.exit_process(1, "unhandled worker exception")


def _server_worker_main_impl(
	rank_idx: int,
	request_queue: mp.Queue,
	response_queue: mp.Queue,
	args: BatchGenWorkerArgs,
	ready_event: Optional[mp.Event] = None,
	fatal_ack_event: Optional[mp.Event] = None,
	shutdown_flag: Optional[Any] = None,
	rendezvous_flag: Optional[Any] = None,
	phase_record: Optional[Any] = None,
):
	"""
	The main loop for the GPU workers.
	Rank 0 acts as the coordinator, reading from the master process queue.
	All ranks receive the full global batch for coordinated scheduling.
	"""
	# Before anything else, including logging: tie this worker's life to the
	# server process.  SIGKILL is the only reliable parent-death signal here —
	# a Python-level handler cannot run while this thread is inside a native
	# collective, so the worker would survive as an orphan holding GPUs and SHM.
	die_with_parent()

	# Then logging: a spawned worker inherits no logging configuration, and
	# every input of its identity is already in args.
	eventlog_process.configure_process(
		"rank",
		node=args.nnode_rank,
		rank=args.local_world_size * args.nnode_rank + rank_idx,
		local_rank=rank_idx,
		cohort=args.log_cohort,
		run=eventlog_process.RunIdentity(args.run_id, args.run_started_at),
		log_dir=args.log_dir,
		level=args.log_level,
	)
	# Every rank keeps its last events in a ring next to its JSONL file, where
	# a fatal exception, a watchdog timeout or a native crash leaves them.
	recorder = flight_recorder.install()

	# Step 0.0: Join this run's liveness lock.  A spawned worker inherits no
	# descriptor, so it opens the server-created file itself and never closes it;
	# while any process of the run holds it LOCK_SH, a later run of this instance
	# cannot take it LOCK_EX and so cannot reclaim this run's resources.
	global _run_lock_file
	# args.runtime_dir IS the run directory holding the liveness lock file.
	_run_lock_file = hold_run_lock(args.runtime_dir)

	# Step 0.1: Install signal handlers so workers respond to Ctrl+C
	# This is critical for multi-node setups where node 1 workers might be
	# blocked in NCCL operations when node 0 is killed.  Share the lock-free
	# teardown state with the signal callback so SIGTERM during cohort shutdown
	# or after abort dispatch never races active abort threads or re-enters
	# process-group destruction (and never acquires teardown_lock in a signal
	# handler).
	loop_exited = threading.Event()
	aborted = threading.Event()
	teardown_lock = threading.Lock()
	teardown_state: dict[str, bool] = {
		"abort_dispatching": False,
		"destroy_started": False,
	}

	def _worker_shutdown_callback():
		"""Cleanup callback when worker receives termination signal."""
		_worker_shutdown_callback_impl(
			aborted=aborted,
			shutdown_flag=shutdown_flag,
			teardown_state=teardown_state,
		)

	install_worker_signal_handlers(_worker_shutdown_callback)

	# Step 0.5: Set up NCCL environment for reliability
	_setup_nccl_env()
	
	# Step 1: Hydrate the rank of this process
	visible_device_count = torch.cuda.device_count()
	if visible_device_count < args.local_world_size:
		raise RuntimeError(
			f"local_world_size={args.local_world_size} exceeds visible GPU count "
			f"{visible_device_count}"
		)
	args.local_rank = rank_idx
	args.global_rank = args.local_world_size * args.nnode_rank + rank_idx
	args.device = args.local_rank

	# What this cohort runs: the revision of the tree it imports from, taken
	# here, before the model build imports the model code, by the one rank per
	# node that publishes it with the deployment capacity below.
	code_identity = compute_code_identity() if args.local_rank == 0 else None

	# This rank's slot in the server's shared startup-phase record.  Slot 0 is
	# the server itself, so the local ranks take the slots after it.  Phases are
	# entered back to back below rather than wrapped: the entries bracket code
	# that exits the process on failure, and entering the next phase ends the
	# previous one, so no second of a rank's pre-readiness life escapes a budget.
	# A worker spawned without a record (tests, the legacy launcher) reports to
	# the null reporter instead, which still validates every phase name.
	phase_reporter = (
		NULL_STARTUP_PHASE_REPORTER
		if phase_record is None
		else phase_record.reporter(
			startup_phase_slot(
				island_id=args.island_id,
				local_rank=rank_idx,
				ranks_per_island=args.local_world_size,
			)
		)
	)

	# The NUMA nodes this rank's island may place host memory on, resolved
	# by the server before it first-touched the shared regions. An explicit
	# set is re-validated against this process's own cpuset and affinity, so
	# a rank that cannot honour its island's placement fails before it
	# allocates anything rather than silently placing pages elsewhere.
	allowed_numa_nodes = tuple(args.allowed_numa_nodes)
	if allowed_numa_nodes:
		from batchgen.hardware.numa import validate_allowed_numa_nodes

		allowed_numa_nodes = validate_allowed_numa_nodes(allowed_numa_nodes)
	logging.info(
		"Worker identity: generation=%s island=%d local_rank=%d allowed_numa_nodes=%s",
		args.log_cohort, args.island_id, rank_idx, list(allowed_numa_nodes) or "unrestricted",
	)

	# 2. Initialize Process Group
	logging.info(f"Starting BatchGen Worker on local rank {args.local_rank}, global rank {args.global_rank}")

	# Set CUDA device before init_process_group so NCCL uses the correct device context
	torch.cuda.set_device(args.local_rank)

	# The rendezvous below and the NCCL warmup after it are one phase: both
	# complete for every rank together or for none, so a rank that sits in
	# either past its budget is a rank the cohort will never finish without.
	phase_reporter.enter(PHASE_COMMUNICATOR_INIT)
	try:
		pg_kwargs = dict(
			backend="nccl",
			init_method="tcp://" + args.dist_init_addr,
			world_size=args.world_size,
			rank=args.global_rank,
			timeout=timedelta(seconds=3600),
		)
		# device_id requires torch >= 2.8
		import inspect
		if 'device_id' in inspect.signature(dist.init_process_group).parameters:
			pg_kwargs['device_id'] = torch.device(f"cuda:{args.local_rank}")
		dist.init_process_group(**pg_kwargs)
	except Exception as e:
		logging.error(f"Failed to initialize process group: {e}")
		sys.exit(1)
	logging.info(f"Process group initialized for rank {args.global_rank}/{args.world_size}.")
	# Tell the server this cohort is past its rendezvous.  Until this point a
	# rank has built no engine and mapped no weights -- BatchGenWorker is
	# constructed further down -- so a teardown here needs no ordered exit and
	# cannot be reached by the queue sentinel anyway.  The rendezvous completes
	# for all ranks together, so one store speaks for the cohort; it is a plain
	# store into lock-free shared memory, which the teardown owner can read
	# without ever blocking on a dead rank's lock.
	if rendezvous_flag is not None:
		rendezvous_flag.value = 1
	_start_worker_fatal_monitor(
		args.global_rank,
		response_queue,
		ready_event,
		fatal_ack_event,
	)

	# CRITICAL: Warmup NCCL connections before entering server loop
	# This ensures all inter-node NCCL connections are fully established
	# before any application-level communication happens.
	# Without this, the first collective may fail with "Connection refused"
	# if remote ranks haven't fully initialized their NCCL listeners.
	try:
		logging.debug(f"Rank {args.global_rank}: Starting NCCL connection warmup...")

		# Step 1: Simple barrier to ensure all ranks have reached this point
		dist.barrier()
		logging.debug(f"Rank {args.global_rank}: Barrier 1 passed")

		# Step 2: Small all_reduce to establish actual NCCL connections
		# NCCL lazily establishes connections, so we force it here
		warmup_tensor = torch.ones(1, device=f"cuda:{args.local_rank}")
		dist.all_reduce(warmup_tensor, op=dist.ReduceOp.SUM)
		torch.cuda.synchronize()

		expected = float(args.world_size)
		if abs(warmup_tensor.item() - expected) > 1e-6:
			raise RuntimeError(f"NCCL warmup failed: expected {expected}, got {warmup_tensor.item()}")
		logging.debug(f"Rank {args.global_rank}: all_reduce warmup passed")

		# Step 3: Test broadcast_object_list specifically since that's what fails
		test_obj = [args.global_rank] if args.global_rank == 0 else [None]
		dist.broadcast_object_list(test_obj, src=0)
		if test_obj[0] != 0:
			raise RuntimeError(f"broadcast_object_list warmup failed: got {test_obj[0]}")
		logging.debug(f"Rank {args.global_rank}: broadcast_object_list warmup passed")

		# Final barrier to ensure all warmup is complete
		dist.barrier()
		logging.info(f"Rank {args.global_rank}: NCCL warmup complete")
		
	except Exception as e:
		logging.error(f"Rank {args.global_rank}: NCCL warmup failed: {e}")
		logging.error("This usually indicates a network issue or startup race condition.")
		logging.error("Try restarting the server or check network connectivity between nodes.")
		sys.exit(1)

	# The pool starts under the server's debug state: rank 0 carries it from
	# the server and every rank takes rank 0's value here, before the worker
	# is built, so a key baked into captured graphs is in force for the
	# start-up warm-up on every node.
	start_debug_state = [args.debug_state if args.global_rank == 0 else None]
	dist.broadcast_object_list(start_debug_state, src=0)
	args.debug_state = start_debug_state[0]

	# 2. Instantiate the BatchGenWorker
	phase_reporter.enter(PHASE_MODEL_BUILD)
	worker = BatchGenWorker(args)
	# From here the worker reports the finer phases of its own startup pass
	# into the same slot; each entry restarts the budget for the step it names.
	worker.set_startup_phase_reporter(phase_reporter)

	# Kimi-K3 finishes its workload-independent one-time work — model build,
	# resident-EP decode shards, streamed-SP8 buffers and the H2D weight
	# schedule — BEFORE the readiness signal below, so a server that reports
	# ready can serve its first request immediately. Exact model ids only
	# (model_name_utils.PRE_READINESS_STARTUP_MODEL_IDS): the sibling
	# Kimi-Linear checkpoints share the architecture but not this lifecycle.
	# Any failure propagates and the worker never signals ready.
	if runs_startup_before_readiness(args.model_name):
		worker.prepare_pre_readiness_startup()
	try:
		with eventlog_process.defer_startup_logs():
			worker.prepare_deployment()
			# Every node's scheduler receives its local rank-zero worker's resolved
			# length, including after restart. Publish before the readiness signal.
			# The startup decode transient rides the same publication; it is already
			# reduced over every rank, and is report-only. So does the code identity,
			# with the restart epoch that spawned this cohort, which names its
			# generation.
			if args.local_rank == 0:
				response_queue.put({
					"type": "deployment_capacity",
					"max_model_len": worker.model_context_length,
					"startup_transient": worker.startup_transient,
					"code_identity": code_identity.as_dict(),
					"server_config": worker._worker_lifecycle_engine.server_config,
					"cohort": args.log_cohort,
				})

			# CRITICAL: Barrier after worker init to ensure all ranks complete cudaHostRegister
			# The Host KV pinned memory registration can take 200+ seconds and varies per rank.
			# Without this barrier, faster ranks will start the main loop and attempt collective
			# operations while slower ranks are still initializing, causing NCCL errors.
			eventlog_process.emit_or_defer_startup_log(
				lambda r=args.global_rank: logging.info(f"Rank {r}: Worker initialized, waiting for all ranks at barrier...")
			)
			phase_reporter.enter(PHASE_COMMUNICATOR_INIT)
			dist.barrier()
			eventlog_process.emit_or_defer_startup_log(
				lambda r=args.global_rank: logging.info(f"Rank {r}: All ranks ready, entering main loop.")
			)
			# Past every tracked phase: this rank is about to report itself ready, and
			# an idle slot carries no budget, so nothing below is watched by it.
			phase_reporter.leave()

			# Ready means fully warm: every deliberate compile and capture ran above,
			# so the late-compile guard arms before the ready signal and reports any
			# later compile as a defect.
			worker.arm_late_compile_guard_at_readiness()

			# Each launcher owns a node-local event, so local rank 0 must signal its own
			# WorkerManager. The global barrier above proves all workers are ready first.
			_signal_local_worker_manager_ready(
				ready_event,
				local_rank=args.local_rank,
				global_rank=args.global_rank,
			)

			# 2.6. Arm the watchdogs AT THE READINESS BOUNDARY — after the all-rank
			# barrier and the ready signal above — never at worker spawn. Weight
			# loading legitimately runs longer than watchdog_timeout with no
			# heartbeats (a real 4-node start was killed mid-load by a watchdog armed
			# at spawn), and startup has its own independent guards: the server-side
			# startup-phase watchdog, the --startup-timeout whole-startup deadline,
			# and the restart coordinator's peer heartbeats. The hang watchdog's job
			# is the SERVING phase only. Every cohort respawn — initial start,
			# /v1/workers/restart, debug-state rewarm — re-runs this function, so a
			# restart window is a new startup window: not armed until the pool
			# serves again.
			watchdog_timeout = getattr(args, 'watchdog_timeout', None)
			watchdog_test_stuck_time = getattr(args, 'watchdog_test_stuck_time', 0.0)
			watchdog = Watchdog.create(
				debug_name=f"worker-{args.global_rank}",
				watchdog_timeout=watchdog_timeout,
				soft=False,  # Hard mode: kill parent process on timeout
				test_stuck_time=watchdog_test_stuck_time,
				dump_info=recorder.watchdog_dump_info(f"worker-{args.global_rank}"),
			)
			if watchdog_timeout:
				eventlog_process.emit_or_defer_startup_log(
					lambda r=args.global_rank, t=watchdog_timeout: logging.info(
						"Rank %s: Watchdog armed at readiness with timeout=%ss", r, t,
					)
				)
			# Pass watchdog to worker for fine-grained feeding during inference.
			# Until here worker._watchdog is None and every feed/disable path is
			# None-safe, so the whole startup runs unwatched by design.
			worker.set_watchdog(watchdog)

			# The decode-step watchdog likewise only exists from readiness — and it
			# additionally starts disabled (set_decode_watchdog): enabled only inside
			# decode loops, so it never counts worker init, CUDA graph capture, or
			# NCCL warmup.
			decode_step_timeout = getattr(args, 'decode_step_timeout', None)
			decode_watchdog = Watchdog.create(
				debug_name=f"decode-{args.global_rank}",
				watchdog_timeout=decode_step_timeout,
				soft=False,  # Hard mode: kill parent process on timeout
				dump_info=recorder.watchdog_dump_info(f"decode-{args.global_rank}"),
			)
			if decode_step_timeout:
				eventlog_process.emit_or_defer_startup_log(
					lambda r=args.global_rank, t=decode_step_timeout: logging.info(
						"Rank %s: Decode watchdog initialized with timeout=%ss", r, t,
					)
				)
			worker.set_decode_watchdog(decode_watchdog)

			# 2.7. Let the decode loop see this cohort's teardown.
			#
			# The loop boundary below is reached only between batches; a worker inside
			# generate_persistent() spends its life in the decode loop and would never
			# test the flag there.  That matters because the abort's release is silent
			# and finite: the freed rank resumes stepping and then re-wedges, so the
			# only code that can retire it is the decode loop itself.
			#
			# The seam is a zero-argument probe set on the worker, matching the watchdog
			# setters above, and it is deliberately a callable rather than the flag: the
			# flag's shape (lock-free shared byte, plain load, no handshake) is this
			# module's contract with WorkerManager and stays here, while the worker only
			# ever asks a yes/no question.  Set before the loop and never cleared, so
			# the probe cannot be missing on any path that reaches decode.
			worker.set_cohort_shutdown_probe(lambda: _shutdown_requested(shutdown_flag))

			# 3. Long-lived server loop
			global_rank = args.global_rank

			# NCCL timeout prevention strategy:
			# The problem: NCCL watchdog times out if a collective operation doesn't complete within timeout.
			# When Rank 0 is blocking on request_queue.get() while other ranks wait on broadcast,
			# NCCL will timeout if no work arrives.
			#
			# Solution: Rank 0 uses non-blocking queue.get with timeout, then all ranks periodically
			# perform a lightweight collective to keep NCCL alive (heartbeat pattern).
			QUEUE_POLL_TIMEOUT = 30.0  # Rank 0 polls queue every 30 seconds

			eventlog_process.emit_or_defer_startup_log(
				lambda r=global_rank: logging.info("Entering main server loop on rank %s.", r)
			)

			# The abort watchdog is armed with the loop and reacts to the cohort
			# shutdown flag alone, so arming it here cannot affect serving.
			_start_shutdown_abort_watchdog(
				global_rank,
				shutdown_flag,
				loop_exited,
				aborted,
				teardown_lock=teardown_lock,
				teardown_state=teardown_state,
			)
	except BaseException:
		eventlog_process.discard_deferred_startup_logs(retain_diagnostics=True)
		raise
	eventlog_process.flush_deferred_startup_logs(timeout_s=0.05)

	exit_path = EXIT_PATH_SENTINEL
	try:
		while True:
			# --- STEP 0: Teardown boundary check ---
			# The PRIMARY exit toward the ordered teardown.  An aborted
			# collective does not raise: the kernel exits, the event fires,
			# and the rank returns normally with no error at all.  A guard
			# that only routes exceptions therefore never fires, which is
			# exactly how the first attempt at this fix failed validation.
			# Testing the flag here is what actually retires the rank.
			if _shutdown_requested(shutdown_flag):
				exit_path = EXIT_PATH_ABORT if aborted.is_set() else EXIT_PATH_FLAG
				logging.info(
					"Rank %s: shutdown flag observed at the loop boundary; "
					"running the ordered teardown",
					global_rank,
				)
				break

			# --- STEP 1: Data Acquisition with heartbeat to prevent NCCL timeout ---
			task_data = None
			work_available = False

			while not work_available:
				# Same boundary, one level in.  An idle rank blocks in the
				# heartbeat broadcast below, and an aborted broadcast returns
				# to THIS loop's top, not the outer one.  Stop polling and let
				# the single check above decide and log.
				if _shutdown_requested(shutdown_flag):
					break
				if global_rank == 0:
					# Rank 0: Non-blocking poll on queue with timeout
					try:
						task_data = request_queue.get(timeout=QUEUE_POLL_TIMEOUT)
						work_available = True
					except Exception:
						# Queue.get timeout - no work yet, signal others
						work_available = False

				# All ranks synchronize on work availability status
				# This is a fast broadcast (single int) that keeps NCCL alive
				status_tensor = torch.tensor([1 if work_available else 0], dtype=torch.int32, device='cuda')
				dist.broadcast(status_tensor, src=0)
				work_available = status_tensor.item() == 1

				if not work_available:
					# No work yet - this broadcast acts as a heartbeat to prevent NCCL timeout
					# Also feed watchdog to prevent false stuck detection during idle periods
					watchdog.feed()
					# Loop back and poll again
					continue

			if not work_available:
				# The poll loop above only ends without work when the shutdown
				# flag stopped it, so go back to the boundary check and retire
				# there.  Unreachable on every pre-existing path.
				continue

			# --- STEP 2: Broadcast full task to all ranks ---
			task_container = [task_data]
			dist.broadcast_object_list(task_container, src=0)
			task_data = task_container[0]

			# --- STEP 3: Shutdown Check ---
			if task_data is None:
				logging.info(f"Rank {global_rank} received shutdown signal. Exiting worker.")
				break

			# --- STEP 3.5: a debug state published before the pool's init ---
			if isinstance(task_data, dict) and task_data.get("type") == "debug_state":
				worker.receive_debug_state(task_data.get("state"), at_start=True)
				continue

			# --- STEP 3.6: Pool mode — "init" message triggers persistent generate() ---
			if isinstance(task_data, dict) and task_data.get("type") == "init":
				logging.info(f"Rank {global_rank}: Pool mode init received")
				try:
					current_max_output = task_data.get("max_output_len", 4096)

					# Initialize worker with pool capacity (no sequences yet)
					worker.Init(None, current_max_output, 0)

					# Set admission and response queues for persistent generate()
					worker.set_admission_queue(request_queue)
					worker.set_response_queue(response_queue)
					worker._publish_trajectory_pool_capacity()

					if global_rank == 0:
						logging.info(
							f"[POOL] Worker initialized (max_pool_size={args.max_pool_size}). "
							f"Entering persistent generate() loop."
						)

					# Enter persistent generate() — blocks until shutdown
					# generate() starts with empty global_batch, polls for admissions
					worker.generate_persistent()

				except Exception as e:
					logging.error(f"Error in pool mode on rank {global_rank}: {e}", exc_info=True)
					# Let the outer worker boundary publish this rank's exact traceback
					# through the TCPStore sideband and its node-local response queue.
					raise

				# The decode-step boundary exit.  A rank freed by the abort
				# leaves its decode loop through the probe set above and
				# arrives here with no exception, having issued no further
				# GPU or collective work -- an ordered exit, and the one the
				# survivors of a mid-decode cohort death take.  The worker
				# reports having taken it rather than this being inferred from
				# the flag: a pool shutdown that merely coincided with teardown
				# is a different path and must not claim this marker.  The
				# pool_shutdown sentinel below is skipped: the cohort it would
				# report to is the one being torn down.
				if worker.cohort_shutdown_observed:
					exit_path = EXIT_PATH_DECODE_BOUNDARY
					logging.info(
						"Rank %s: shutdown flag observed at the decode-step "
						"boundary; running the ordered teardown",
						global_rank,
					)
					break

				# Pool mode exits here — send shutdown sentinel and break
				if global_rank == 0:
					response_queue.put({"type": "pool_shutdown"})
				break

			# --- STEP 4: No other message shape is served ---
			# The legacy non-pool inference path was removed; the batch API is the
			# only way in. The message was broadcast above, so every rank reaches
			# this line together and raises into the outer fatal boundary rather
			# than leaving one rank behind in a collective.
			if isinstance(task_data, dict) and "prompts" in task_data:
				raise LegacyInferenceDeprecated()
			raise RuntimeError(
				f"Rank {global_rank}: unexpected worker message: {task_data!r}"
			)
	except BaseException as exc:
		# The SECONDARY exit.  A worker deep inside generate_persistent() never
		# reaches the boundary check above, and the first collective it issues
		# AFTER its communicator was aborted raises; this is that path.  It is
		# the ONE guard -- the collective call sites inside the loop are
		# deliberately left alone -- and it re-raises anything that arrives
		# without the shutdown flag set, so a genuine failure stays fatal.
		exit_path = _resolve_main_loop_exit(global_rank, shutdown_flag, exc, worker)
	finally:
		# Tell the watchdog the loop is done BEFORE the ordered teardown below:
		# that teardown releases a large registered mapping and can take
		# minutes, and it must never be mistaken for a loop still running and
		# aborted underneath.  teardown_lock serializes publishing loop_exited
		# against the watchdog's aborted/abort_dispatching check; normal
		# process-group destruction below coordinates lock-free with the
		# signal callback via teardown_state["destroy_started"] and aborted
		# (the rare both-yield overlap proceeds straight to _exit_process ->
		# os._exit, with manager SIGKILL fallback if wedged in a native call).
		with teardown_lock:
			loop_exited.set()

	# Cleanup.  Keep the engine alive until its worker threads stop, then drop
	# the storage mapping only after all non-owning references are gone.  The
	# abort does not touch any of this: it only tears down communicators.
	_shutdown_worker_runtime(worker)
	# The worker's runtime is gone; it no longer owns the model phase state.
	release_process_phase_state(worker)
	# Skipped once this worker's communicators were aborted.  Its no-group form
	# shuts groups down in the SAME reverse-name order the all-groups abort
	# uses (torch 2.8.0 distributed_c10d.py:2183-2186, torch 2.14.1
	# :3017-3020), so after an abort it is both pointless and a fresh chance to
	# block on a sibling communicator -- the exact failure mode the per-group
	# abort exists to avoid.
	if dist.is_available() and dist.is_initialized() and not aborted.is_set():
		teardown_state["destroy_started"] = True
		_destroy_process_groups_in_creation_order()
	logging.info(
		"[shutdown] worker exit path=%s rank=%s", exit_path, global_rank
	)
