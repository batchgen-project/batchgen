"""Entry point for the BatchGen HTTP server with OpenAI-compatible API.

Usage:
    python -m batchgen.launch_http_server --model deepseek-ai/DeepSeek-V3 [options]

This launches the FastAPI server with:
- OpenAI-compatible batch API endpoints
- Direct inference endpoint
- Worker health monitoring via watchdog
"""

MODULE_CONTRACT = {
    "purpose": "Validate the HTTP server launch environment and start serving.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.worker.engine.composition_root",
        "batchgen.runtime.host_memory_preflight",
        "batchgen.runtime.kernel_compat",
        "batchgen.runtime.launch_readiness",
        "batchgen.runtime.runtime_preflight",
        "batchgen.server.http_server",
        "batchgen.server.server_args",
    ),
}

import logging
import sys
import traceback

from batchgen.runtime.kernel_compat import check_kernels_version

from batchgen.worker.engine.composition_root import ensure_kv_catalog_initialized
from batchgen.eventlog.process import (
    bound_logger_emissions,
    capture_and_flush_stdio_bounded,
    configure_process,
    install_bounded_exit_finalizer,
    is_plain_exit_code,
    log_bounded,
    normalize_exit_code,
    record_exit_code,
    new_run_identity,
    recording_exit,
    write_formatted_stream_bounded,
)
from batchgen.runtime.host_memory_preflight import (
    HostMemoryPlanError,
    run_host_memory_preflight,
)
from batchgen.runtime.launch_readiness import LaunchReadinessError, run_launch_readiness
from batchgen.runtime.runtime_preflight import RuntimePreflightError, run_runtime_preflight


# Keep argument parsing injectable without importing native extensions before
# main() arms bounded exit handling and checks the kernels package version.
prepare_server_args = None


def _load_prepare_server_args():
    from batchgen.server.server_args import prepare_server_args

    return prepare_server_args


def main():
    try:
        install_bounded_exit_finalizer(timeout_s=0.25)
        check_kernels_version()
        prepare_server_args_fn = (
            prepare_server_args if prepare_server_args is not None else _load_prepare_server_args()
        )
        ensure_kv_catalog_initialized()
        # argparse prints before raising SystemExit. Capture its output so a
        # full pipe cannot prevent status recording and bounded finalization.
        try:
            with capture_and_flush_stdio_bounded(timeout_s=0.25):
                server_args = prepare_server_args_fn()
        except ValueError as exc:
            record_exit_code(1)
            log_bounded(logging.ERROR, "Invalid arguments: %s", exc)
            sys.exit(1)
        except Exception as exc:
            record_exit_code(1)
            log_bounded(logging.ERROR, "Failed to parse arguments: %s", exc)
            sys.exit(1)

        # Node 0 names the run directory; every other node buffers its records
        # until it learns that name from node 0 over the restart control store.
        node_rank = server_args.node_rank
        run = (
            new_run_identity(server_args.runtime_identity.run_id)
            if node_rank == 0
            else None
        )
        configure_process(
            "server",
            node=node_rank,
            run=run,
            log_dir=server_args.log_dir,
            level=server_args.log_level,
            fallback_run_id=server_args.runtime_identity.run_id,
        )

        # A failed startup (uvicorn exits 3) leaves a process.exit record, and a
        # node other than 0 that ends before node 0 names the run still writes its
        # buffered records, under a run of its own.
        with recording_exit():
            _serve(server_args)
    except SystemExit as exc:
        code = normalize_exit_code(exc.code)
        if is_plain_exit_code(exc.code):
            record_exit_code(code)
            raise SystemExit(code) from None
        record_exit_code(1)
        payload = exc.code
        try:
            write_formatted_stream_bounded(
                sys.stderr, lambda: f"{payload}\n", timeout_s=0.25,
            )
        finally:
            raise SystemExit(1) from None
    except BaseException:
        record_exit_code(1)
        exc_info = sys.exc_info()
        try:
            write_formatted_stream_bounded(
                sys.stderr,
                lambda: "".join(traceback.format_exception(*exc_info)),
                timeout_s=0.25,
            )
        finally:
            raise SystemExit(1) from None


def _serve(server_args) -> None:
    install_bounded_exit_finalizer(timeout_s=0.25)
    log_bounded(logging.INFO, f"Starting BatchGen HTTP server for model: {server_args.model}")
    log_bounded(logging.INFO, f"Listen address: {server_args.listen_ip}:{server_args.listen_port}")
    log_bounded(logging.INFO, f"Watchdog timeout: {server_args.watchdog_timeout}s")

    try:
        with bound_logger_emissions((
            "batchgen.runtime.launch_readiness",
            "batchgen.runtime.runtime_preflight",
            "batchgen.runtime.host_memory_preflight",
        ), timeout_s=0.25):
            # First of the three startup gates: the node-level environment this
            # launch depends on -- mount flags, kernel watermarks, port ownership
            # and a bounded read of every path it names. Each of those used to be
            # discovered minutes in, from inside a staging copy or a rendezvous,
            # after the whole group had already committed its GPUs to the start.
            run_launch_readiness(server_args)
            # Run before importing worker_manager/http_server so missing native
            # dependencies fail before workers, SHM, ports, or model weights exist.
            run_runtime_preflight(server_args)
            # Same stage, same contract: the host memory this launch commits is
            # printed and checked against MemTotal before the first memfd, SHM
            # region or weight byte exists, so an overcommitted budget is refused
            # here instead of by the kernel OOM killer during warmup.
            run_host_memory_preflight(server_args)
        from batchgen.server.http_server import launch_server

        launch_server(server_args)
    except LaunchReadinessError as exc:
        install_bounded_exit_finalizer(timeout_s=0.25)
        record_exit_code(1)
        log_bounded(logging.ERROR, "Launch readiness failed: %s", exc)
        sys.exit(1)
    except RuntimePreflightError as exc:
        install_bounded_exit_finalizer(timeout_s=0.25)
        record_exit_code(1)
        log_bounded(logging.ERROR, "Runtime preflight failed: %s", exc)
        sys.exit(1)
    except HostMemoryPlanError as exc:
        install_bounded_exit_finalizer(timeout_s=0.25)
        record_exit_code(1)
        log_bounded(logging.ERROR, "Host memory preflight failed: %s", exc)
        sys.exit(1)
    except KeyboardInterrupt:
        log_bounded(logging.INFO, "Server shutdown requested")
    except RuntimeError as exc:
        record_exit_code(1)
        log_bounded(logging.ERROR, "Server error: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
