import fcntl
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest


SOURCE = (
    Path(__file__).parents[1] / "core" / "batchgen.cpp"
).read_text()


def _extract_brace_block(source: str, signature_pattern: str) -> str:
    match = re.search(signature_pattern, source)
    assert match is not None, f"signature not found: {signature_pattern}"
    brace_start = source.index("{", match.end() - 1)
    depth = 0
    for idx in range(brace_start, len(source)):
        ch = source[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[brace_start : idx + 1]
    raise AssertionError(f"unterminated block for {signature_pattern}")


def test_core_signal_handler_records_sender_identity():
    assert "SA_SIGINFO" in SOURCE
    assert "[BATCHGEN_SIGNAL] signal=" in SOURCE
    assert "sender_pid=" in SOURCE
    assert "sender_uid=" in SOURCE
    assert "si_code=" in SOURCE


def test_core_signal_handler_uses_shell_conventional_exit_status():
    assert "_exit(128 + signum)" in SOURCE


def test_batchgen_init_does_not_overwrite_python_signal_handlers():
    init_body = _extract_brace_block(SOURCE, r"void\s+BatchGen::Init\s*\(\s*\)\s*\{")
    assert "register_signal_handler" not in init_body


def test_core_signal_handler_is_async_signal_safe_and_nonblocking():
    handler_body = _extract_brace_block(
        SOURCE, r"void\s+signalHandler\s*\([^)]*\)\s*\{"
    )
    assert "Terminate(" not in handler_body
    assert "_exit(128 + signum)" in handler_body

    record_body = _extract_brace_block(
        SOURCE, r"void\s+write_signal_record\s*\([^)]*\)\s*\{"
    )
    assert "fstat(" in record_body
    assert "S_ISREG(" in record_body
    assert "F_SETFL" not in record_body


def _compile_signal_harness(tmp_path: Path) -> Path:
    compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler available")

    append_fn = _extract_brace_block(
        SOURCE, r"char\*\s+append_unsigned\s*\([^)]*\)\s*\{"
    )
    record_fn = _extract_brace_block(
        SOURCE, r"void\s+write_signal_record\s*\([^)]*\)\s*\{"
    )
    handler_fn = _extract_brace_block(
        SOURCE, r"void\s+signalHandler\s*\([^)]*\)\s*\{"
    )

    harness_cpp = tmp_path / "signal_harness.cpp"
    harness_bin = tmp_path / "signal_harness"
    harness_cpp.write_text(
        "#include <cstring>\n"
        "#include <signal.h>\n"
        "#include <sys/stat.h>\n"
        "#include <unistd.h>\n"
        "namespace {\n"
        f"char* append_unsigned(char* cursor, unsigned long long value) {append_fn}\n"
        f"void write_signal_record(int signum, siginfo_t* info) {record_fn}\n"
        f"void signalHandler(int signum, siginfo_t* info, void*) {handler_fn}\n"
        "}  // namespace\n"
        "int main() {\n"
        "    struct sigaction action {};\n"
        "    action.sa_sigaction = signalHandler;\n"
        "    action.sa_flags = SA_SIGINFO;\n"
        "    sigemptyset(&action.sa_mask);\n"
        "    sigaction(SIGTERM, &action, nullptr);\n"
        "    const char ready[] = \"READY\\n\";\n"
        "    (void)write(STDOUT_FILENO, ready, sizeof(ready) - 1);\n"
        "    for (;;) { pause(); }\n"
        "}\n"
    )
    subprocess.run(
        [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", str(harness_cpp), "-o", str(harness_bin)],
        check=True,
        capture_output=True,
        text=True,
    )
    return harness_bin


def test_core_signal_handler_concurrent_full_stderr_pipe_exits_without_blocking(tmp_path):
    harness_bin = _compile_signal_harness(tmp_path)

    read_fd, write_fd = os.pipe()
    try:
        # Fill shared stderr pipe completely before spawning so any pipe write() would block.
        flags = fcntl.fcntl(write_fd, fcntl.F_GETFL)
        fcntl.fcntl(write_fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
        chunk = b"X" * 4096
        while True:
            try:
                os.write(write_fd, chunk)
            except BlockingIOError:
                break
        fcntl.fcntl(write_fd, fcntl.F_SETFL, flags)

        procs = [
            subprocess.Popen(
                [str(harness_bin)],
                stdout=subprocess.PIPE,
                stderr=write_fd,
            )
            for _ in range(2)
        ]
        try:
            for proc in procs:
                assert proc.stdout is not None
                assert proc.stdout.readline() == b"READY\n"
            t0 = time.monotonic()
            for proc in procs:
                proc.send_signal(signal.SIGTERM)
            for proc in procs:
                rc = proc.wait(timeout=3.0)
                assert rc == 128 + int(signal.SIGTERM), f"unexpected rc={rc}"
            elapsed = time.monotonic() - t0
            assert elapsed < 2.0, f"concurrent signal handlers blocked for {elapsed:.2f}s"
            # Shared pipe flags must remain completely untouched.
            after_flags = fcntl.fcntl(write_fd, fcntl.F_GETFL)
            assert (after_flags & os.O_NONBLOCK) == 0
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.0)
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_core_signal_handler_records_identity_to_regular_stderr_file(tmp_path):
    harness_bin = _compile_signal_harness(tmp_path)
    log_path = tmp_path / "stderr.log"
    with log_path.open("wb") as log_file:
        proc = subprocess.Popen(
            [str(harness_bin)],
            stdout=subprocess.PIPE,
            stderr=log_file,
        )
        try:
            assert proc.stdout is not None
            assert proc.stdout.readline() == b"READY\n"
            proc.send_signal(signal.SIGTERM)
            rc = proc.wait(timeout=3.0)
            assert rc == 128 + int(signal.SIGTERM), f"unexpected rc={rc}"
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2.0)
    text = log_path.read_text()
    assert f"[BATCHGEN_SIGNAL] signal={int(signal.SIGTERM)}" in text
    assert f"sender_pid={os.getpid()}" in text
    assert f"target_pid={proc.pid}" in text
