"""Regression tests for worker NCCL environment defaults in _setup_nccl_env."""

from __future__ import annotations

import ast
import logging
import os
from pathlib import Path


_WORKER_LOOP_PATH = (
    Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "engine" / "server_worker_main_loop.py"
)


def _load_setup_nccl_env():
    source = _WORKER_LOOP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_WORKER_LOOP_PATH))
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_setup_nccl_env"
    )
    mod = ast.Module(body=[func_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {"os": os, "logging": logging}
    exec(compile(mod, str(_WORKER_LOOP_PATH), "exec"), ns)
    return ns["_setup_nccl_env"]


def test_setup_nccl_env_disables_graph_register_by_default(monkeypatch):
    setup_nccl_env = _load_setup_nccl_env()
    for key in (
        "NCCL_SOCKET_TIMEOUT",
        "NCCL_NET_RETRY_COUNT",
        "TORCH_NCCL_ENABLE_MONITORING",
        "NCCL_BUFFSIZE",
        "NCCL_ALGO",
        "NCCL_NVLS_ENABLE",
        "NCCL_GRAPH_REGISTER",
        "BATCHGEN_DETERMINISTIC",
    ):
        monkeypatch.delenv(key, raising=False)

    setup_nccl_env()

    assert os.environ["NCCL_GRAPH_REGISTER"] == "0"
    assert os.environ["NCCL_NVLS_ENABLE"] == "0"


def test_setup_nccl_env_preserves_explicit_graph_register_opt_in(monkeypatch):
    setup_nccl_env = _load_setup_nccl_env()
    monkeypatch.setenv("NCCL_GRAPH_REGISTER", "1")

    setup_nccl_env()

    assert os.environ["NCCL_GRAPH_REGISTER"] == "1"


def test_setup_nccl_env_runs_before_init_process_group():
    source = _WORKER_LOOP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_WORKER_LOOP_PATH))
    impl = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_server_worker_main_impl"
    )

    setup_line = None
    init_pg_line = None
    for node in ast.walk(impl):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "_setup_nccl_env":
                setup_line = node.lineno if setup_line is None else min(setup_line, node.lineno)
            elif isinstance(fn, ast.Attribute) and fn.attr == "init_process_group":
                init_pg_line = node.lineno if init_pg_line is None else min(init_pg_line, node.lineno)

    assert setup_line is not None, "_setup_nccl_env call missing from _server_worker_main_impl"
    assert init_pg_line is not None, "init_process_group call missing from _server_worker_main_impl"
    assert setup_line < init_pg_line, (
        f"_setup_nccl_env (line {setup_line}) must run before "
        f"init_process_group (line {init_pg_line})"
    )
