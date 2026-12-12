"""Single-writer contract for GraphRuntime."""

from batchgen.worker.graph_runtime import GraphRuntime
from tests.worker.state_writes import assert_single_writer


def test_graph_runtime_has_no_external_writes():
    assert_single_writer(GraphRuntime, GraphRuntime.__slots__)
