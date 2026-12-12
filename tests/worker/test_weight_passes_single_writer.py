"""Single-writer contract for WeightPasses."""

from batchgen.worker.weight_passes import WeightPasses
from tests.worker.state_writes import assert_single_writer


def test_weight_passes_has_no_external_writes():
    assert_single_writer(
        WeightPasses, vars(WeightPasses(core_engine=None, rank=0))
    )
