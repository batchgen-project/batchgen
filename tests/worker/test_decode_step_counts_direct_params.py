from dataclasses import FrozenInstanceError, fields
from inspect import Parameter, signature

import pytest

from batchgen.worker.decode_engine import DecodeStepCountOutcome, advance_decode_step_counts


def test_decode_step_counts_direct_params_contract():
    parameters = signature(advance_decode_step_counts).parameters
    assert tuple(parameters) == ("local_iteration", "cumulative_decode_iterations")
    assert all(
        parameter.kind is Parameter.KEYWORD_ONLY and parameter.default is Parameter.empty
        for parameter in parameters.values()
    )

    outcome = DecodeStepCountOutcome(local_iteration=3, cumulative_decode_iterations=17)
    assert tuple(field.name for field in fields(outcome)) == (
        "local_iteration",
        "cumulative_decode_iterations",
    )
    with pytest.raises(FrozenInstanceError):
        outcome.local_iteration = 4


@pytest.mark.parametrize(
    "local_iteration, cumulative_decode_iterations, expected_local, expected_cumulative",
    [(3, 17, 4, 18), (0, 17, 1, 18), (3, 0, 4, 1)],
)
def test_advance_decode_step_counts(
    local_iteration, cumulative_decode_iterations, expected_local, expected_cumulative
):
    outcome = advance_decode_step_counts(
        local_iteration=local_iteration,
        cumulative_decode_iterations=cumulative_decode_iterations,
    )

    assert outcome == DecodeStepCountOutcome(
        local_iteration=expected_local,
        cumulative_decode_iterations=expected_cumulative,
    )
