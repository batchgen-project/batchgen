"""Ordered feature capture contracts."""

import pytest

from batchgen.contracts.spec_algorithm import CaptureSpec


def test_dspark_pre_layer_hc_mean():
    spec = CaptureSpec(
        target_layer_ids=(37, 38, 39),
        stream_kind="pre_layer_hc_mean",
        hidden_width=5120,
        provenance="deepseek-v41-dspark",
    )
    assert spec.points == (
        (37, "pre_layer_hc_mean", 0),
        (38, "pre_layer_hc_mean", 1),
        (39, "pre_layer_hc_mean", 2),
    )


def test_unknown_stream_is_rejected():
    with pytest.raises(ValueError, match="unsupported capture stream"):
        CaptureSpec((37,), stream_kind="unknown")
