"""The Torch-ABI table: one pin per CUDA channel, read by the runtime preflight
without a second copy, and refusing an unlisted channel by name."""

import pathlib
import re
import subprocess
import sys

import pytest

from batchgen.hardware.torch_pins import (
    DEFAULT_CHANNEL,
    TORCH_PINS,
    accepted_torch,
    cuda_version_of,
    describe_accepted,
    libucx_package,
    pinned_torch,
    requirements_file,
    torch_matches,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_the_table_covers_every_supported_channel():
    assert set(TORCH_PINS) >= {"cu128", "cu130", "cu132"}
    assert DEFAULT_CHANNEL == "cu128"
    assert pinned_torch("cu128") == "2.9.0"
    assert pinned_torch("cu130") == "2.13.0"
    assert pinned_torch("cu132") == "2.15.0"


def test_every_channel_starts_with_an_installable_version():
    for channel, accepted in TORCH_PINS.items():
        assert accepted and not accepted[0].endswith("."), channel


@pytest.mark.parametrize("channel,cuda", [
    ("cu128", "12.8"), ("cu130", "13.0"), ("cu132", "13.2"),
])
def test_a_channel_encodes_its_cuda_version(channel, cuda):
    assert cuda_version_of(channel) == cuda


@pytest.mark.parametrize("channel,version", [
    ("cu128", "2.9.0+cu128"),
    ("cu130", "2.13.0"),
    ("cu130", "2.13.0+cu130"),
    ("cu130", "2.14.1+cu130"),
    ("cu132", "2.15.0+cu132"),
])
def test_an_accepted_version_matches(channel, version):
    assert torch_matches(channel, version)


@pytest.mark.parametrize("channel,version", [
    ("cu128", "2.13.0+cu128"),
    ("cu130", "2.9.0+cu130"),
    ("cu130", "2.15.0+cu130"),
    ("cu132", "2.14.1+cu132"),
])
def test_another_version_does_not_match(channel, version):
    assert not torch_matches(channel, version)


def test_a_series_prefix_is_described_as_a_series():
    assert describe_accepted("cu130") == "2.13.0 or 2.14.x"
    assert describe_accepted("cu128") == "2.9.0"


@pytest.mark.parametrize("resolve", [
    accepted_torch, pinned_torch, describe_accepted, requirements_file, libucx_package,
])
def test_an_unlisted_channel_is_refused_by_name(resolve):
    with pytest.raises(ValueError, match="'cu126' has no pinned Torch"):
        resolve("cu126")


def test_a_non_cuda_channel_is_refused_by_name():
    with pytest.raises(ValueError, match="does not encode a CUDA version"):
        cuda_version_of("rocm6")


@pytest.mark.parametrize("channel,wheel", [
    ("cu128", "libucx-cu12"), ("cu130", "libucx-cu13"), ("cu132", "libucx-cu13"),
])
def test_the_libucx_wheel_tracks_the_cuda_major(channel, wheel):
    assert libucx_package(channel) == wheel


def test_each_channel_names_its_own_requirements_file():
    assert requirements_file("cu130") == "requirements-cu130.txt"


def test_the_preflight_reads_the_table_rather_than_copying_it():
    source = (ROOT / "batchgen" / "runtime" / "runtime_preflight.py").read_text()
    assert "from batchgen.hardware.torch_pins import" in source
    assert not re.search(r"_TORCH_PINS\s*=", source)


def test_the_table_imports_without_torch():
    """Shell scripts read the table before Torch exists, so importing it must
    not pull Torch (or anything else) in."""
    out = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, %r); "
         "from batchgen.hardware.torch_pins import pinned_torch; "
         "print(pinned_torch('cu130'), 'torch' in sys.modules)" % str(ROOT)],
        capture_output=True, text=True, check=True,
    )
    assert out.stdout.split() == ["2.13.0", "False"]
