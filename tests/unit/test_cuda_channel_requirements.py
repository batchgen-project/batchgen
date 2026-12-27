"""The ABI-bearing wheels live in the per-channel requirements files, never in
the channel-neutral requirements.txt, and every installer reads the Torch pin
from batchgen/hardware/torch_pins.py instead of carrying its own copy."""

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]

ABI_PIN = re.compile(r"^(torch|torchvision|triton|nvidia-[a-z0-9\-]*-cu\d+|libucx-cu\d+)\b")
CHANNEL_FILES = {
    "cu128": "libucx-cu12",
    "cu130": "libucx-cu13",
    "cu132": "libucx-cu13",
}


def _requirement_lines(path):
    return [
        line.strip() for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def test_the_neutral_requirements_carry_no_abi_pin():
    offenders = [
        line for line in _requirement_lines(ROOT / "requirements.txt")
        if ABI_PIN.match(line)
    ]
    assert not offenders, f"ABI pins belong in requirements-<channel>.txt: {offenders}"


def test_every_channel_file_is_listed_here():
    found = {path.stem.removeprefix("requirements-") for path in ROOT.glob("requirements-cu*.txt")}
    assert found == set(CHANNEL_FILES)


@pytest.mark.parametrize("channel,libucx", sorted(CHANNEL_FILES.items()))
def test_each_channel_names_only_its_own_libucx_wheel(channel, libucx):
    lines = _requirement_lines(ROOT / f"requirements-{channel}.txt")
    wheels = {re.split(r"[<>=!~ ]", line, maxsplit=1)[0] for line in lines}
    assert libucx in wheels
    assert not {w for w in wheels if w.startswith("libucx-")} - {libucx}


def test_only_the_cu128_channel_pins_torch():
    for channel in CHANNEL_FILES:
        lines = _requirement_lines(ROOT / f"requirements-{channel}.txt")
        pins_torch = any(re.match(r"^torch\b", line) for line in lines)
        assert pins_torch == (channel == "cu128"), channel


@pytest.mark.parametrize("script", [
    "scripts/build_source_runtime.sh",
    "scripts/install_deps.sh",
])
def test_no_script_carries_its_own_pin_table(script):
    source = (ROOT / script).read_text()
    assert "batchgen.hardware.torch_pins" in source
    assert not re.search(r"pins\s*=\s*\{", source)
    assert not re.search(r"[\"']2\.\d+\.\d+\+\$\{", source)


@pytest.mark.parametrize("consumer", [
    "docker/Dockerfile",
    "scripts/test_install.sh",
])
def test_every_cu128_install_reads_the_channel_file(consumer):
    source = (ROOT / consumer).read_text()
    installs = re.findall(r"pip install -r requirements\.txt[^\n]*", source)
    assert installs, consumer
    for line in installs:
        assert "-r requirements-cu128.txt" in line, line


def test_the_package_declares_its_channel_requirements():
    source = (ROOT / "setup.py").read_text()
    assert "requirements_file(" in source
    assert "requirements-cu*.txt" in (ROOT / "MANIFEST.in").read_text()


def test_the_build_script_resolves_build_arch_before_building_kernels():
    script = (ROOT / "scripts" / "build_source_runtime.sh").read_text()
    assert 'python "$ROOT/batchgen_kernels/_build_arch.py"' in script
    kernel_build = script.index('python setup.py build_ext \\\n            --inplace')
    assert script.index("_build_arch.py") < kernel_build
