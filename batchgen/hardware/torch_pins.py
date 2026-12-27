# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                            #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
#  you may not use this file except in compliance with the license.             #
#                                                                               #
#  you may obtain a copy of the license at                                      #
#                                                                               #
#                  http://www.apache.org/licenses/license-2.0                   #
#                                                                               #
#  unless required by applicable law or agreed to in writing, software          #
#  distributed under the license is distributed on an "as is" basis,            #
#  without warranties or conditions of any kind, either express or implied.     #
#  see the license for the specific language governing permissions and          #
#  limitations under the license.                                               #
# ---------------------------------------------------------------------------- #
"""The supported Torch ABI per CUDA channel: the single table every reader uses.

Native extensions are compiled against one Torch ABI, so each CUDA channel
admits a fixed set of Torch versions. The runtime preflight, the source build
and the dependency installer all resolve the pin here. This module imports
nothing, so a shell script can read it with a bare ``python3`` before Torch is
installed.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": "Declare the accepted Torch versions, requirements file and libucx wheel of each CUDA channel.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}

# channel -> accepted Torch version prefixes. The first entry is the exact
# version the installer installs; an entry ending in "." accepts every release
# of that series ("2.14." accepts 2.14.x).
TORCH_PINS: dict[str, tuple[str, ...]] = {
    "cu128": ("2.9.0",),
    "cu130": ("2.13.0", "2.14."),
    "cu132": ("2.15.0",),
}

DEFAULT_CHANNEL = "cu128"


def cuda_version_of(channel: str) -> str:
    """The CUDA version a channel name encodes: ``cu130`` -> ``13.0``."""
    digits = channel[2:] if channel.startswith("cu") else ""
    if not digits.isdigit() or len(digits) < 2:
        raise ValueError(f"channel {channel!r} does not encode a CUDA version")
    return f"{digits[:-1]}.{digits[-1]}"


def accepted_torch(channel: str) -> tuple[str, ...]:
    """The accepted Torch versions of ``channel``, refusing an unlisted one."""
    accepted = TORCH_PINS.get(channel)
    if accepted is None:
        raise ValueError(
            f"TORCH_CUDA_CHANNEL {channel!r} has no pinned Torch; expected one "
            f"of {sorted(TORCH_PINS)}. A new CUDA channel is added to "
            "batchgen/hardware/torch_pins.py, never by bypassing the ABI check."
        )
    return accepted


def pinned_torch(channel: str) -> str:
    """The exact Torch version the installer installs for ``channel``."""
    return accepted_torch(channel)[0]


def torch_matches(channel: str, version: str) -> bool:
    """Whether ``torch.__version__`` starts with an accepted prefix of
    ``channel``. The CUDA runtime is checked separately."""
    return version.startswith(accepted_torch(channel))


def describe_accepted(channel: str) -> str:
    """Human-readable accepted versions: ``2.13.0 or 2.14.x``."""
    return " or ".join(
        pin + "x" if pin.endswith(".") else pin for pin in accepted_torch(channel)
    )


def requirements_file(channel: str) -> str:
    """The per-channel requirements file, refusing an unlisted channel.

    ``requirements.txt`` holds the channel-neutral dependencies; the
    ABI-bearing wheels (Torch, Triton, nvidia-*-cuNN, libucx-cuNN) live in the
    file this returns, so installing on one CUDA image never replaces its Torch
    with another channel's build.
    """
    accepted_torch(channel)
    return f"requirements-{channel}.txt"


def libucx_package(channel: str) -> str:
    """The libucx wheel of ``channel``; it tracks the CUDA major version
    (cu128 -> libucx-cu12, cu130 and cu132 -> libucx-cu13)."""
    accepted_torch(channel)
    major = cuda_version_of(channel).split(".")[0]
    return f"libucx-cu{major}"


def _validate_table() -> None:
    if DEFAULT_CHANNEL not in TORCH_PINS:
        raise ValueError(f"DEFAULT_CHANNEL {DEFAULT_CHANNEL!r} is not in TORCH_PINS")
    for channel, accepted in TORCH_PINS.items():
        cuda_version_of(channel)
        if not accepted or accepted[0].endswith("."):
            raise ValueError(
                f"TORCH_PINS[{channel!r}] must start with an exact installable "
                f"version, got {accepted!r}"
            )


_validate_table()
