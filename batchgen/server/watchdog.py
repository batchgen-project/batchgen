"""Expose shared watchdog utilities to server callers."""

from batchgen.contracts.watchdog import (
    Watchdog,
    WatchdogRaw,
    pyspy_dump_schedulers,
)

MODULE_CONTRACT = {
    "purpose": "Expose worker watchdog utilities through the server API.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}

__all__ = ("Watchdog", "WatchdogRaw", "pyspy_dump_schedulers")
