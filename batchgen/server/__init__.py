"""BatchGen HTTP server module with OpenAI-compatible API and watchdog."""

MODULE_CONTRACT = {
    "purpose": "Export the HTTP application, launch arguments and watchdog.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.server.http_server",
        "batchgen.server.server_args",
        "batchgen.server.watchdog",
    ),
}

from .http_server import create_app, launch_server
from .watchdog import Watchdog
from .server_args import ServerArgs

__all__ = [
    "create_app",
    "launch_server",
    "Watchdog",
    "ServerArgs",
]
