"""Process-local transport shared by the replica worker and streamed experts."""


class StreamTransport:
    """The worker installs the broadcaster and phase verification policy."""

    seam_broadcaster = None
    verify_bytes_enabled = False
