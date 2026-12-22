"""Voice transport, Agora bridge, and local loopback media server."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .media_server import LocalMediaServer

if TYPE_CHECKING:
    from .transport import EnhancedVoiceTransport

__all__ = ["EnhancedVoiceTransport", "LocalMediaServer"]


def __getattr__(name: str) -> Any:
    if name == "EnhancedVoiceTransport":
        from .transport import EnhancedVoiceTransport

        return EnhancedVoiceTransport
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
