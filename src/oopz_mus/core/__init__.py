"""Core plugin interfaces and isolated routing kernel."""

from .plugin import (
    BotPlugin,
    BotRuntime,
    TextMessageContext,
    VoiceTranscriptContext,
)
from .router import PluginRouter

__all__ = [
    "BotPlugin",
    "BotRuntime",
    "PluginRouter",
    "TextMessageContext",
    "VoiceTranscriptContext",
]
