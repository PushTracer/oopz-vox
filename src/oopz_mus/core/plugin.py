"""Plugin contracts and shared platform runtime façade for isolating features."""

from __future__ import annotations

from abc import ABC
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


ReplyFunc = Callable[[str], Awaitable[None]]
ReplyImageFunc = Callable[[Path, str], Awaitable[bool]]


@dataclass(slots=True)
class TextMessageContext:
    """Normalized incoming text message passed to plugins."""

    area: str
    channel: str
    sender_id: str
    sender_name: str
    text: str
    is_mention_bot: bool = False
    is_private: bool = False
    mention_uids: list[str] = field(default_factory=list)
    message_id: str = ""
    reply: ReplyFunc | None = None
    reply_image: ReplyImageFunc | None = None
    raw_message: Any = None


@dataclass(slots=True)
class VoiceTranscriptContext:
    """Normalized incoming ASR transcript from the voice channel."""

    speaker_uid: str
    raw_transcript: str
    area: str = ""
    voice_channel: str = ""
    announce: ReplyFunc | None = None
    asr_elapsed_ms: float = 0.0
    vad_silence_ms: int = 0


@dataclass(slots=True)
class BotActionContext:
    """Normalized execution context when AI (or another plugin) invokes a safe bot system action."""

    source: str = "voice"  # "voice" | "text"
    area: str = ""
    channel: str = ""
    sender_id: str = ""      # Oopz string UID when available
    sender_name: str = ""
    speaker_uid: str = ""    # Agora numeric PID in voice mode
    reply: ReplyFunc | None = None
    reply_image: ReplyImageFunc | None = None
    message_id: str = ""


@dataclass(slots=True)
class BotActionResult:
    """Structured outcome returned by a whitelisted bot system action."""

    ok: bool
    message: str
    spoken_summary: str = ""
    card_sent: bool = False
    needs_followup_reply: bool = False


class BotRuntime(Protocol):
    """Shared platform capabilities exposed to plugins without coupling plugins to each other."""

    @property
    def bot_uid(self) -> str: ...

    @property
    def is_in_voice(self) -> bool: ...

    @property
    def voice_area_id(self) -> str: ...

    @property
    def voice_channel_id(self) -> str: ...

    @property
    def asr_ready(self) -> bool: ...

    @property
    def asr_enabled(self) -> bool: ...

    @property
    def media_server(self) -> Any: ...

    @property
    def voice_service(self) -> Any: ...

    async def send_announcement(self, text: str) -> None: ...

    async def send_image(
        self,
        image_path: Path,
        *,
        caption: str = "",
        area: str = "",
        channel: str = "",
        reference_message_id: str = "",
    ) -> bool: ...

    async def render_html_to_png(
        self,
        html_content: str,
        output_path: Path,
        *,
        width: int = 880,
        selector: str = "#card",
    ) -> Path: ...

    async def resolve_speaker_oopz_uid(self, agora_uid: str) -> str | None: ...

    async def resolve_user_pid(self, oopz_uid: str) -> str | None: ...

    async def find_user_voice_channel(self, area: str, user_uid: str) -> str | None: ...

    async def join_voice(self, area: str, channel: str) -> None: ...

    async def leave_voice(self) -> None: ...

    async def set_asr_listening(self, enabled: bool) -> bool: ...

    async def prewarm_speech(self) -> bool: ...

    async def speak_file(
        self,
        file_path: Path,
        *,
        mime_type: str | None = None,
        volume: int = 85,
        duck_music: bool = True,
        duck_ratio: float = 0.25,
        stream_id: str | None = None,
    ) -> bool: ...

    async def enqueue_speech_file(
        self,
        file_path: Path,
        *,
        mime_type: str | None = None,
        volume: int = 85,
        duck_music: bool = True,
        duck_ratio: float = 0.25,
        stream_id: str | None = None,
    ) -> bool: ...

    async def speak_text(
        self,
        text: str,
        *,
        volume: int = 85,
        duck_music: bool = True,
        duck_ratio: float = 0.25,
    ) -> bool: ...

    async def start_pcm_stream(
        self,
        *,
        sample_rate: int = 24000,
        volume: int = 85,
        duck_music: bool = True,
        duck_ratio: float = 0.25,
        stream_id: str | None = None,
    ) -> bool: ...

    async def push_pcm_chunk(
        self,
        pcm_bytes: bytes,
        *,
        stream_id: str | None = None,
    ) -> bool: ...

    async def finish_pcm_stream(self, *, stream_id: str | None = None) -> bool: ...

    async def stop_speech(self) -> None: ...

    async def execute_action(
        self,
        action: str,
        params: dict[str, Any],
        ctx: BotActionContext,
    ) -> BotActionResult: ...

    def get_help_sections(self) -> list[str]: ...


class BotPlugin(ABC):
    """Base class for isolated bot feature plugins (e.g. music, ai_chat).

    Lower `priority` runs first (e.g. music=10, ai_chat=50). Returning True from
    `on_text_message` or `on_voice_transcript` marks the event as consumed so
    downstream plugins do not double-handle it.
    """

    name: str = "base"
    priority: int = 100
    enabled: bool = True

    async def start(self, runtime: BotRuntime) -> None:
        """Called once when the bot kernel starts."""

    async def stop(self) -> None:
        """Called on graceful shutdown."""

    async def on_text_message(self, ctx: TextMessageContext) -> bool:
        """Handle an incoming text message. Return True if consumed."""
        return False

    async def on_voice_transcript(self, ctx: VoiceTranscriptContext) -> bool:
        """Handle an incoming ASR transcript. Return True if consumed."""
        return False

    async def on_voice_joined(self, area: str, channel: str) -> None:
        """Optional hook called after the bot joins a voice channel."""

    async def on_voice_left(self) -> None:
        """Optional hook called after the bot leaves a voice channel."""

    async def on_playback_event(self, payload: dict[str, Any]) -> None:
        """Optional hook for music-bus playback lifecycle events."""

    async def on_speech_event(self, payload: dict[str, Any]) -> None:
        """Optional hook for speech-bus (TTS) lifecycle events."""

    async def execute_action(
        self,
        action: str,
        params: dict[str, Any],
        ctx: BotActionContext,
    ) -> BotActionResult | None:
        """Optionally execute a whitelisted system action requested by AI or another plugin.

        Return None if this plugin does not own `action`.
        """
        return None

    def help_section(self) -> str:
        """Optional help snippet aggregated into /help."""
        return ""
