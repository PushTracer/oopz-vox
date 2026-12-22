"""Enhanced BrowserVoiceTransport with remote audio capture and instant playback callbacks."""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from oopz_sdk.transport.voice_browser import BrowserVoiceTransport

logger = logging.getLogger(__name__)

_LINUX_EXTRA_ARGS = [
    "--no-sandbox",
    "--disable-setuid-sandbox",
    "--disable-gpu",
    "--use-fake-ui-for-media-stream",
]

_NOISY_BRIDGE_WARNING_TOKENS = (
    "AUDIO_OUTPUT_LEVEL_TOO_LOW",
    "AUDIO_INPUT_LEVEL_TOO_LOW",
    "ScriptProcessorNode is deprecated",
    "ERR_JOIN_BY_MULTI_IP",
    "detect multi ip, recover",
    "choose-best-ws",
)


def is_noisy_bridge_warning(msg_type: str, text: str) -> bool:
    """Return True for routine Agora SDK / Chromium console warnings that would spam INFO logs."""
    if msg_type != "warning":
        return False
    raw = text or ""
    if any(tok in raw for tok in _NOISY_BRIDGE_WARNING_TOKENS):
        return True
    if ("edge.agora.io" in raw or "edge.sd-rtn.com" in raw) and "WebSocket connection" in raw:
        return True
    return False

AudioChunkCallback = Callable[[str, bytes, int], Any]
PlaybackEventCallback = Callable[[dict[str, Any]], Any]
SpeechEventCallback = Callable[[dict[str, Any]], Any]
RemoteUserEventCallback = Callable[[str, str], Any]


class EnhancedVoiceTransport(BrowserVoiceTransport):
    """Extends oopz-sdk's BrowserVoiceTransport with:
    - Dual-bus audio mixer (Music bus + independent AI TTS speech bus with auto-ducking)
    - Remote Agora per-speaker audio capture for local ASR
    - Instant playback & speech lifecycle callbacks
    """

    def __init__(
        self,
        config: Any,
        *,
        main_loop: asyncio.AbstractEventLoop | None = None,
        on_audio_chunk: AudioChunkCallback | None = None,
        on_playback_event: PlaybackEventCallback | None = None,
        on_speech_event: SpeechEventCallback | None = None,
        on_remote_user_event: RemoteUserEventCallback | None = None,
        listen_enabled: bool = True,
        audio_quality: str = "high_quality_stereo",
        loudness_normalize: bool = True,
    ) -> None:
        super().__init__(config)
        self._main_loop = main_loop
        self._on_audio_chunk = on_audio_chunk
        self._on_playback_event = on_playback_event
        self._on_speech_event = on_speech_event
        self._on_remote_user_event = on_remote_user_event
        self._listen_enabled = listen_enabled
        self._audio_quality = audio_quality or "high_quality_stereo"
        self._loudness_normalize = bool(loudness_normalize)

    def set_main_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._main_loop = loop

    def set_callbacks(
        self,
        *,
        on_audio_chunk: AudioChunkCallback | None = None,
        on_playback_event: PlaybackEventCallback | None = None,
        on_remote_user_event: RemoteUserEventCallback | None = None,
    ) -> None:
        if on_audio_chunk is not None:
            self._on_audio_chunk = on_audio_chunk
        if on_playback_event is not None:
            self._on_playback_event = on_playback_event
        if on_remote_user_event is not None:
            self._on_remote_user_event = on_remote_user_event

    async def set_listen_enabled(self, enabled: bool) -> bool:
        self._listen_enabled = bool(enabled)
        if not self._started:
            return self._listen_enabled
        result = await self._run_on_browser("agoraSetListenEnabled", self._listen_enabled)
        return bool(result and result.get("ok"))

    async def prewarm_speech(self) -> dict[str, Any]:
        """Pre-publish the Agora mixer track while LLM/TTS runs so speech starts with 0ms warm-up."""
        if not self._started:
            return {"ok": False, "error": "not started"}
        result = await self._run_on_browser("agoraPrewarmSpeech")
        return result or {"ok": False, "error": "empty browser result"}

    async def speak_url(
        self,
        url: str,
        *,
        volume: int = 85,
        duck_music: bool = True,
        duck_ratio: float = 0.25,
        stream_id: str | None = None,
    ) -> dict[str, Any]:
        """Play AI TTS audio on the isolated speech bus (does not interrupt music)."""
        result = await self._run_on_browser(
            "agoraSpeakUrl",
            url,
            int(volume),
            bool(duck_music),
            float(duck_ratio),
            stream_id,
        )
        return result or {"ok": False, "error": "empty browser result"}

    async def enqueue_speech_url(
        self,
        url: str,
        *,
        volume: int = 85,
        duck_music: bool = True,
        duck_ratio: float = 0.25,
        stream_id: str | None = None,
    ) -> dict[str, Any]:
        """Enqueue next sentence chunk seamlessly behind active AI speech on the same stream_id."""
        result = await self._run_on_browser(
            "agoraEnqueueSpeechUrl",
            url,
            int(volume),
            bool(duck_music),
            float(duck_ratio),
            stream_id,
        )
        return result or {"ok": False, "error": "empty browser result"}

    async def speak_bytes(
        self,
        data: bytes,
        *,
        mime_type: str = "audio/mpeg",
        volume: int = 85,
        duck_music: bool = True,
        duck_ratio: float = 0.25,
        stream_id: str | None = None,
    ) -> dict[str, Any]:
        payload = base64.b64encode(data).decode("ascii")
        result = await self._run_on_browser(
            "agoraSpeakLocal",
            payload,
            mime_type,
            int(volume),
            bool(duck_music),
            float(duck_ratio),
            stream_id,
        )
        return result or {"ok": False, "error": "empty browser result"}

    async def enqueue_speech_bytes(
        self,
        data: bytes,
        *,
        mime_type: str = "audio/mpeg",
        volume: int = 85,
        duck_music: bool = True,
        duck_ratio: float = 0.25,
        stream_id: str | None = None,
    ) -> dict[str, Any]:
        payload = base64.b64encode(data).decode("ascii")
        result = await self._run_on_browser(
            "agoraEnqueueSpeechLocal",
            payload,
            mime_type,
            int(volume),
            bool(duck_music),
            float(duck_ratio),
            stream_id,
        )
        return result or {"ok": False, "error": "empty browser result"}

    async def start_pcm_stream(
        self,
        *,
        sample_rate: int = 24000,
        volume: int = 85,
        duck_music: bool = True,
        duck_ratio: float = 0.25,
        stream_id: str | None = None,
    ) -> dict[str, Any]:
        """Start a continuous WebAudio PCM16 speech stream (for CosyVoice2 native stream=True)."""
        result = await self._run_on_browser(
            "agoraStartPcmStream",
            int(sample_rate),
            int(volume),
            bool(duck_music),
            float(duck_ratio),
            stream_id,
        )
        return result or {"ok": False, "error": "empty browser result"}

    async def push_pcm_chunk(
        self,
        pcm_bytes: bytes,
        *,
        stream_id: str | None = None,
    ) -> dict[str, Any]:
        """Push one 16-bit mono little-endian PCM chunk to the active WebAudio PCM stream."""
        if not pcm_bytes:
            return {"ok": True, "samples": 0}
        payload = base64.b64encode(pcm_bytes).decode("ascii")
        result = await self._run_on_browser("agoraPushPcmChunk", payload, stream_id)
        return result or {"ok": False, "error": "empty browser result"}

    async def finish_pcm_stream(self, *, stream_id: str | None = None) -> dict[str, Any]:
        """Mark end-of-input on the active WebAudio PCM stream so music ducking lifts when audio ends."""
        if not self._started:
            return {"ok": True}
        result = await self._run_on_browser("agoraFinishPcmStream", stream_id)
        return result or {"ok": False, "error": "empty browser result"}

    async def stop_speech(self) -> None:
        if not self._started:
            return
        await self._run_on_browser("agoraStopSpeech")

    async def render_html_to_png(
        self,
        html_content: str,
        output_path: Path,
        *,
        width: int = 880,
        selector: str = "#card",
    ) -> Path:
        """Render an HTML/CSS card into a 2x Retina PNG using an isolated temporary browser page.

        Does NOT touch the active Agora voice bridge page so audio playback/capture is uninterrupted.
        """
        await self.start()
        if self._thread_loop is None or self._browser is None:
            raise RuntimeError("voice browser is not ready for HTML rendering")

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        async def _render() -> str:
            page = await self._browser.new_page(
                viewport={"width": int(width), "height": 600},
                device_scale_factor=2,
            )
            page.set_default_timeout(15_000)
            try:
                await page.set_content(html_content, wait_until="domcontentloaded", timeout=10_000)
                try:
                    await page.wait_for_load_state("networkidle", timeout=5_000)
                except Exception:
                    # Proceed with DOM + already-loaded assets if an external avatar/badge CDN is slow
                    await asyncio.sleep(0.3)

                locator = page.locator(selector)
                if await locator.count() > 0:
                    await locator.first.screenshot(path=str(out), type="png")
                else:
                    await page.screenshot(path=str(out), type="png", full_page=True)
                return str(out)
            finally:
                try:
                    await page.close()
                except Exception:
                    pass

        fut = asyncio.run_coroutine_threadsafe(_render(), self._thread_loop)
        await asyncio.wrap_future(fut)
        return out

    async def _init_browser(self) -> None:
        try:
            from playwright.async_api import async_playwright
        except ModuleNotFoundError as exc:
            self._init_error = (
                "playwright is required for voice browser backend. "
                "Install with: pip install playwright && python -m playwright install chromium"
            )
            self._init_done.set()
            raise exc

        self._playwright = await async_playwright().start()

        browser_args = [
            "--autoplay-policy=no-user-gesture-required",
            "--disable-background-timer-throttling",
            "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding",
            "--no-default-browser-check",
            "--disable-dev-shm-usage",
        ]
        if sys.platform.startswith("linux"):
            # Running headless Chromium on Linux servers / containers commonly needs --no-sandbox
            if os.geteuid() == 0 or os.environ.get("OOPZ_CHROMIUM_NO_SANDBOX", "1") != "0":
                browser_args.extend(_LINUX_EXTRA_ARGS)

        launch_kwargs: dict[str, Any] = {
            "headless": self.config.voice_browser_headless,
            "args": browser_args,
        }

        if self.config.voice_browser_executable_path:
            launch_kwargs["executable_path"] = self.config.voice_browser_executable_path
        else:
            launch_kwargs["channel"] = "chromium"

        self._browser = await self._playwright.chromium.launch(**launch_kwargs)
        page = await self._browser.new_page()
        page.set_default_timeout(60_000)

        def _on_console(msg: Any) -> None:
            msg_type = getattr(msg, "type", "")
            msg_text = getattr(msg, "text", "")
            if msg_type == "error":
                logger.warning("[AgoraBridge console.error] %s", msg_text)
            elif msg_type == "warning":
                if is_noisy_bridge_warning(msg_type, msg_text):
                    logger.debug("[AgoraBridge console.warning] %s", msg_text)
                else:
                    logger.warning("[AgoraBridge console.warning] %s", msg_text)

        page.on("pageerror", lambda err: logger.warning("[AgoraBridge pageerror] %s", err))
        page.on("console", _on_console)

        # Bridge browser events back into Python
        await page.expose_function("__oopzMusAudioChunk", self._bridge_audio_chunk)
        await page.expose_function("__oopzMusPlaybackEvent", self._bridge_playback_event)
        await page.expose_function("__oopzMusSpeechEvent", self._bridge_speech_event)
        await page.expose_function("__oopzMusRemoteUserEvent", self._bridge_remote_user_event)

        await page.add_init_script(
            f"window.AGORA_SDK_URL = {self.config.voice_agora_sdk_url!r};\n"
            f"window.AGORA_AUDIO_ENCODER_CONFIG = {self._audio_quality!r};\n"
            f"window.AGORA_LOUDNESS_NORMALIZE = {'true' if self._loudness_normalize else 'false'};"
        )
        html_path = Path(__file__).resolve().parent / "assets" / "agora_bridge.html"
        await page.goto(html_path.as_uri())

        if not self._listen_enabled:
            await page.evaluate("window.agoraSetListenEnabled(false)")

        self._page = page
        self._init_done.set()

    def _dispatch_to_main(self, callback: Callable[..., Any] | None, *args: Any) -> None:
        if callback is None:
            return
        loop = self._main_loop
        if loop is None or loop.is_closed():
            try:
                callback(*args)
            except Exception:
                logger.debug("Voice bridge sync callback error", exc_info=True)
            return

        def _invoke() -> None:
            try:
                res = callback(*args)
                if asyncio.iscoroutine(res):
                    loop.create_task(res)
            except Exception:
                logger.debug("Voice bridge async callback error", exc_info=True)

        loop.call_soon_threadsafe(_invoke)

    def _bridge_audio_chunk(self, uid: str, b64_pcm: str, sample_rate: int) -> None:
        if self._on_audio_chunk is None:
            return
        try:
            pcm_bytes = base64.b64decode(b64_pcm)
        except Exception:
            return
        self._dispatch_to_main(self._on_audio_chunk, str(uid), pcm_bytes, int(sample_rate))

    def _bridge_playback_event(self, payload: dict[str, Any]) -> None:
        self._dispatch_to_main(self._on_playback_event, dict(payload or {}))

    def _bridge_speech_event(self, payload: dict[str, Any]) -> None:
        self._dispatch_to_main(self._on_speech_event, dict(payload or {}))

    def _bridge_remote_user_event(self, event_type: str, uid: str) -> None:
        self._dispatch_to_main(self._on_remote_user_event, str(event_type), str(uid))
