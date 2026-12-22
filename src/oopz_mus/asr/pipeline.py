"""Async per-speaker ASR pipeline: Remote PCM -> VAD -> Recognizer -> VoiceCommand."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor

from oopz_mus.asr.recognizer import BaseRecognizer, SenseVoiceRecognizer
from oopz_mus.asr.vad import BaseVadSegmenter, create_vad_segmenter
from oopz_mus.config import AsrConfig
from oopz_mus.models import ParsedCommand
from oopz_mus.parser.voice_parser import VoiceCommandParser

logger = logging.getLogger(__name__)

VoiceCommandHandler = Callable[[str, ParsedCommand], Awaitable[None]]
VoiceTranscriptHandler = Callable[[str, str], Awaitable[None]]


class VoiceAsrPipeline:
    """Consumes per-speaker 16kHz PCM chunks, runs VAD + local ASR, and emits transcripts/commands."""

    def __init__(
        self,
        config: AsrConfig,
        *,
        on_command: VoiceCommandHandler | None = None,
        on_transcript: VoiceTranscriptHandler | None = None,
        recognizer: BaseRecognizer | None = None,
    ) -> None:
        self.config = config
        self._on_command = on_command
        self._on_transcript = on_transcript
        self._recognizer = recognizer
        self._parser = VoiceCommandParser(
            wake_words=config.wake_words,
            require_wake_word=config.require_wake_word,
            allow_direct_request_prefix=config.allow_direct_request_prefix,
        )
        self._enabled = config.enabled
        self._ready = False
        self._segmenters: dict[str, BaseVadSegmenter] = {}
        self._last_trigger_ts: dict[str, float] = {}
        self.last_elapsed_ms: float = 0.0
        self._queue: asyncio.Queue[tuple[str, bytes, int]] = asyncio.Queue(maxsize=32)
        self._worker_task: asyncio.Task[None] | None = None
        self._executor: ThreadPoolExecutor | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled and self._ready

    @property
    def ready(self) -> bool:
        return self._ready

    def set_enabled(self, enabled: bool) -> bool:
        self._enabled = bool(enabled)
        if not self._enabled:
            self.clear_speakers()
        return self.enabled

    async def start(self) -> bool:
        """Initialize the ASR recognizer and background worker.

        Returns True if ASR is ready, False if disabled or model/dependency missing
        (allowing the bot to gracefully continue in text-command mode).
        """
        if not self.config.enabled or self.config.backend == "none":
            logger.info("Voice ASR is disabled by configuration")
            return False

        if self._recognizer is None:
            if self.config.backend == "sensevoice":
                try:
                    self._recognizer = await asyncio.to_thread(SenseVoiceRecognizer, self.config)
                except Exception as exc:
                    logger.warning(
                        "Voice ASR unavailable (%s). Bot will still run in text-command mode.",
                        exc,
                    )
                    self._ready = False
                    return False
            else:
                logger.warning("Unknown ASR backend %r; voice recognition disabled.", self.config.backend)
                return False

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="oopz-asr")
        self._ready = True
        self._worker_task = asyncio.create_task(self._worker_loop(), name="oopz-asr-worker")
        logger.info(
            "Voice ASR pipeline started (require_wake_word=%s, wake_words=%s)",
            self.config.require_wake_word,
            self.config.wake_words,
        )
        return True

    async def stop(self) -> None:
        self._ready = False
        self.clear_speakers()

        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

        if self._recognizer is not None:
            try:
                self._recognizer.close()
            except Exception:
                pass

    def feed_audio(self, speaker_uid: str, pcm_bytes: bytes, sample_rate: int = 16000) -> None:
        """Entry point called from EnhancedVoiceTransport on each 100ms remote audio chunk."""
        if not self.enabled or not pcm_bytes:
            return

        seg = self._segmenters.get(speaker_uid)
        if seg is None:
            seg = create_vad_segmenter(
                self.config.vad,
                silero_model_path=self.config.silero_vad_model,
            )
            self._segmenters[speaker_uid] = seg

        utterances = seg.feed(pcm_bytes)
        for utterance in utterances:
            self._enqueue_utterance(speaker_uid, utterance, sample_rate)

    def handle_remote_user_event(self, event_type: str, speaker_uid: str) -> None:
        """Flush buffered utterance when a speaker stops publishing or leaves."""
        if event_type in {"audio_stop", "user_left"}:
            seg = self._segmenters.pop(speaker_uid, None)
            if seg is not None and self.enabled:
                for utterance in seg.flush():
                    self._enqueue_utterance(speaker_uid, utterance, self.config.vad.sample_rate)

    def clear_speakers(self) -> None:
        self._segmenters.clear()

    def _enqueue_utterance(self, speaker_uid: str, pcm_bytes: bytes, sample_rate: int) -> None:
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self._queue.put_nowait((speaker_uid, pcm_bytes, sample_rate))
        except asyncio.QueueFull:
            pass

    async def _worker_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            speaker_uid, pcm_bytes, sample_rate = await self._queue.get()
            try:
                if not self.enabled or self._recognizer is None or self._executor is None:
                    continue

                t0 = time.monotonic()
                transcript = await loop.run_in_executor(
                    self._executor,
                    self._recognizer.recognize,
                    pcm_bytes,
                    sample_rate,
                )
                elapsed_ms = (time.monotonic() - t0) * 1000
                self.last_elapsed_ms = elapsed_ms
                if not transcript:
                    continue

                logger.info(
                    "[ASR] uid=%s (%.0fms) transcript=%r",
                    speaker_uid,
                    elapsed_ms,
                    transcript,
                )

                # Plugin-router mode: forward raw transcript so MusicPlugin & AiChatPlugin
                # can independently match and enforce their own wake words / cooldowns.
                if self._on_transcript is not None:
                    await self._on_transcript(speaker_uid, transcript)
                    continue

                if self._on_command is None:
                    continue

                cmd = self._parser.parse(transcript)
                if cmd is None:
                    continue

                now = time.monotonic()
                cooldown = self.config.vad.user_cooldown_seconds
                last_ts = self._last_trigger_ts.get(speaker_uid, 0.0)
                if cooldown > 0 and (now - last_ts) < cooldown:
                    logger.debug("[ASR] Ignored due to cooldown uid=%s cmd=%s", speaker_uid, cmd.action)
                    continue

                self._last_trigger_ts[speaker_uid] = now
                logger.info(
                    "[ASR COMMAND] uid=%s action=%s query=%r raw=%r",
                    speaker_uid,
                    cmd.action.value,
                    cmd.query,
                    cmd.raw_text,
                )
                await self._on_command(speaker_uid, cmd)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error processing ASR utterance for uid=%s", speaker_uid)
