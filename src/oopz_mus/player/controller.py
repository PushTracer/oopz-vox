"""Music player controller coordinating queue, Bilibili source, media server, and Agora voice."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from oopz_mus.config import AppConfig
from oopz_mus.models import PlaybackSnapshot, QueueMode, Track
from oopz_mus.player.queue import MusicQueue
from oopz_mus.sources.base import MusicSource
from oopz_mus.voice.media_server import LocalMediaServer

logger = logging.getLogger(__name__)


class VoicePlaybackClient(Protocol):
    """Minimal subset of oopz_sdk.services.voice.Voice needed by MusicPlayerController."""

    async def play_url(self, url: str) -> dict[str, Any]: ...
    async def play_file(self, file_path: str, *, mime_type: str | None = None) -> dict[str, Any]: ...
    async def stop(self) -> None: ...
    async def pause(self) -> bool: ...
    async def resume(self) -> bool: ...
    async def seek(self, seconds: float) -> bool: ...
    async def set_volume(self, volume: int) -> bool: ...
    async def get_current_time(self) -> float: ...


TrackEventCallback = Callable[[Track], Awaitable[None]]
ErrorEventCallback = Callable[[Track, Exception], Awaitable[None]]


class MusicPlayerController:
    """Orchestrates track playback, auto-advance, pre-fetching, and audio ducking."""

    def __init__(
        self,
        config: AppConfig,
        *,
        source: MusicSource,
        voice: VoicePlaybackClient,
        media_server: LocalMediaServer | None = None,
        on_track_started: TrackEventCallback | None = None,
        on_track_failed: ErrorEventCallback | None = None,
    ) -> None:
        self.config = config
        self.source = source
        self.voice = voice
        self.media_server = media_server
        self._on_track_started = on_track_started
        self._on_track_failed = on_track_failed

        self.queue = MusicQueue(
            max_size=config.music.max_queue_size,
            mode=config.music.default_mode,
        )
        self._lock = asyncio.Lock()
        self._state: str = "idle"  # idle | loading | playing | paused
        self._volume: int = config.voice.default_volume
        self._active_gen: int | None = None
        self._duck_task: asyncio.Task[None] | None = None
        self._prefetch_task: asyncio.Task[None] | None = None
        self._is_in_voice: bool = False
        self._area_id: str = ""
        self._voice_channel_id: str = ""

    @property
    def volume(self) -> int:
        return self._volume

    @property
    def state(self) -> str:
        return self._state

    @property
    def is_in_voice(self) -> bool:
        return self._is_in_voice

    @property
    def area_id(self) -> str:
        return self._area_id

    @property
    def voice_channel_id(self) -> str:
        return self._voice_channel_id

    def mark_voice_joined(self, area_id: str, channel_id: str) -> None:
        self._is_in_voice = True
        self._area_id = area_id
        self._voice_channel_id = channel_id

    def mark_voice_left(self) -> None:
        self._is_in_voice = False
        self._area_id = ""
        self._voice_channel_id = ""
        self._state = "idle"
        self._active_gen = None
        self._cancel_duck_task()
        self._cancel_prefetch_task()
        self.queue.reset()

    async def enqueue_and_play(self, track: Track, *, play_next: bool = False) -> tuple[bool, int]:
        """Enqueue a track and start playback immediately if player is currently idle.

        Returns (started_immediately, queue_position_0_if_immediate).
        """
        async with self._lock:
            if self._state == "idle" and self.queue.current is None:
                self.queue.current = track
                await self._start_current_locked()
                return True, 0

            pos = self.queue.enqueue(track, play_next=play_next)
            if pos == 1:
                self._schedule_prefetch(track)
            return False, pos

    async def enqueue_many(self, tracks: list[Track]) -> tuple[bool, int]:
        """Enqueue multiple tracks (e.g. from a playlist); starts playback if idle.

        Returns (started_first_immediately, total_added_count).
        """
        if not tracks:
            return False, 0

        async with self._lock:
            started_first = False
            added = 0
            for track in tracks:
                if self._state == "idle" and self.queue.current is None and not started_first:
                    self.queue.current = track
                    added += 1
                    started_first = True
                    continue
                try:
                    self.queue.enqueue(track, play_next=False)
                    added += 1
                except ValueError:
                    # Queue reached max_size; stop adding more
                    break

            if started_first:
                await self._start_current_locked()
            elif self.queue.upcoming:
                self._schedule_prefetch(self.queue.upcoming[0])

            return started_first, added

    async def seek(self, seconds: float) -> tuple[bool, float]:
        """Jump current track to an absolute timestamp in seconds."""
        async with self._lock:
            if not self._is_in_voice or self._state not in {"playing", "paused"}:
                return False, 0.0
            target = max(0.0, float(seconds))
            cur = self.queue.current
            if cur and cur.duration > 0:
                target = min(target, max(0.0, float(cur.duration) - 1.0))
            ok = await self.voice.seek(target)
            return bool(ok), target

    async def seek_relative(self, delta_seconds: float) -> tuple[bool, float]:
        """Jump current track forward/backward by delta_seconds."""
        async with self._lock:
            if not self._is_in_voice or self._state not in {"playing", "paused"}:
                return False, 0.0
            try:
                now_pos = await self.voice.get_current_time()
            except Exception:
                now_pos = 0.0
            target = max(0.0, float(now_pos) + float(delta_seconds))
            cur = self.queue.current
            if cur and cur.duration > 0:
                target = min(target, max(0.0, float(cur.duration) - 1.0))
            ok = await self.voice.seek(target)
            return bool(ok), target

    async def skip(self) -> Track | None:
        """Skip current track and start the next track in queue."""
        async with self._lock:
            self._active_gen = None
            self._cancel_duck_task()
            await self._safe_stop_voice()
            nxt = self.queue.advance(manual_skip=True)
            if nxt is None:
                self._state = "idle"
                return None
            await self._start_current_locked()
            return self.queue.current

    async def pause(self) -> bool:
        async with self._lock:
            if self._state != "playing":
                return False
            ok = await self.voice.pause()
            if ok:
                self._state = "paused"
            return ok

    async def resume(self) -> bool:
        async with self._lock:
            if self._state != "paused":
                return False
            ok = await self.voice.resume()
            if ok:
                self._state = "playing"
            return ok

    async def stop(self) -> None:
        async with self._lock:
            self._active_gen = None
            self._cancel_duck_task()
            self._cancel_prefetch_task()
            self.queue.reset()
            self._state = "idle"
            await self._safe_stop_voice()

    async def set_volume(self, volume: int) -> int:
        clamped = max(0, min(100, int(volume)))
        self._volume = clamped
        self._cancel_duck_task()
        if self._is_in_voice:
            try:
                await self.voice.set_volume(clamped)
            except Exception:
                logger.debug("set_volume failed", exc_info=True)
        return clamped

    async def adjust_volume(self, delta: int) -> int:
        return await self.set_volume(self._volume + delta)

    def set_mode(self, mode: QueueMode) -> QueueMode:
        self.queue.mode = mode
        return mode

    def remove_upcoming(self, index_1_based: int) -> Track | None:
        return self.queue.remove(index_1_based)

    def clear_upcoming(self) -> int:
        return self.queue.clear_upcoming()

    async def duck_temporarily(self) -> None:
        """Briefly lower playback volume when a voice command is recognized."""
        if not self.config.voice.duck_on_command:
            return
        if not self._is_in_voice or self._state != "playing":
            return

        target_duck = min(self._volume, self.config.voice.duck_volume)
        self._cancel_duck_task()

        try:
            await self.voice.set_volume(target_duck)
        except Exception:
            return

        async def _restore() -> None:
            try:
                await asyncio.sleep(self.config.voice.duck_duration_seconds)
                if self._is_in_voice and self._state in {"playing", "paused"}:
                    await self.voice.set_volume(self._volume)
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("Volume restore after ducking failed", exc_info=True)

        self._duck_task = asyncio.create_task(_restore(), name="oopz-volume-duck-restore")

    async def handle_playback_event(self, payload: dict[str, Any]) -> None:
        """Receive real-time playback events from EnhancedVoiceTransport."""
        ev_type = str(payload.get("type") or "")
        gen = payload.get("gen")

        if ev_type not in {"ended", "error"}:
            return

        async with self._lock:
            if not self._is_in_voice:
                return
            if self._active_gen is not None and gen is not None and int(gen) != int(self._active_gen):
                # Stale event from an already superseded track
                return
            if self._state not in {"playing", "loading"}:
                return

            self._active_gen = None
            if ev_type == "error":
                logger.warning("Agora playback error event: %s", payload.get("error"))

            nxt = self.queue.advance(manual_skip=False)
            if nxt is None:
                self._state = "idle"
                return
            await self._start_current_locked()

    async def snapshot(self, *, voice_listening: bool = False) -> PlaybackSnapshot:
        current_time = 0.0
        if self._is_in_voice and self._state in {"playing", "paused"}:
            try:
                current_time = await self.voice.get_current_time()
            except Exception:
                current_time = 0.0

        return PlaybackSnapshot(
            state=self._state,
            current=self.queue.current,
            upcoming=self.queue.upcoming,
            mode=self.queue.mode,
            volume=self._volume,
            current_time=current_time,
            voice_listening=voice_listening,
            area_id=self._area_id,
            voice_channel_id=self._voice_channel_id,
        )

    async def _start_current_locked(self) -> None:
        """Download and start playing queue.current; auto-skip on failure."""
        self._cancel_duck_task()
        while self.queue.current is not None:
            track = self.queue.current
            self._state = "loading"
            try:
                await self.source.ensure_downloaded(track)
                if track.local_path is None or not track.local_path.is_file():
                    raise RuntimeError("audio file missing after download")

                await self.voice.set_volume(self._volume)
                if self.media_server is not None and self.media_server.is_running:
                    local_url = self.media_server.register_file(
                        track.local_path, mime_type=track.mime_type
                    )
                    res = await self.voice.play_url(local_url)
                else:
                    res = await self.voice.play_file(
                        str(track.local_path), mime_type=track.mime_type
                    )

                if not res or not res.get("ok"):
                    raise RuntimeError(f"voice playback rejected: {res}")

                # Re-apply global volume after publish so Agora never resets it to 100%
                try:
                    await self.voice.set_volume(self._volume)
                except Exception:
                    logger.debug("Post-play set_volume failed", exc_info=True)

                self._active_gen = res.get("gen")
                self._state = "playing"
                logger.info(
                    "Playback started: %s (gen=%s, vol=%d%%, ctx=%s, track=%s)",
                    track.display_title,
                    self._active_gen,
                    self._volume,
                    res.get("audioCtxState", "?"),
                    res.get("trackState", "?"),
                )

                # Update duration if Agora reported a more accurate value
                reported_dur = res.get("duration")
                if reported_dur and track.duration <= 0:
                    try:
                        track.duration = int(float(reported_dur))
                    except (TypeError, ValueError):
                        pass

                if self._on_track_started is not None:
                    asyncio.create_task(self._safe_notify_started(track))

                # Prefetch the next upcoming track in background
                upcoming = self.queue.upcoming
                if upcoming:
                    self._schedule_prefetch(upcoming[0])
                return

            except Exception as exc:
                logger.exception("Failed to play track %s: %s", track.display_title, exc)
                if self._on_track_failed is not None:
                    asyncio.create_task(self._safe_notify_failed(track, exc))
                self.queue.advance(manual_skip=True)

        self._state = "idle"
        self._active_gen = None

    async def _safe_stop_voice(self) -> None:
        if not self._is_in_voice:
            return
        try:
            await self.voice.stop()
        except Exception:
            logger.debug("voice.stop() raised error", exc_info=True)

    async def _safe_notify_started(self, track: Track) -> None:
        try:
            if self._on_track_started is not None:
                await self._on_track_started(track)
        except Exception:
            logger.debug("on_track_started callback error", exc_info=True)

    async def _safe_notify_failed(self, track: Track, exc: Exception) -> None:
        try:
            if self._on_track_failed is not None:
                await self._on_track_failed(track, exc)
        except Exception:
            logger.debug("on_track_failed callback error", exc_info=True)

    def _schedule_prefetch(self, track: Track) -> None:
        if track.local_path and track.local_path.is_file():
            return
        self._cancel_prefetch_task()

        async def _prefetch() -> None:
            try:
                await self.source.ensure_downloaded(track)
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("Background prefetch failed for %s", track.display_title, exc_info=True)

        self._prefetch_task = asyncio.create_task(_prefetch(), name=f"prefetch-{track.track_id}")

    def _cancel_duck_task(self) -> None:
        if self._duck_task is not None:
            self._duck_task.cancel()
            self._duck_task = None

    def _cancel_prefetch_task(self) -> None:
        if self._prefetch_task is not None:
            self._prefetch_task.cancel()
            self._prefetch_task = None
