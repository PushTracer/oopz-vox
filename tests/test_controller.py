"""Async unit tests for MusicPlayerController."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from typing import Any

from oopz_mus.config import AppConfig
from oopz_mus.models import Track
from oopz_mus.player.controller import MusicPlayerController
from oopz_mus.sources.base import MusicSource


class _FakeSource(MusicSource):
    def __init__(self, tmp_dir: Path, *, fail_ids: set[str] | None = None) -> None:
        self.tmp_dir = tmp_dir
        self.fail_ids = fail_ids or set()
        self.downloaded: list[str] = []

    async def search(self, query: str, *, limit: int = 5) -> list[Track]:
        return []

    async def resolve_first(self, query: str) -> Track | None:
        return None

    async def ensure_downloaded(self, track: Track) -> Track:
        if track.track_id in self.fail_ids:
            raise RuntimeError("simulated download failure")
        f = self.tmp_dir / f"{track.track_id}.m4a"
        f.write_bytes(b"fake-audio-data")
        track.local_path = f
        track.mime_type = "audio/mp4"
        self.downloaded.append(track.track_id)
        return track


class _FakeVoice:
    def __init__(self) -> None:
        self.gen = 0
        self.played: list[str] = []
        self.volumes: list[int] = []
        self.seeks: list[float] = []
        self.current_time: float = 12.5
        self.paused = False
        self.stopped = 0

    async def play_url(self, url: str) -> dict[str, Any]:
        self.gen += 1
        self.played.append(url)
        return {"ok": True, "gen": self.gen, "duration": 200}

    async def play_file(self, file_path: str, *, mime_type: str | None = None) -> dict[str, Any]:
        self.gen += 1
        self.played.append(file_path)
        return {"ok": True, "gen": self.gen, "duration": 200}

    async def stop(self) -> None:
        self.stopped += 1

    async def pause(self) -> bool:
        self.paused = True
        return True

    async def resume(self) -> bool:
        self.paused = False
        return True

    async def seek(self, seconds: float) -> bool:
        self.seeks.append(seconds)
        self.current_time = seconds
        return True

    async def set_volume(self, volume: int) -> bool:
        self.volumes.append(volume)
        return True

    async def get_current_time(self) -> float:
        return self.current_time


class TestMusicPlayerController(unittest.IsolatedAsyncioTestCase):
    async def test_enqueue_auto_advance_and_stale_gen_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig.from_dict({"voice": {"default_volume": 70, "duck_duration_seconds": 0.05}})
            source = _FakeSource(Path(tmp))
            voice = _FakeVoice()
            started_titles: list[str] = []

            async def on_started(track: Track) -> None:
                started_titles.append(track.title)

            ctrl = MusicPlayerController(cfg, source=source, voice=voice, on_track_started=on_started)
            ctrl.mark_voice_joined("area1", "vc1")

            t1 = Track(source="bilibili", track_id="BV1", title="First")
            t2 = Track(source="bilibili", track_id="BV2", title="Second")

            imm1, pos1 = await ctrl.enqueue_and_play(t1)
            self.assertTrue(imm1)
            self.assertEqual(pos1, 0)
            self.assertEqual(ctrl.state, "playing")

            imm2, pos2 = await ctrl.enqueue_and_play(t2)
            self.assertFalse(imm2)
            self.assertEqual(pos2, 1)

            # Stale generation event must be ignored
            await ctrl.handle_playback_event({"type": "ended", "gen": 999})
            self.assertEqual(ctrl.queue.current.track_id, "BV1")

            # Matching generation advances to t2
            await ctrl.handle_playback_event({"type": "ended", "gen": 1})
            self.assertEqual(ctrl.queue.current.track_id, "BV2")

            # Matching generation with empty queue goes idle
            await ctrl.handle_playback_event({"type": "ended", "gen": 2})
            self.assertEqual(ctrl.state, "idle")
            self.assertIsNone(ctrl.queue.current)

            await asyncio.sleep(0)
            self.assertEqual(started_titles, ["First", "Second"])

    async def test_failed_track_auto_skips_to_next(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig.from_dict({})
            source = _FakeSource(Path(tmp), fail_ids={"BV_BAD"})
            voice = _FakeVoice()
            ctrl = MusicPlayerController(cfg, source=source, voice=voice)
            ctrl.mark_voice_joined("area1", "vc1")

            ctrl.queue.enqueue(Track(source="bilibili", track_id="BV_BAD", title="Broken"))
            ctrl.queue.enqueue(Track(source="bilibili", track_id="BV_GOOD", title="Good"))

            nxt = await ctrl.skip()
            assert nxt is not None
            self.assertEqual(nxt.track_id, "BV_GOOD")
            self.assertEqual(ctrl.state, "playing")

    async def test_ducking_restores_volume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig.from_dict(
                {
                    "voice": {
                        "default_volume": 80,
                        "duck_on_command": True,
                        "duck_volume": 20,
                        "duck_duration_seconds": 0.2,
                    }
                }
            )
            source = _FakeSource(Path(tmp))
            voice = _FakeVoice()
            ctrl = MusicPlayerController(cfg, source=source, voice=voice)
            ctrl.mark_voice_joined("area1", "vc1")

            await ctrl.enqueue_and_play(Track(source="bilibili", track_id="BV1", title="One"))
            await ctrl.duck_temporarily()
            self.assertEqual(voice.volumes[-1], 20)
            await asyncio.sleep(0.28)
            self.assertEqual(voice.volumes[-1], 80)

    async def test_enqueue_many_and_seek(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig.from_dict({"music": {"max_queue_size": 2}})
            source = _FakeSource(Path(tmp))
            voice = _FakeVoice()
            ctrl = MusicPlayerController(cfg, source=source, voice=voice)
            ctrl.mark_voice_joined("area1", "vc1")

            tracks = [
                Track(source="bilibili", track_id="BV1", title="One", duration=200),
                Track(source="bilibili", track_id="BV2", title="Two", duration=200),
                Track(source="bilibili", track_id="BV3", title="Three", duration=200),
                Track(source="bilibili", track_id="BV4", title="Four", duration=200),
            ]
            # 1 playing + 2 upcoming = 3 max added
            started, added = await ctrl.enqueue_many(tracks)
            self.assertTrue(started)
            self.assertEqual(added, 3)
            self.assertEqual(ctrl.queue.current.track_id, "BV1")
            self.assertEqual(len(ctrl.queue), 2)

            ok, pos = await ctrl.seek(90)
            self.assertTrue(ok)
            self.assertEqual(pos, 90.0)

            ok2, pos2 = await ctrl.seek_relative(30)
            self.assertTrue(ok2)
            self.assertEqual(pos2, 120.0)

            # Relative rewind clamps to 0
            ok3, pos3 = await ctrl.seek_relative(-500)
            self.assertTrue(ok3)
            self.assertEqual(pos3, 0.0)

    async def test_volume_persists_across_song_switches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig.from_dict({"voice": {"default_volume": 65}})
            source = _FakeSource(Path(tmp))
            voice = _FakeVoice()
            ctrl = MusicPlayerController(cfg, source=source, voice=voice)
            ctrl.mark_voice_joined("area1", "vc1")

            await ctrl.enqueue_and_play(Track(source="bilibili", track_id="BV1", title="One"))
            await ctrl.enqueue_and_play(Track(source="bilibili", track_id="BV2", title="Two"))
            await ctrl.set_volume(30)
            voice.volumes.clear()

            await ctrl.skip()
            # Volume must remain 30 and be applied both pre- and post-publish
            self.assertEqual(ctrl.volume, 30)
            self.assertGreaterEqual(len(voice.volumes), 2)
            self.assertTrue(all(v == 30 for v in voice.volumes))


if __name__ == "__main__":
    unittest.main()
