"""Tests verifying strict plugin priority & fault isolation in PluginRouter."""

from __future__ import annotations

import unittest
from typing import Any

from oopz_mus.core.plugin import BotPlugin, TextMessageContext, VoiceTranscriptContext
from oopz_mus.core.router import PluginRouter


class _RecordingPlugin(BotPlugin):
    def __init__(
        self,
        name: str,
        priority: int,
        *,
        consume_text: bool = False,
        consume_voice: bool = False,
        fail: bool = False,
        enabled: bool = True,
    ) -> None:
        self.name = name
        self.priority = priority
        self.enabled = enabled
        self._consume_text = consume_text
        self._consume_voice = consume_voice
        self._fail = fail
        self.seen_texts: list[str] = []
        self.seen_voices: list[str] = []
        self.started = False
        self.stopped = False

    async def start(self, runtime: Any) -> None:
        if self._fail:
            raise RuntimeError("boom on start")
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    async def on_text_message(self, ctx: TextMessageContext) -> bool:
        self.seen_texts.append(ctx.text)
        if self._fail:
            raise RuntimeError("boom on text")
        return self._consume_text

    async def on_voice_transcript(self, ctx: VoiceTranscriptContext) -> bool:
        self.seen_voices.append(ctx.raw_transcript)
        if self._fail:
            raise RuntimeError("boom on voice")
        return self._consume_voice


class TestPluginRouter(unittest.IsolatedAsyncioTestCase):
    async def test_priority_and_consumption_prevents_interference(self) -> None:
        router = PluginRouter()
        ai = _RecordingPlugin("ai_chat", priority=50, consume_text=True, consume_voice=True)
        music = _RecordingPlugin("music", priority=10, consume_text=True, consume_voice=True)
        # Register out of order to verify sorting
        router.register(ai)
        router.register(music)

        winner = await router.dispatch_text(
            TextMessageContext(area="a", channel="c", sender_id="u", sender_name="U", text="点歌 晴天")
        )
        self.assertEqual(winner, "music")
        self.assertEqual(music.seen_texts, ["点歌 晴天"])
        self.assertEqual(ai.seen_texts, [])

        v_winner = await router.dispatch_voice_transcript(
            VoiceTranscriptContext(speaker_uid="1", raw_transcript="小欧 播放晴天")
        )
        self.assertEqual(v_winner, "music")
        self.assertEqual(ai.seen_voices, [])

    async def test_fault_in_one_plugin_does_not_affect_other(self) -> None:
        router = PluginRouter()
        broken = _RecordingPlugin("broken", priority=5, fail=True)
        music = _RecordingPlugin("music", priority=10, consume_text=True)
        router.register(broken)
        router.register(music)

        winner = await router.dispatch_text(
            TextMessageContext(area="a", channel="c", sender_id="u", sender_name="U", text="/skip")
        )
        self.assertEqual(winner, "music")
        self.assertEqual(music.seen_texts, ["/skip"])

    async def test_disabled_plugin_skipped_on_start_and_dispatch(self) -> None:
        router = PluginRouter()
        ai = _RecordingPlugin("ai_chat", priority=50, consume_text=True, enabled=False)
        router.register(ai)

        await router.start_all(None)  # type: ignore[arg-type]
        self.assertFalse(ai.started)

        winner = await router.dispatch_text(
            TextMessageContext(area="a", channel="c", sender_id="u", sender_name="U", text="/ai hi")
        )
        self.assertIsNone(winner)
        self.assertEqual(ai.seen_texts, [])


if __name__ == "__main__":
    unittest.main()
