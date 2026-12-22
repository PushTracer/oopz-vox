"""Unit tests for EnergyVadSegmenter and VoiceAsrPipeline."""

from __future__ import annotations

import array
import asyncio
import math
import tempfile
import unittest
from pathlib import Path

from oopz_mus.asr.pipeline import VoiceAsrPipeline
from oopz_mus.asr.recognizer import (
    BaseRecognizer,
    SenseVoiceRecognizer,
    preprocess_pcm16_for_asr,
)
from oopz_mus.asr.vad import EnergyVadSegmenter, pcm16_rms
from oopz_mus.config import AsrConfig, VadConfig
from oopz_mus.models import CommandAction, ParsedCommand


def _make_pcm_chunk(amplitude: float, duration_ms: int = 100, sample_rate: int = 16000) -> bytes:
    n = int(sample_rate * duration_ms / 1000)
    samples = array.array("h")
    for i in range(n):
        val = int(amplitude * 32767.0 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
        samples.append(max(-32768, min(32767, val)))
    return samples.tobytes()


class _FakeRecognizer(BaseRecognizer):
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def recognize(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        self.calls += 1
        if self._responses:
            return self._responses.pop(0)
        return ""


class TestEnergyVad(unittest.TestCase):
    def test_energy_vad_emits_utterance_with_preroll(self) -> None:
        cfg = VadConfig(
            sample_rate=16000,
            energy_threshold=0.05,
            min_speech_ms=300,
            silence_ms=400,
            max_speech_ms=3000,
        )
        vad = EnergyVadSegmenter(cfg)
        silence = _make_pcm_chunk(0.0, 100)
        speech = _make_pcm_chunk(0.5, 100)

        self.assertAlmostEqual(pcm16_rms(silence), 0.0, places=4)
        self.assertGreater(pcm16_rms(speech), 0.3)

        # Feed 2 silent chunks (pre-roll)
        self.assertEqual(vad.feed(silence), [])
        self.assertEqual(vad.feed(silence), [])

        # Feed 5 speech chunks (500ms)
        for _ in range(5):
            self.assertEqual(vad.feed(speech), [])

        # Feed 4 silent chunks (400ms >= silence_ms) -> should emit 1 utterance
        emitted = []
        for _ in range(4):
            emitted.extend(vad.feed(silence))

        self.assertEqual(len(emitted), 1)
        # Pre-roll (200ms) + speech (500ms) + trailing silence (400ms) = 1100ms
        expected_bytes = int(16000 * 2 * 1.1)
        self.assertEqual(len(emitted[0]), expected_bytes)

    def test_energy_vad_rejects_short_burst(self) -> None:
        cfg = VadConfig(energy_threshold=0.05, min_speech_ms=400, silence_ms=300)
        vad = EnergyVadSegmenter(cfg)
        speech = _make_pcm_chunk(0.5, 100)
        silence = _make_pcm_chunk(0.0, 100)

        vad.feed(speech)
        vad.feed(speech)  # only 200ms < 400ms
        out = []
        for _ in range(4):
            out.extend(vad.feed(silence))
        self.assertEqual(out, [])


class TestAsrPreprocessing(unittest.TestCase):
    def test_preprocess_pcm16_dc_agc_and_padding(self) -> None:
        # 1. DC offset removal + AGC boost on quiet speech (amplitude=0.02) + padding (+7200 at 16kHz)
        n = 3200  # 200ms at 16kHz
        dc_val = 4000
        raw_samples = array.array(
            "h",
            [
                max(-32768, min(32767, dc_val + int(0.02 * 32767.0 * math.sin(2.0 * math.pi * 440.0 * i / 16000))))
                for i in range(n)
            ],
        )
        out = preprocess_pcm16_for_asr(raw_samples.tobytes(), 16000, np_module=None)
        self.assertEqual(len(out), n + 3200 + 4000)
        self.assertTrue(all(x == 0.0 for x in out[:3200]))
        self.assertTrue(all(x == 0.0 for x in out[-4000:]))

        active = out[3200 : 3200 + n]
        mean_active = sum(active) / len(active)
        self.assertAlmostEqual(mean_active, 0.0, places=3)
        peak_active = max(abs(x) for x in active)
        rms_active = math.sqrt(sum(x * x for x in active) / len(active))
        # Quiet 0.02 amplitude (rms ~ 0.0141) should be boosted by 6x -> peak ~ 0.12, rms ~ 0.085 <= 0.92
        self.assertGreater(rms_active, 0.07)
        self.assertLessEqual(peak_active, 0.92)

        # 2. Near-silence (amplitude=0.0005 < min_rms_for_agc) must NOT be amplified
        quiet_pcm = _make_pcm_chunk(0.0005, duration_ms=200, sample_rate=16000)
        quiet_out = preprocess_pcm16_for_asr(quiet_pcm, 16000, np_module=None)
        quiet_peak = max(abs(x) for x in quiet_out)
        self.assertLess(quiet_peak, 0.002)

    def test_resolve_model_files_prefers_fp32_over_int8(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "tokens.txt").write_text("a 0\n", encoding="utf-8")
            int8_path = model_dir / "model.int8.onnx"
            int8_path.write_bytes(b"int8")

            rec = object.__new__(SenseVoiceRecognizer)
            rec.config = AsrConfig(model_dir=str(model_dir))
            model_file, tokens_file = rec._resolve_model_files()
            self.assertEqual(model_file, int8_path)
            self.assertEqual(tokens_file, model_dir / "tokens.txt")

            fp32_path = model_dir / "model.onnx"
            fp32_path.write_bytes(b"fp32")
            model_file2, _ = rec._resolve_model_files()
            self.assertEqual(model_file2, fp32_path)


class TestVoiceAsrPipeline(unittest.IsolatedAsyncioTestCase):
    async def test_pipeline_end_to_end_voice_command(self) -> None:
        received: list[tuple[str, ParsedCommand]] = []
        done = asyncio.Event()

        async def on_cmd(uid: str, cmd: ParsedCommand) -> None:
            received.append((uid, cmd))
            done.set()

        asr_cfg = AsrConfig(
            enabled=True,
            silero_vad_model="nonexistent_silero.onnx",  # force energy fallback
            vad=VadConfig(
                energy_threshold=0.05,
                min_speech_ms=300,
                silence_ms=300,
                user_cooldown_seconds=0.0,
            ),
        )
        fake_rec = _FakeRecognizer(["<|zh|><|NEUTRAL|>小欧 播放晴天"])
        pipeline = VoiceAsrPipeline(asr_cfg, on_command=on_cmd, recognizer=fake_rec)

        started = await pipeline.start()
        self.assertTrue(started)

        try:
            speech = _make_pcm_chunk(0.5, 100)
            silence = _make_pcm_chunk(0.0, 100)
            for _ in range(4):
                pipeline.feed_audio("10001", speech, 16000)
            for _ in range(3):
                pipeline.feed_audio("10001", silence, 16000)

            await asyncio.wait_for(done.wait(), timeout=2.0)
            self.assertEqual(len(received), 1)
            uid, cmd = received[0]
            self.assertEqual(uid, "10001")
            self.assertEqual(cmd.action, CommandAction.PLAY)
            self.assertEqual(cmd.query, "晴天")
        finally:
            await pipeline.stop()


if __name__ == "__main__":
    unittest.main()
