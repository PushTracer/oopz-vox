"""Unit tests for AppConfig loading and environment overrides."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from oopz_mus.config import AppConfig, normalize_reply_language
from oopz_mus.models import QueueMode


class TestConfig(unittest.TestCase):
    def test_defaults_and_clamping(self) -> None:
        cfg = AppConfig.from_dict(
            {
                "voice": {"default_volume": 999, "volume_step": 0},
                "music": {"default_mode": "单曲循环"},
                "asr": {"wake_words": ["测试小欧"]},
            }
        )
        self.assertEqual(cfg.voice.default_volume, 100)
        self.assertEqual(cfg.voice.volume_step, 1)
        self.assertEqual(cfg.music.default_mode, QueueMode.LOOP_ONE)
        self.assertEqual(cfg.asr.wake_words, ["测试小欧"])
        self.assertEqual(cfg.asr.num_threads, 4)
        self.assertEqual(cfg.asr.vad.silence_ms, 550)
        self.assertAlmostEqual(cfg.asr.vad.silero_threshold, 0.35)
        self.assertAlmostEqual(cfg.ai.voice_followup_seconds, 15.0)
        self.assertTrue(cfg.ai.search.enabled)
        self.assertEqual(cfg.ai.search.mode, "auto")
        self.assertEqual(cfg.ai.search.provider, "auto")
        self.assertTrue(cfg.deadlock.enabled)
        self.assertEqual(cfg.deadlock.api_base_url, "https://api.deadlock-api.com")
        self.assertEqual(cfg.deadlock.language, "schinese")

    def test_env_overrides(self) -> None:
        with patch.dict(
            os.environ,
            {
                "OOPZ_DEFAULT_AREA_ID": "area_xyz",
                "OOPZ_DEFAULT_VOICE_CHANNEL_ID": "vc_123",
                "BILIBILI_SESSDATA": "secret_cookie",
                "OOPZ_VOICE_HEADLESS": "false",
            },
            clear=False,
        ):
            cfg = AppConfig.from_dict({})
            self.assertEqual(cfg.bot.default_area_id, "area_xyz")
            self.assertEqual(cfg.bot.default_voice_channel_id, "vc_123")
            self.assertEqual(cfg.music.bilibili.sessdata, "secret_cookie")
            self.assertFalse(cfg.voice.headless)

    def test_cosyvoice_tts_config_and_env_overrides(self) -> None:
        cfg = AppConfig.from_dict(
            {
                "ai": {
                    "enabled": True,
                    "tts": {
                        "backend": "cosyvoice",
                        "speed": 9.9,
                        "fallback_to_edge": False,
                        "voices": {
                            "toxic": {
                                "label": "毒舌版",
                                "voice": "me",
                                "instruct": "用不耐烦语气说",
                                "speed": 1.15,
                                "ref_audio": "me.wav",
                                "ref_text": "你好",
                            },
                            "friend": "teammate_a",
                        },
                    },
                }
            }
        )
        self.assertEqual(cfg.ai.tts.backend, "cosyvoice")
        self.assertEqual(cfg.ai.tts.api_base_url, "http://172.17.0.1:9880/v1")
        self.assertEqual(cfg.ai.tts.model, "cosyvoice2")
        self.assertEqual(cfg.ai.tts.response_format, "wav")
        self.assertEqual(cfg.ai.tts.voice, "default")
        self.assertAlmostEqual(cfg.ai.tts.speed, 2.0)
        self.assertFalse(cfg.ai.tts.fallback_to_edge)
        self.assertIn("toxic", cfg.ai.tts.voices)
        self.assertEqual(cfg.ai.tts.voices["toxic"].voice, "me")
        self.assertEqual(cfg.ai.tts.voices["toxic"].instruct, "用不耐烦语气说")
        self.assertAlmostEqual(cfg.ai.tts.voices["toxic"].speed, 1.15)
        self.assertEqual(cfg.ai.tts.voices["friend"].voice, "teammate_a")

        with patch.dict(
            os.environ,
            {
                "AI_TTS_BACKEND": "cosyvoice",
                "AI_TTS_VOICE": "custom_spk",
                "AI_TTS_INSTRUCT": "冷漠嘲讽地说",
            },
            clear=False,
        ):
            env_cfg = AppConfig.from_dict({})
            self.assertEqual(env_cfg.ai.tts.backend, "cosyvoice")
            self.assertEqual(env_cfg.ai.tts.api_base_url, "http://172.17.0.1:9880/v1")
            self.assertEqual(env_cfg.ai.tts.model, "cosyvoice2")
            self.assertEqual(env_cfg.ai.tts.response_format, "wav")
            self.assertEqual(env_cfg.ai.tts.voice, "custom_spk")
            self.assertEqual(env_cfg.ai.tts.instruct, "冷漠嘲讽地说")

        with patch.dict(
            os.environ,
            {
                "AI_TTS_BACKEND": "cosyvoice",
                "AI_TTS_RESPONSE_FORMAT": "mp3",
                "AI_REPLY_LANGUAGE": "日语",
            },
            clear=False,
        ):
            fmt_cfg = AppConfig.from_dict({})
            self.assertEqual(fmt_cfg.ai.tts.response_format, "mp3")
            self.assertEqual(fmt_cfg.ai.reply_language, "ja")

        self.assertEqual(normalize_reply_language("中文"), "zh")
        self.assertEqual(normalize_reply_language("日本語"), "ja")
        self.assertEqual(normalize_reply_language("English"), "en")
        self.assertIsNone(normalize_reply_language("klingon"))


if __name__ == "__main__":
    unittest.main()
