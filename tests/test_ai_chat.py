"""Unit & async isolation tests for AiChatPlugin (text + voice TTS over dual bus)."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Any

from oopz_mus.asr.fuzzy import apply_asr_corrections, extract_after_wake_word
from oopz_mus.config import AppConfig
from oopz_mus.core.plugin import BotActionContext, BotActionResult, TextMessageContext, VoiceTranscriptContext
from oopz_mus.plugins.ai_chat.llm import (
    BaseLlmClient,
    ConversationMemory,
    extract_message_content,
    parse_sse_delta,
)
from oopz_mus.plugins.ai_chat.plugin import (
    AiChatPlugin,
    SentenceStreamBuffer,
    needs_bot_actions,
    needs_bot_knowledge,
    parse_action_directives,
    parse_correction_pairs,
    parse_wake_words_arg,
)
from oopz_mus.plugins.ai_chat.search import (
    SearchResult,
    format_search_context,
    parse_bing_cn_html,
    parse_moegirl_search_json,
    should_trigger_web_search,
)
from oopz_mus.plugins.ai_chat.store import AiSettingsStore
from oopz_mus.plugins.ai_chat.tts import (
    BaseTtsSynthesizer,
    CosyVoiceTtsSynthesizer,
    EdgeTtsSynthesizer,
    FallbackTtsSynthesizer,
    create_tts_synthesizer,
    prepare_tts_text,
)


class _FakeLlm(BaseLlmClient):
    def __init__(self, reply: str = "你好呀！", fail: bool = False) -> None:
        self.reply = reply
        self.fail = fail
        self.calls: list[list[dict[str, str]]] = []

    async def chat(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        if self.fail:
            raise RuntimeError("simulated API timeout")
        return self.reply


class _FakeTts(BaseTtsSynthesizer):
    def __init__(self, tmp_dir: Path) -> None:
        self.tmp_dir = tmp_dir
        self.texts: list[str] = []

    async def synthesize(self, text: str) -> tuple[Path, str]:
        self.texts.append(text)
        p = self.tmp_dir / "reply.mp3"
        p.write_bytes(b"fake-mp3")
        return p, "audio/mpeg"


class _FakeRuntime:
    def __init__(self, *, in_voice: bool = True) -> None:
        self._in_voice = in_voice
        self.spoken: list[tuple[Path, int, bool, float]] = []
        self.stop_speech_calls = 0
        self.announcements: list[str] = []

    @property
    def is_in_voice(self) -> bool:
        return self._in_voice

    async def speak_file(
        self,
        file_path: Path,
        *,
        mime_type: str | None = None,
        volume: int = 85,
        duck_music: bool = True,
        duck_ratio: float = 0.25,
    ) -> bool:
        self.spoken.append((file_path, volume, duck_music, duck_ratio))
        return True

    async def stop_speech(self) -> None:
        self.stop_speech_calls += 1

    async def send_announcement(self, text: str) -> None:
        self.announcements.append(text)


class TestAiChatHelpers(unittest.TestCase):
    def test_prepare_tts_text_and_memory(self) -> None:
        cleaned = prepare_tts_text("看看 **这里** https://example.com/abc `code`", max_chars=50)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertIn("链接", cleaned)

        mem = ConversationMemory(max_turns=2)
        mem.record_turn("s1", "q1", "a1")
        mem.record_turn("s1", "q2", "a2")
        mem.record_turn("s1", "q3", "a3")
        msgs = mem.build_messages("s1", "sys", "q4")
        # system + 2 kept turns (4 msgs) + new user msg = 6
        self.assertEqual(len(msgs), 6)
        self.assertEqual(msgs[1]["content"], "q2")
        mem.clear("s1")
        self.assertEqual(len(mem.build_messages("s1", "sys", "q5")), 2)

        self.assertEqual(extract_message_content({"message": {"content": " こんにちは "}}), "こんにちは")
        self.assertEqual(
            extract_message_content(
                {"message": {"content": [{"type": "text", "text": "Part 1"}, {"type": "text", "text": "Part 2"}]}}
            ),
            "Part 1\nPart 2",
        )
        self.assertEqual(
            extract_message_content({"message": {"content": "", "reasoning_content": "thinking..."}}),
            "",
        )

    def test_aggressive_persona_and_live_system_knowledge_prompt(self) -> None:
        cfg = AppConfig.from_dict({"ai": {"enabled": True}})
        self.assertEqual(cfg.ai.max_tokens, 512)
        self.assertAlmostEqual(cfg.ai.temperature, 0.85)
        self.assertNotIn("友好 AI 伙伴", cfg.ai.system_prompt)
        self.assertIn("毒舌", cfg.ai.system_prompt)

        class _RichRuntime(_FakeRuntime):
            asr_enabled = True

            def get_help_sections(self) -> list[str]:
                return [
                    "【打字点歌】\n• /play <歌名>：B站点歌",
                    "【Apex 战绩档案】\n• /apex bind uid:<数字UID>：防重名绑定",
                ]

        plugin = AiChatPlugin(cfg, llm_client=_FakeLlm())
        plugin._runtime = _RichRuntime(in_voice=True)  # type: ignore[assignment]

        text_prompt = plugin.build_system_prompt(speak_in_voice=False)
        self.assertIn("【打字点歌】", text_prompt)
        self.assertIn("【Apex 战绩档案】", text_prompt)
        self.assertIn("/apex bind uid:<数字>", text_prompt)
        self.assertIn("Agora RTC 双总线混音", text_prompt)
        self.assertIn("【输出要求：文字频道模式】", text_prompt)
        self.assertIn("已连麦在房", text_prompt)
        self.assertIn("语音识别：开启", text_prompt)

        voice_prompt_casual = plugin.build_system_prompt(speak_in_voice=True, user_prompt="今天吃什么")
        self.assertIn("【输出要求：语音频道实时口播模式】", voice_prompt_casual)
        self.assertIn("仅输出 1~2 句超短纯口语", voice_prompt_casual)
        # Casual voice chat skips bulky bot-help documentation for lower TTFT
        self.assertNotIn("【本机器人（oopz-mus）核心系统知识】", voice_prompt_casual)
        self.assertNotIn("【打字点歌】", voice_prompt_casual)

        voice_prompt_help = plugin.build_system_prompt(speak_in_voice=True, user_prompt="Apex 战绩怎么绑定")
        self.assertIn("【本机器人（oopz-mus）核心系统知识】", voice_prompt_help)
        self.assertIn("【Apex 战绩档案】", voice_prompt_help)
        self.assertFalse(needs_bot_knowledge("今天天气怎么样"))
        self.assertTrue(needs_bot_knowledge("怎么切换音色"))

        # Minimal runtime without get_help_sections / asr_enabled must still work safely
        plugin._runtime = _FakeRuntime(in_voice=False)  # type: ignore[assignment]
        fallback_prompt = plugin.build_system_prompt(speak_in_voice=False)
        self.assertIn("【本机器人（oopz-mus）核心系统知识】", fallback_prompt)
        self.assertIn("未在语音频道", fallback_prompt)

    def test_streaming_sentence_splitter_and_sse_parser(self) -> None:
        buf = SentenceStreamBuffer(min_first_chars=4, min_next_chars=8)
        self.assertEqual(buf.push("こんに"), [])
        self.assertEqual(buf.push("ちは！今日は"), ["こんにちは！"])
        self.assertEqual(buf.push("いい天気ですね。"), ["今日はいい天気ですね。"])
        self.assertEqual(buf.push("またね"), [])
        self.assertEqual(buf.flush(), ["またね"])

        # Default preserves commas so prosody stays cohesive
        buf_cohesive = SentenceStreamBuffer()
        self.assertEqual(buf_cohesive.push("今天的天气其实非常不错，"), [])
        self.assertEqual(buf_cohesive.push("我们一会儿去打游戏吧。"), ["今天的天气其实非常不错，我们一会儿去打游戏吧。"])

        # Optional eager first-clause split when explicitly enabled
        buf_eager = SentenceStreamBuffer(split_first_comma=True, first_clause_chars=10, min_next_chars=8)
        self.assertEqual(buf_eager.push("今天的天气其实"), [])
        self.assertEqual(buf_eager.push("非常不错，"), ["今天的天气其实非常不错，"])
        self.assertEqual(buf_eager.push("我们一会儿去打游戏吧。"), ["我们一会儿去打游戏吧。"])

        # Decimal numbers must not cause bogus English period splits
        buf_en = SentenceStreamBuffer()
        self.assertEqual(buf_en.push("Version 2.5 is ready. Let us go!"), ["Version 2.5 is ready."])
        self.assertEqual(buf_en.flush(), ["Let us go!"])

        # SSE delta parsing
        text, fr, has_r = parse_sse_delta(
            {"choices": [{"delta": {"content": "hello"}, "finish_reason": None}]}
        )
        self.assertEqual(text, "hello")
        self.assertEqual(fr, "")
        self.assertFalse(has_r)

        text2, fr2, has_r2 = parse_sse_delta(
            {"choices": [{"delta": {"content": "", "reasoning_content": "step1"}, "finish_reason": "length"}]}
        )
        self.assertEqual(text2, "")
        self.assertEqual(fr2, "length")
        self.assertTrue(has_r2)

    def test_fuzzy_pinyin_wake_matching_and_asr_corrections(self) -> None:
        wakes = ["洛琪希", "小欧"]
        # Exact homophones & Mandarin fuzzy initials (l/n/r) all match with just "洛琪希"
        for sample, expected_body in [
            ("洛奇西，你是谁？", "你是谁？"),
            ("洛奇夕魔法都市是什么？", "魔法都市是什么？"),
            ("罗其希，今天吃什么", "今天吃什么"),
            ("诺奇希，帮我查一下", "帮我查一下"),
            ("若琪希，你好呀", "你好呀"),
            ("乐奇西，在吗", "在吗"),
            ("晓偶，你好", "你好"),
        ]:
            body, matched, mode = extract_after_wake_word(sample, wakes)
            self.assertEqual(body, expected_body, msg=f"Failed on sample={sample!r}")
            self.assertIn(matched, wakes)
            self.assertEqual(mode, "pinyin")

        # Must NOT false-trigger on unrelated chatter or bare 2-char partial overlap
        for negative in ["今天天气真不错", "七夕快乐呀", "我觉得这把能赢"]:
            body, _, _ = extract_after_wake_word(negative, wakes)
            self.assertIsNone(body, msg=f"Unexpected false match on {negative!r}")

        # ASR glossary correction parsing and application
        pairs = parse_correction_pairs("魔发都市=魔法都市 七夕->洛琪希")
        self.assertEqual(pairs, [("魔发都市", "魔法都市"), ("七夕", "洛琪希")])
        self.assertEqual(parse_correction_pairs("无职专生 无职转生"), [("无职专生", "无职转生")])
        fixed = apply_asr_corrections("七夕，魔发都市是什么", dict(pairs))
        self.assertEqual(fixed, "洛琪希，魔法都市是什么")

        # Persistence of followup_seconds & asr_corrections in AiSettingsStore
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "ai_settings.json"
            cfg = AppConfig.from_dict({"ai": {"enabled": True, "settings_file": str(store_path)}})
            p1 = AiChatPlugin(cfg, llm_client=_FakeLlm())
            self.assertAlmostEqual(p1.followup_seconds, 15.0)
            p1.set_followup_seconds(20.0)
            p1.add_asr_corrections([("魔发都市", "魔法都市")])

            p2 = AiChatPlugin(cfg, llm_client=_FakeLlm())
            self.assertAlmostEqual(p2.followup_seconds, 20.0)
            self.assertEqual(p2.asr_corrections, {"魔发都市": "魔法都市"})
            p2.clear_asr_corrections()
            p3 = AiChatPlugin(cfg, llm_client=_FakeLlm())
            self.assertEqual(p3.asr_corrections, {})

    def test_web_search_triggers_parsers_and_runtime_overrides(self) -> None:
        # Auto mode skips casual chatter (0ms latency) and triggers on memes/news/explicit queries
        self.assertEqual(should_trigger_web_search("你好", mode="auto"), (False, ""))
        self.assertEqual(should_trigger_web_search("没什么让你帮忙的", mode="auto"), (False, ""))

        do_s, q1 = should_trigger_web_search("帮我查一下魔法都市是什么梗？", mode="auto")
        self.assertTrue(do_s)
        self.assertIn("魔法都市", q1)

        do_s2, q2 = should_trigger_web_search("Apex最新版本更新了什么", mode="auto")
        self.assertTrue(do_s2)
        self.assertIn("Apex", q2)

        self.assertEqual(should_trigger_web_search("查一下今天新闻", mode="off"), (False, ""))
        do_s3, _ = should_trigger_web_search("聊聊这把怎么打", mode="always")
        self.assertTrue(do_s3)

        # Bing CN HTML parser + Moegirl MediaWiki JSON parser
        sample_bing = (
            '<div class="b_focusTextMedium">魔法都市夏利亚是无职转生中的重要城市。</div>'
            '<li class="b_algo"><h2><a href="https://example.com/a">什么是魔法都市梗</a></h2>'
            '<div class="b_caption"><p>这是一个流行于动漫圈的梗介绍。</p></div></li>'
        )
        parsed = parse_bing_cn_html(sample_bing, max_results=3)
        self.assertEqual(len(parsed), 2)
        self.assertIn("夏利亚", parsed[0].snippet)
        self.assertEqual(parsed[1].title, "什么是魔法都市梗")

        moe_parsed = parse_moegirl_search_json(
            {"query": {"search": [{"title": "洛琪希·米格路迪亚", "snippet": "《<span>无职转生</span>》女主角之一"}]}}
        )
        self.assertEqual(len(moe_parsed), 1)
        self.assertEqual(moe_parsed[0].snippet, "《无职转生》女主角之一")

        ctx_block = format_search_context("魔法都市", [SearchResult(title="词条", snippet="摘要内容")], now_str="2026-11-22")
        self.assertIn("联网实时检索参考", ctx_block)
        self.assertIn("2026-11-22", ctx_block)
        self.assertIn("摘要内容", ctx_block)

        # Runtime persistence of search_mode & model
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "ai_settings.json"
            cfg = AppConfig.from_dict({"ai": {"enabled": True, "model": "deepseek-flash", "settings_file": str(store_path)}})
            p1 = AiChatPlugin(cfg, llm_client=_FakeLlm())
            ok, _ = p1.set_search_mode("on")
            self.assertTrue(ok)
            self.assertEqual(p1.search_mode, "always")
            p1.set_model("deepseek-chat")
            self.assertEqual(p1.active_model, "deepseek-chat")

            p2 = AiChatPlugin(AppConfig.from_dict({"ai": {"enabled": True, "model": "deepseek-flash", "settings_file": str(store_path)}}), llm_client=_FakeLlm())
            self.assertEqual(p2.search_mode, "always")
            self.assertEqual(p2.active_model, "deepseek-chat")
            prompt_with_search = p2.build_system_prompt(speak_in_voice=True, user_prompt="你好", search_context=ctx_block)
            self.assertIn("【当前日期】", prompt_with_search)
            self.assertIn("摘要内容", prompt_with_search)

    def test_bot_action_intent_detection_and_directive_parsing(self) -> None:
        # Casual chatter stays 0-overhead (False)
        self.assertFalse(needs_bot_actions("今天天气真不错"))
        self.assertFalse(needs_bot_actions("你觉得他操作怎么样"))

        # Explicit music / Apex / AI settings control triggers actions (including English & ASR homophones)
        self.assertTrue(needs_bot_actions("音量15"))
        self.assertTrue(needs_bot_actions("播放他的斯威福特全集"))
        self.assertTrue(needs_bot_actions("现在什么图"))
        self.assertTrue(needs_bot_actions("帮我查一下战记"))
        self.assertTrue(needs_bot_actions("换成日语跟我说话"))
        self.assertTrue(needs_bot_actions("有指定的 你直接使用那个杠SKIP就好了"))
        self.assertTrue(needs_bot_actions("从疙达里杀除这首晴天"))
        self.assertTrue(needs_bot_actions("查一下我的死锁战绩"))
        self.assertTrue(needs_bot_actions("死锁现在什么英雄厉害"))

        # Follow-up confirmation triggers actions only when previous turn discussed actions
        self.assertFalse(needs_bot_actions("没错，就是她的放吧", recent_context="今天吃什么"))
        self.assertTrue(needs_bot_actions("没错，就是她的放吧", recent_context="播放泰勒斯威夫特全集"))

        # Action directive parsing strips tags cleanly (supports double/single brackets & smart quotes)
        acts, clean = parse_action_directives('[[ACTION:music_volume {"volume": 15}]] 好的，已经帮你调到15%啦。')
        self.assertEqual(acts, [("music_volume", {"volume": 15})])
        self.assertEqual(clean, "好的，已经帮你调到15%啦。")

        acts2, clean2 = parse_action_directives('[[ACTION:apex_stats]]')
        self.assertEqual(acts2, [("apex_stats", {})])
        self.assertEqual(clean2, "")

        acts3, clean3 = parse_action_directives('[ACTION:music_play {“query”: “泰勒斯威夫特”}] 马上播放！')
        self.assertEqual(acts3, [("music_play", {"query": "泰勒斯威夫特"})])
        self.assertEqual(clean3, "马上播放！")

        # Hallucinated "[系统执行结果]" block is always stripped
        acts4, clean4 = parse_action_directives("好，继续播放。\n[系统执行结果]\n- music_resume (成功): ▶️ 已继续播放。")
        self.assertEqual(acts4, [])
        self.assertEqual(clean4, "好，继续播放。")


class TestVoiceCloningTts(unittest.TestCase):
    def test_cosyvoice_factory_and_fallback_wrapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_fallback = AppConfig.from_dict(
                {
                    "ai": {
                        "enabled": True,
                        "tts": {
                            "enabled": True,
                            "backend": "cosyvoice",
                            "fallback_to_edge": True,
                            "fallback_edge_voice": "zh-CN-YunxiNeural",
                        },
                    }
                }
            )
            synth = create_tts_synthesizer(cfg_fallback.ai, cache_root=tmp)
            self.assertIsInstance(synth, FallbackTtsSynthesizer)
            assert isinstance(synth, FallbackTtsSynthesizer)
            self.assertIsInstance(synth.primary, CosyVoiceTtsSynthesizer)
            self.assertIsInstance(synth.fallback, EdgeTtsSynthesizer)
            self.assertTrue(synth.supports_pcm_stream)
            self.assertFalse(synth.fallback.supports_pcm_stream)
            self.assertEqual(synth.fallback.active_voice, "zh-CN-YunxiNeural")

            cfg_direct = AppConfig.from_dict(
                {
                    "ai": {
                        "enabled": True,
                        "tts": {
                            "enabled": True,
                            "backend": "cosyvoice",
                            "fallback_to_edge": False,
                        },
                    }
                }
            )
            direct = create_tts_synthesizer(cfg_direct.ai, cache_root=tmp)
            self.assertIsInstance(direct, CosyVoiceTtsSynthesizer)

    def test_cosyvoice_request_builder_isolation_and_voice_switching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig.from_dict(
                {
                    "ai": {
                        "enabled": True,
                        "api_base_url": "https://api.deepseek.com/v1",
                        "api_key": "sk-deepseek-secret-should-not-leak",
                        "tts": {
                            "enabled": True,
                            "backend": "cosyvoice",
                            "voice": "toxic",
                            "instruct": "默认语气",
                            "voices": {
                                "toxic": {
                                    "label": "毒舌版",
                                    "voice": "owner_voice",
                                    "instruct": "用不耐烦阴阳怪气的语气说",
                                    "speed": 1.15,
                                    "ref_audio": "owner.wav",
                                    "ref_text": "参考原话",
                                },
                                "calm": {
                                    "label": "平静版",
                                    "voice": "owner_voice",
                                },
                            },
                        },
                    }
                }
            )
            synth = CosyVoiceTtsSynthesizer(cfg.ai, output_dir=Path(tmp))
            url, headers, payload, ext = synth.build_speech_request("菜就多练 **别送了**")
            self.assertEqual(url, "http://172.17.0.1:9880/v1/audio/speech")
            self.assertNotIn("Authorization", headers)
            self.assertEqual(ext, "wav")
            self.assertEqual(payload["model"], "cosyvoice2")
            self.assertEqual(payload["voice"], "owner_voice")
            self.assertEqual(payload["instruct"], "用不耐烦阴阳怪气的语气说")
            self.assertEqual(payload["speed"], 1.15)
            self.assertEqual(payload["ref_audio"], "owner.wav")
            self.assertEqual(payload["ref_text"], "参考原话")
            self.assertEqual(payload["input"], "菜就多练 别送了")

            # Preset lookup and dynamic voice switching
            self.assertEqual(sorted(synth.list_voices()), ["calm", "toxic"])
            ok, msg = synth.set_voice("CALM")
            self.assertTrue(ok)
            self.assertEqual(synth.active_voice, "calm")
            self.assertIn("calm", msg)

            ok2, _ = synth.set_voice("brand_new_clip")
            self.assertTrue(ok2)
            self.assertEqual(synth.active_voice, "brand_new_clip")
            _, _, payload2, _ = synth.build_speech_request("喂")
            self.assertEqual(payload2["voice"], "brand_new_clip")

            plugin = AiChatPlugin(cfg, llm_client=_FakeLlm(), tts=synth)
            plugin._runtime = _FakeRuntime(in_voice=True)  # type: ignore[assignment]
            self.assertIn("/ai voice", plugin.help_section())
            self.assertIn("/ai voice", plugin.build_system_prompt(speak_in_voice=False))

    def test_local_cosyvoice_server_pure_helpers(self) -> None:
        script_path = Path(__file__).resolve().parent.parent / "scripts" / "local_cosyvoice_server.py"
        spec = importlib.util.spec_from_file_location("test_local_cosyvoice_server", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)

        # Instruct formatting avoids duplicate <|endofprompt|>
        self.assertEqual(
            mod.format_instruct_text("用嘲讽的语气说", frontend_adds_endofprompt=False),
            "用嘲讽的语气说<|endofprompt|>",
        )
        self.assertEqual(
            mod.format_instruct_text("用嘲讽的语气说<|endofprompt|>", frontend_adds_endofprompt=False),
            "用嘲讽的语气说<|endofprompt|>",
        )
        self.assertEqual(
            mod.format_instruct_text("用嘲讽的语气说<|endofprompt|>", frontend_adds_endofprompt=True),
            "用嘲讽的语气说",
        )
        self.assertEqual(mod.format_instruct_text("   ", frontend_adds_endofprompt=False), "")

        # WAV encoder produces valid mono 16-bit RIFF/WAVE bytes without torch/numpy
        wav_bytes = mod.float_samples_to_wav_bytes([0.0, 0.5, -0.5, 1.5, -1.5], 24000)
        self.assertTrue(wav_bytes.startswith(b"RIFF"))
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 24000)
            self.assertEqual(wf.getnframes(), 5)

        padded_wav = mod.float_samples_to_wav_bytes(
            [0.5, -0.5],
            16000,
            lead_silence_ms=100,
            trail_silence_ms=50,
        )
        with wave.open(io.BytesIO(padded_wav), "rb") as wf:
            # 1600 lead + 2 samples + 800 trail = 2402 frames
            self.assertEqual(wf.getnframes(), 2402)

        # Voice discovery from wav + sidecars + voices.json
        with tempfile.TemporaryDirectory() as tmp:
            vdir = Path(tmp)
            (vdir / "hero.wav").write_bytes(wav_bytes)
            (vdir / "hero.txt").write_text("这就是测试参考文本。", encoding="utf-8")
            (vdir / "hero.json").write_text(
                json.dumps({"label": "英雄原声", "speed": 1.1}),
                encoding="utf-8",
            )
            (vdir / "voices.json").write_text(
                json.dumps(
                    {
                        "voices": {
                            "default": {
                                "ref_audio": "hero",
                                "instruct": "不耐烦地说",
                                "label": "默认毒舌",
                                "speed": 1.2,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            voices = mod.discover_voices(vdir)
            self.assertIn("hero", voices)
            self.assertIn("default", voices)
            self.assertEqual(voices["hero"].ref_text, "这就是测试参考文本。")
            self.assertEqual(voices["hero"].label, "英雄原声")
            self.assertAlmostEqual(voices["hero"].speed, 1.1)
            self.assertEqual(voices["default"].ref_audio, (vdir / "hero.wav").resolve())
            self.assertEqual(voices["default"].ref_text, "这就是测试参考文本。")
            self.assertEqual(voices["default"].instruct, "不耐烦地说")
            self.assertAlmostEqual(voices["default"].speed, 1.2)
            self.assertEqual(mod.resolve_voice_entry(voices, "HERO"), voices["hero"])

            # Non-audio text file diagnostics (HTML / Git LFS pointer / empty vs valid WAV)
            html_fake = vdir / "fake.mp3"
            html_fake.write_text("<!DOCTYPE html><html>GitHub</html>", encoding="utf-8")
            self.assertIn("HTML", mod.detect_non_audio_text_file(html_fake) or "")
            lfs_fake = vdir / "lfs.mp3"
            lfs_fake.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\n", encoding="utf-8")
            self.assertIn("Git LFS", mod.detect_non_audio_text_file(lfs_fake) or "")
            self.assertIsNone(mod.detect_non_audio_text_file(vdir / "hero.wav"))

            # Prompt input mode auto-detection (new path-based vs legacy tensor-based CosyVoice)
            class _NewCosyVoice:
                def inference_zero_shot(self, tts_text, prompt_text, prompt_wav, stream=False):
                    pass

            class _LegacyCosyVoice:
                def inference_zero_shot(self, tts_text, prompt_text, prompt_speech_16k, stream=False):
                    pass

            self.assertTrue(mod.detect_prompt_expects_path(_NewCosyVoice()))
            self.assertFalse(mod.detect_prompt_expects_path(_LegacyCosyVoice()))

            # Multilingual adaptation for CosyVoice2
            ja_txt, ja_inst, ja_ref = mod.adapt_tts_for_language(
                "おはよう、今日も頑張りましょう。",
                "用平静认真的中文口语语气说",
                "这是中文参考文本",
                "ja",
            )
            self.assertEqual(ja_txt, "おはよう、今日も頑張りましょう。")
            self.assertIn("日语", ja_inst)
            self.assertNotIn("中文", ja_inst)

            _, _, ja_cross_ref = mod.adapt_tts_for_language("おはよう", "", "中文参考文本", "ja")
            self.assertEqual(ja_cross_ref, "")

            en_txt, en_inst, en_ref = mod.adapt_tts_for_language("Hello there!", "", "中文参考文本", "en")
            self.assertEqual(en_txt, "<|en|>Hello there!")
            self.assertEqual(en_inst, "")
            self.assertEqual(en_ref, "")

            _, en_inst2, _ = mod.adapt_tts_for_language("Nice shot.", "用嘲讽语气说", "", "en")
            self.assertIn("英语", en_inst2)

    def test_cloud_runtime_prompt_wake_words_and_multilingual_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "ai_settings.json"
            cfg = AppConfig.from_dict(
                {
                    "ai": {
                        "enabled": True,
                        "settings_file": str(settings_path),
                        "tts": {
                            "enabled": True,
                            "backend": "cosyvoice",
                            "fallback_to_edge": True,
                            "fallback_edge_voice": "zh-CN-XiaoxiaoNeural",
                        },
                    }
                }
            )
            synth = create_tts_synthesizer(cfg.ai, cache_root=tmp)
            assert isinstance(synth, FallbackTtsSynthesizer)
            plugin = AiChatPlugin(cfg, llm_client=_FakeLlm(), tts=synth)
            plugin._runtime = _FakeRuntime(in_voice=True)  # type: ignore[assignment]

            # 1. Cloud persona edit & append
            plugin.set_system_prompt("你是温柔认真的水圣级魔术师洛琪希。")
            plugin.append_system_prompt("平时称呼对方为鲁迪。")
            self.assertIn("洛琪希", plugin.system_prompt)
            self.assertIn("鲁迪", plugin.system_prompt)

            # 2. Cloud wake word edit (parse, add, remove, longest-first matching)
            parsed = parse_wake_words_arg("洛琪希, 洛奇希、roxy | roxy")
            self.assertEqual(parsed, ["洛琪希", "洛奇希", "roxy"])
            plugin.set_wake_words(parsed)
            plugin.add_wake_words(["小洛"])
            self.assertEqual(plugin._extract_after_wake_word("洛琪希，今天吃什么"), "今天吃什么")
            self.assertEqual(plugin._extract_after_wake_word("洛 琪 希，今天吃什么"), "今天吃什么")
            self.assertEqual(plugin._extract_after_wake_word("Roxy, hello world"), "hello world")
            ok_rm, remaining, _ = plugin.remove_wake_words(["小洛"])
            self.assertTrue(ok_rm)
            self.assertNotIn("小洛", remaining)

            # 3. Forced output language switch (ja & en) updates both LLM prompt and TTS (CosyVoice + Edge fallback)
            ok_ja, _ = plugin.set_reply_language("日语")
            self.assertTrue(ok_ja)
            self.assertEqual(plugin.reply_language, "ja")
            self.assertEqual(synth.active_language, "ja")
            self.assertEqual(synth.fallback.active_voice, "ja-JP-NanamiNeural")
            _, _, ja_payload, _ = synth.primary.build_speech_request("こんにちは")  # type: ignore[attr-defined]
            self.assertEqual(ja_payload["language"], "ja")
            ja_sys = plugin.build_system_prompt(speak_in_voice=True)
            self.assertIn("【强制输出语言：日语（日本語）】", ja_sys)
            self.assertIn("你是温柔认真的水圣级魔术师洛琪希。", ja_sys)
            self.assertNotIn("保持毒舌高冷", ja_sys)

            ok_en, _ = plugin.set_reply_language("english")
            self.assertTrue(ok_en)
            self.assertEqual(synth.fallback.active_voice, "en-US-AriaNeural")
            en_sys = plugin.build_system_prompt(speak_in_voice=True)
            self.assertIn("【强制输出语言：英语（English）】", en_sys)
            self.assertIn("Output ONLY 1-2 short natural spoken English sentences", en_sys)

            # 4. Persistence across restart (new AiChatPlugin loading same settings_file)
            synth.set_voice("roxy3")
            plugin._store.set_active_voice("roxy3")
            synth2 = create_tts_synthesizer(cfg.ai, cache_root=tmp)
            plugin2 = AiChatPlugin(cfg, llm_client=_FakeLlm(), tts=synth2, settings_store=AiSettingsStore(settings_path))
            self.assertIn("洛琪希", plugin2.system_prompt)
            self.assertIn("roxy", [w.lower() for w in plugin2.wake_words])
            self.assertEqual(plugin2.reply_language, "en")
            self.assertIsNotNone(synth2)
            assert synth2 is not None
            self.assertEqual(synth2.active_voice, "roxy3")
            self.assertEqual(synth2.active_language, "en")
            self.assertIn("/ai prompt", plugin2.help_section())
            self.assertIn("/ai wake", plugin2.help_section())
            self.assertIn("/ai lang", plugin2.help_section())


class TestAiChatPluginAsync(unittest.IsolatedAsyncioTestCase):
    async def test_text_chat_and_stop_speech_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig.from_dict(
                {
                    "ai": {
                        "enabled": True,
                        "user_cooldown_seconds": 0.0,
                        "model": "test-model",
                        "search": {"enabled": False},
                    }
                }
            )
            llm = _FakeLlm("今天很适合开黑！")
            tts = _FakeTts(Path(tmp))
            runtime = _FakeRuntime(in_voice=True)

            plugin = AiChatPlugin(cfg, llm_client=llm, tts=tts)
            await plugin.start(runtime)  # type: ignore[arg-type]
            try:
                replies: list[str] = []

                async def reply(msg: str) -> None:
                    replies.append(msg)

                # Normal chat without prefix or mention is ignored
                ignored = await plugin.on_text_message(
                    TextMessageContext(area="a", channel="c", sender_id="u1", sender_name="Alice", text="随便聊聊", reply=reply)
                )
                self.assertFalse(ignored)

                # /ai triggers LLM reply in background without TTS
                consumed = await plugin.on_text_message(
                    TextMessageContext(area="a", channel="c", sender_id="u1", sender_name="Alice", text="/ai 今天适合开黑吗", reply=reply)
                )
                self.assertTrue(consumed)
                await asyncio.sleep(0.05)
                self.assertEqual(len(replies), 1)
                self.assertIn("今天很适合开黑！", replies[0])
                self.assertEqual(len(runtime.spoken), 0)

                # /ai stop calls stop_speech ONLY
                await plugin.on_text_message(
                    TextMessageContext(area="a", channel="c", sender_id="u1", sender_name="Alice", text="/ai stop", reply=reply)
                )
                self.assertEqual(runtime.stop_speech_calls, 1)
            finally:
                await plugin.stop()

    async def test_voice_chat_speaks_on_isolated_speech_bus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig.from_dict(
                {
                    "ai": {
                        "enabled": True,
                        "voice_enabled": True,
                        "user_cooldown_seconds": 0.0,
                        "search": {"enabled": False},
                        "tts": {"enabled": True, "volume": 90, "duck_music": True, "duck_ratio": 0.2},
                    }
                }
            )
            llm = _FakeLlm("打野来抓下路吧")
            tts = _FakeTts(Path(tmp))
            runtime = _FakeRuntime(in_voice=True)

            plugin = AiChatPlugin(cfg, llm_client=llm, tts=tts)
            await plugin.start(runtime)  # type: ignore[arg-type]
            try:
                consumed = await plugin.on_voice_transcript(
                    VoiceTranscriptContext(
                        speaker_uid="2001",
                        raw_transcript="<|zh|><|NEUTRAL|>小欧，帮我看看下路怎么打",
                        area="a",
                        voice_channel="vc1",
                        announce=runtime.send_announcement,
                    )
                )
                self.assertTrue(consumed)
                await asyncio.sleep(0.05)

                self.assertEqual(len(tts.texts), 1)
                self.assertEqual(len(runtime.spoken), 1)
                _, vol, duck, ratio = runtime.spoken[0]
                self.assertEqual(vol, 90)
                self.assertTrue(duck)
                self.assertAlmostEqual(ratio, 0.2)

                # Voice interrupt stops ONLY AI speech
                interrupted = await plugin.on_voice_transcript(
                    VoiceTranscriptContext(speaker_uid="2001", raw_transcript="小欧 别说了")
                )
                self.assertTrue(interrupted)
                self.assertEqual(runtime.stop_speech_calls, 1)
            finally:
                await plugin.stop()

    async def test_llm_failure_is_gracefully_contained(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig.from_dict(
                {"ai": {"enabled": True, "user_cooldown_seconds": 0.0, "search": {"enabled": False}}}
            )
            llm = _FakeLlm(fail=True)
            tts = _FakeTts(Path(tmp))
            runtime = _FakeRuntime(in_voice=True)

            plugin = AiChatPlugin(cfg, llm_client=llm, tts=tts)
            await plugin.start(runtime)  # type: ignore[arg-type]
            try:
                replies: list[str] = []

                async def reply(msg: str) -> None:
                    replies.append(msg)

                await plugin.on_text_message(
                    TextMessageContext(area="a", channel="c", sender_id="u1", sender_name="Bob", text="@bot 你好", is_mention_bot=True, reply=reply)
                )
                await asyncio.sleep(0.05)
                self.assertEqual(len(replies), 1)
                self.assertIn("暂时不可用", replies[0])
            finally:
                await plugin.stop()

    async def test_ai_voice_actions_execute_real_system_ops_without_leaking_tags(self) -> None:
        class _ScriptedLlm(BaseLlmClient):
            def __init__(self, replies: list[str]) -> None:
                self._replies = list(replies)
                self.calls: list[list[dict[str, str]]] = []

            async def chat(self, messages: list[dict[str, str]]) -> str:
                self.calls.append(messages)
                return self._replies.pop(0) if self._replies else "好的。"

        class _ActionRuntime(_FakeRuntime):
            def __init__(self) -> None:
                super().__init__(in_voice=True)
                self.executed: list[tuple[str, dict[str, Any], BotActionContext]] = []

            async def execute_action(
                self,
                action: str,
                params: dict[str, Any],
                ctx: BotActionContext,
            ) -> BotActionResult:
                self.executed.append((action, params, ctx))
                if action == "music_volume":
                    return BotActionResult(ok=True, message=f"音量已调为 {params.get('volume')}%")
                if action == "apex_stats":
                    return BotActionResult(
                        ok=True,
                        message="DemoPlayer 铂金二 12345 RP",
                        spoken_summary="查到了，DemoPlayer目前是铂金二，12345分。",
                        card_sent=True,
                        needs_followup_reply=True,
                    )
                if action == "music_play":
                    return BotActionResult(ok=False, message="❌ 未找到这首歌")
                return BotActionResult(ok=False, message="unknown")

        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "ai_settings.json"
            cfg = AppConfig.from_dict(
                {
                    "ai": {
                        "enabled": True,
                        "voice_enabled": True,
                        "user_cooldown_seconds": 0.0,
                        "settings_file": str(settings_path),
                        "search": {"enabled": False},
                        "tts": {"enabled": True},
                    }
                }
            )
            llm = _ScriptedLlm(
                [
                    # 1. Fast 1-pass write action: music_volume
                    '[[ACTION:music_volume {"volume": 15}]] 好的，已经帮你把音量调到15%啦。',
                    # 2. Query action (apex_stats) -> triggers grounded 2nd pass
                    "[[ACTION:apex_stats]]",
                    "查到啦，DemoPlayer现在是铂金二，12345分，打得不错哦。",
                    # 3. Failed action (music_play) -> must NOT lie that it succeeded
                    '[[ACTION:music_play {"query": "不存在的歌"}]] 好的，已经在放啦！',
                    "抱歉，没在B站找到这首歌，换个关键词试试吧。",
                    # 4. Self action: switch language to ja -> triggers grounded 2nd pass in NEW language (ja)
                    '[[ACTION:ai_set_language {"language": "ja"}]] 好的，这就换成日语。',
                    "はい、これからは日本語でお話ししますね。",
                ]
            )
            tts = _FakeTts(Path(tmp))
            runtime = _ActionRuntime()
            plugin = AiChatPlugin(cfg, llm_client=llm, tts=tts, settings_store=AiSettingsStore(settings_path))
            await plugin.start(runtime)  # type: ignore[arg-type]
            try:
                # 1. Voice volume control (fast 1-pass, zero tag leaked to TTS, memory stores [[ACTION:...]] not [系统执行结果])
                await plugin.on_voice_transcript(
                    VoiceTranscriptContext(speaker_uid="100001001", raw_transcript="小欧，音量15", area="a1", voice_channel="vc1")
                )
                await asyncio.sleep(0.08)
                self.assertEqual(runtime.executed[0][0], "music_volume")
                self.assertEqual(runtime.executed[0][1], {"volume": 15})
                self.assertEqual(tts.texts[-1], "好的，已经帮你把音量调到15%啦。")
                self.assertNotIn("ACTION", tts.texts[-1])
                mem_last = plugin._memory.last_turn_text("voice:a1:vc1")
                self.assertIn("[[ACTION:music_volume", mem_last)
                self.assertNotIn("[系统执行结果]", mem_last)

                # 2. Voice Apex stats query via AI (sends card + grounded reply)
                await plugin.on_voice_transcript(
                    VoiceTranscriptContext(speaker_uid="100001001", raw_transcript="小欧，帮我看看我多少分", area="a1", voice_channel="vc1")
                )
                await asyncio.sleep(0.08)
                self.assertEqual(runtime.executed[1][0], "apex_stats")
                self.assertEqual(runtime.executed[1][2].speaker_uid, "100001001")
                self.assertIn("铂金二", tts.texts[-1])

                # 3. Failed action overrides hallucinated "already playing" claim
                await plugin.on_voice_transcript(
                    VoiceTranscriptContext(speaker_uid="100001001", raw_transcript="小欧，播放不存在的歌", area="a1", voice_channel="vc1")
                )
                await asyncio.sleep(0.08)
                self.assertEqual(runtime.executed[2][0], "music_play")
                self.assertIn("没在B站找到", tts.texts[-1])

                # 4. Self-control action switches language to Japanese BEFORE synthesizing TTS
                await plugin.on_voice_transcript(
                    VoiceTranscriptContext(speaker_uid="100001001", raw_transcript="小欧，换成日语跟我说话", area="a1", voice_channel="vc1")
                )
                await asyncio.sleep(0.08)
                self.assertEqual(plugin.reply_language, "ja")
                self.assertIn("日本語", tts.texts[-1])
            finally:
                await plugin.stop()


if __name__ == "__main__":
    unittest.main()
