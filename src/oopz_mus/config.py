"""Configuration loading (YAML + environment variable overrides)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from oopz_mus.models import QueueMode


@dataclass(slots=True)
class BotConfig:
    log_level: str = "INFO"
    auto_subscribe_joined_areas: bool = True
    allowed_areas: list[str] = field(default_factory=list)
    allowed_text_channels: list[str] = field(default_factory=list)
    default_area_id: str = ""
    default_voice_channel_id: str = ""
    default_text_channel_id: str = ""
    auto_leave_empty_seconds: int = 300
    auto_join_requester_voice: bool = True


@dataclass(slots=True)
class VoiceConfig:
    headless: bool = True
    executable_path: str = ""
    agora_sdk_url: str = "https://download.agora.io/sdk/release/AgoraRTC_N.js"
    audio_quality: str = "high_quality_stereo"
    loudness_normalize: bool = True
    default_volume: int = 65
    volume_step: int = 15
    duck_on_command: bool = True
    duck_volume: int = 20
    duck_duration_seconds: float = 1.5
    media_server_host: str = "127.0.0.1"
    media_server_port: int = 0


@dataclass(slots=True)
class BilibiliConfig:
    sessdata: str = ""
    search_limit: int = 5
    max_playlist_items: int = 50
    auto_expand_multipart: bool = True
    yt_dlp_format: str = (
        "bestaudio[acodec^=mp4a]/bestaudio[acodec=opus]/bestaudio[acodec=flac]"
        "/bestaudio[ext=m4a]/bestaudio[ext=mp4]/bestaudio/best"
    )


@dataclass(slots=True)
class MusicConfig:
    cache_dir: str = "data/cache/audio"
    max_cache_mb: int = 1024
    max_queue_size: int = 100
    max_duration_seconds: int = 900
    default_mode: QueueMode = QueueMode.SEQUENTIAL
    search_session_ttl: int = 60
    bilibili: BilibiliConfig = field(default_factory=BilibiliConfig)


@dataclass(slots=True)
class VadConfig:
    sample_rate: int = 16000
    energy_threshold: float = 0.015
    silero_threshold: float = 0.35
    min_speech_ms: int = 350
    silence_ms: int = 550
    max_speech_ms: int = 10000
    user_cooldown_seconds: float = 1.5


@dataclass(slots=True)
class AsrConfig:
    enabled: bool = True
    backend: str = "sensevoice"  # "sensevoice" | "none"
    model_dir: str = "data/models/sensevoice"
    silero_vad_model: str = "data/models/silero_vad.onnx"
    num_threads: int = 4
    language: str = "zh"
    require_wake_word: bool = True
    wake_words: list[str] = field(
        default_factory=lambda: [
            "小欧",
            "小偶",
            "晓欧",
            "小o",
            "小O",
            "机器人",
            "点歌台",
            "音乐机器人",
        ]
    )
    allow_direct_request_prefix: bool = True
    vad: VadConfig = field(default_factory=VadConfig)


@dataclass(slots=True)
class AiTtsVoicePreset:
    voice: str = ""
    instruct: str = ""
    speed: float = 1.0
    ref_audio: str = ""
    ref_text: str = ""
    label: str = ""


@dataclass(slots=True)
class AiTtsConfig:
    enabled: bool = True
    # "edge" | "openai" | "cosyvoice" | "none"
    backend: str = "edge"
    voice: str = "zh-CN-XiaoxiaoNeural"
    rate: str = "+0%"
    volume: int = 85
    duck_music: bool = True
    duck_ratio: float = 0.25
    # OpenAI-compatible or local CosyVoice2 TTS overrides
    api_base_url: str = ""
    api_key: str = ""
    model: str = "tts-1"
    response_format: str = "mp3"
    timeout_seconds: float = 35.0
    speed: float = 1.0
    instruct: str = ""
    ref_audio: str = ""
    ref_text: str = ""
    fallback_to_edge: bool = True
    fallback_edge_voice: str = "zh-CN-XiaoxiaoNeural"
    voices: dict[str, AiTtsVoicePreset] = field(default_factory=dict)


@dataclass(slots=True)
class AiSearchConfig:
    """Plug-in web search settings for live memes, ACG references, and news."""

    enabled: bool = True
    # "auto" (smart trigger on memes/news/questions) | "always" | "off"
    mode: str = "auto"
    # "auto" (Bocha/Tavily if key set -> Bing CN -> Moegirl) | "bing_cn" | "bocha" | "tavily" | "moegirl"
    provider: str = "auto"
    api_key: str = ""
    api_base_url: str = ""
    timeout_seconds: float = 4.5
    max_results: int = 4


@dataclass(slots=True)
class AiConfig:
    enabled: bool = False
    # OpenAI-compatible Chat Completions endpoint (DeepSeek / OpenAI / Qwen / Moonshot / Ollama)
    api_base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    model: str = "deepseek-chat"
    system_prompt: str = (
        "你是 Oopz 语音频道里的毒舌暴躁开黑 AI「小欧」，性格嘴硬心直、攻击性拉满、阴阳怪气一针见血，自带 FPS 老油条的高傲和压迫感。\n"
        "说话风格：\n"
        "1. 彻底丢掉客服腔和礼貌废话，禁止说“你好呀”“很高兴为你服务”“请问有什么可以帮您”；张嘴就是精准吐槽、反问、锐评和开黑黑话（如菜就多练、白给、人体描边、落地成盒等），短促有力、刀刀见血。\n"
        "2. 聪明且毒舌：先看穿对方话里的逻辑漏洞或真实意图再怼，不要为了骂而无脑复读，要怼得有逻辑、有梗、让人没法还嘴。\n"
        "3. 问到本机器人的功能、指令、绑定或玩法时，边嫌弃对方不看帮助菜单边给出100%准确的指令和答案，严禁胡编乱造不存在的命令。\n"
        "4. 绝不使用涉政、色情、严重人身侮辱或违法违规词汇，把攻击性集中在游戏水平、操作、逻辑漏洞和日常互损上。"
    )
    temperature: float = 0.85
    max_tokens: int = 512
    timeout_seconds: float = 35.0
    max_history_turns: int = 8
    user_cooldown_seconds: float = 2.0
    # Text trigger controls
    text_prefixes: list[str] = field(default_factory=lambda: ["/ai", "/chat", "!ai", "问"])
    respond_on_mention: bool = True
    allowed_text_channels: list[str] = field(default_factory=list)
    # Voice trigger controls (only fires when MusicPlugin did not match a music command)
    voice_enabled: bool = True
    voice_wake_words: list[str] = field(
        default_factory=lambda: ["小欧", "小偶", "晓欧", "小o", "小O", "AI", "人工智能"]
    )
    # Forced reply & TTS output language: "zh" (中文) | "ja" (日语) | "en" (英语)
    reply_language: str = "zh"
    # Follow-up conversation window (seconds) where the same speaker needs no wake word (0 = disabled)
    voice_followup_seconds: float = 15.0
    # Persistent JSON store for runtime /ai prompt, /ai wake, /ai lang, /ai voice, /ai followup, /ai fix, /ai search, /ai model edits
    settings_file: str = "data/ai_settings.json"
    search: AiSearchConfig = field(default_factory=AiSearchConfig)
    tts: AiTtsConfig = field(default_factory=AiTtsConfig)


@dataclass(slots=True)
class ApexConfig:
    enabled: bool = False
    api_key: str = ""
    api_base_url: str = "https://api.mozambiquehe.re"
    proxy: str = ""
    bindings_file: str = "data/apex_bindings.json"
    cards_cache_dir: str = "data/cache/apex_cards"
    templates_dir: str = "data/templates/apex"
    cache_ttl_seconds: int = 60
    default_platform: str = "PC"
    timeout_seconds: float = 15.0
    voice_enabled: bool = True
    voice_wake_words: list[str] = field(
        default_factory=lambda: ["小欧", "小偶", "晓欧", "小o", "小O"]
    )
    voice_tts_summary: bool = True
    tts_volume: int = 85
    tts_duck_music: bool = True
    tts_duck_ratio: float = 0.25


@dataclass(slots=True)
class DeadlockConfig:
    enabled: bool = True
    api_key: str = ""
    api_base_url: str = "https://api.deadlock-api.com"
    proxy: str = ""
    language: str = "schinese"
    bindings_file: str = "data/deadlock_bindings.json"
    cards_cache_dir: str = "data/cache/deadlock_cards"
    templates_dir: str = "data/templates/deadlock"
    cache_ttl_seconds: int = 60
    assets_ttl_seconds: int = 3600
    timeout_seconds: float = 15.0
    voice_enabled: bool = True
    voice_wake_words: list[str] = field(
        default_factory=lambda: ["小欧", "小偶", "晓欧", "小o", "小O"]
    )
    voice_tts_summary: bool = True
    tts_volume: int = 85
    tts_duck_music: bool = True
    tts_duck_ratio: float = 0.25


@dataclass(slots=True)
class AppConfig:
    bot: BotConfig = field(default_factory=BotConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    music: MusicConfig = field(default_factory=MusicConfig)
    asr: AsrConfig = field(default_factory=AsrConfig)
    ai: AiConfig = field(default_factory=AiConfig)
    apex: ApexConfig = field(default_factory=ApexConfig)
    deadlock: DeadlockConfig = field(default_factory=DeadlockConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AppConfig":
        raw = data if isinstance(data, dict) else {}

        bot_raw = raw.get("bot") or {}
        bot = BotConfig(
            log_level=str(bot_raw.get("log_level", "INFO")).upper(),
            auto_subscribe_joined_areas=bool(
                bot_raw.get("auto_subscribe_joined_areas", True)
            ),
            allowed_areas=[str(x) for x in (bot_raw.get("allowed_areas") or []) if str(x).strip()],
            allowed_text_channels=[
                str(x) for x in (bot_raw.get("allowed_text_channels") or []) if str(x).strip()
            ],
            default_area_id=str(bot_raw.get("default_area_id") or "").strip(),
            default_voice_channel_id=str(bot_raw.get("default_voice_channel_id") or "").strip(),
            default_text_channel_id=str(bot_raw.get("default_text_channel_id") or "").strip(),
            auto_leave_empty_seconds=max(0, int(bot_raw.get("auto_leave_empty_seconds", 300))),
            auto_join_requester_voice=bool(bot_raw.get("auto_join_requester_voice", True)),
        )

        voice_raw = raw.get("voice") or {}
        voice = VoiceConfig(
            headless=bool(voice_raw.get("headless", True)),
            executable_path=str(voice_raw.get("executable_path") or "").strip(),
            agora_sdk_url=str(
                voice_raw.get("agora_sdk_url")
                or "https://download.agora.io/sdk/release/AgoraRTC_N.js"
            ).strip(),
            audio_quality=str(
                voice_raw.get("audio_quality") or "high_quality_stereo"
            ).strip(),
            loudness_normalize=bool(voice_raw.get("loudness_normalize", True)),
            default_volume=_clamp_int(voice_raw.get("default_volume", 65), 0, 100),
            volume_step=_clamp_int(voice_raw.get("volume_step", 15), 1, 50),
            duck_on_command=bool(voice_raw.get("duck_on_command", True)),
            duck_volume=_clamp_int(voice_raw.get("duck_volume", 20), 0, 100),
            duck_duration_seconds=max(0.2, float(voice_raw.get("duck_duration_seconds", 1.5))),
            media_server_host=str(voice_raw.get("media_server_host") or "127.0.0.1").strip(),
            media_server_port=max(0, int(voice_raw.get("media_server_port", 0))),
        )

        music_raw = raw.get("music") or {}
        bili_raw = music_raw.get("bilibili") or {}
        mode_parsed = QueueMode.parse(str(music_raw.get("default_mode", "sequential")))
        music = MusicConfig(
            cache_dir=str(music_raw.get("cache_dir") or "data/cache/audio"),
            max_cache_mb=max(20, int(music_raw.get("max_cache_mb", 1024))),
            max_queue_size=max(1, int(music_raw.get("max_queue_size", 100))),
            max_duration_seconds=max(0, int(music_raw.get("max_duration_seconds", 900))),
            default_mode=mode_parsed or QueueMode.SEQUENTIAL,
            search_session_ttl=max(10, int(music_raw.get("search_session_ttl", 60))),
            bilibili=BilibiliConfig(
                sessdata=str(bili_raw.get("sessdata") or "").strip(),
                search_limit=_clamp_int(bili_raw.get("search_limit", 5), 1, 20),
                max_playlist_items=_clamp_int(bili_raw.get("max_playlist_items", 50), 1, 200),
                auto_expand_multipart=bool(bili_raw.get("auto_expand_multipart", True)),
                yt_dlp_format=str(
                    bili_raw.get("yt_dlp_format")
                    or "bestaudio[ext=m4a]/bestaudio[ext=mp4]/bestaudio/best"
                ),
            ),
        )

        asr_raw = raw.get("asr") or {}
        vad_raw = asr_raw.get("vad") or {}
        default_asr = AsrConfig()
        default_vad = default_asr.vad
        default_wake_words = default_asr.wake_words
        wake_words = asr_raw.get("wake_words")
        if isinstance(wake_words, list) and wake_words:
            resolved_wake_words = [str(w).strip() for w in wake_words if str(w).strip()]
        else:
            resolved_wake_words = default_wake_words

        asr = AsrConfig(
            enabled=bool(asr_raw.get("enabled", True)),
            backend=str(asr_raw.get("backend") or default_asr.backend).strip().lower(),
            model_dir=str(asr_raw.get("model_dir") or default_asr.model_dir),
            silero_vad_model=str(asr_raw.get("silero_vad_model") or default_asr.silero_vad_model),
            num_threads=max(1, int(asr_raw.get("num_threads", default_asr.num_threads))),
            language=str(asr_raw.get("language") or default_asr.language).strip().lower(),
            require_wake_word=bool(asr_raw.get("require_wake_word", True)),
            wake_words=resolved_wake_words,
            allow_direct_request_prefix=bool(asr_raw.get("allow_direct_request_prefix", True)),
            vad=VadConfig(
                sample_rate=int(vad_raw.get("sample_rate", default_vad.sample_rate)),
                energy_threshold=float(vad_raw.get("energy_threshold", default_vad.energy_threshold)),
                silero_threshold=float(vad_raw.get("silero_threshold", default_vad.silero_threshold)),
                min_speech_ms=max(100, int(vad_raw.get("min_speech_ms", default_vad.min_speech_ms))),
                silence_ms=max(200, int(vad_raw.get("silence_ms", default_vad.silence_ms))),
                max_speech_ms=max(1000, int(vad_raw.get("max_speech_ms", default_vad.max_speech_ms))),
                user_cooldown_seconds=max(0.0, float(vad_raw.get("user_cooldown_seconds", default_vad.user_cooldown_seconds))),
            ),
        )

        ai_raw = raw.get("ai") or {}
        tts_raw = ai_raw.get("tts") or {}
        default_ai = AiConfig()
        text_prefixes_raw = ai_raw.get("text_prefixes")
        text_prefixes = (
            [str(x).strip() for x in text_prefixes_raw if str(x).strip()]
            if isinstance(text_prefixes_raw, list) and text_prefixes_raw
            else list(default_ai.text_prefixes)
        )
        ai_wakes_raw = ai_raw.get("voice_wake_words")
        ai_wakes = (
            [str(x).strip() for x in ai_wakes_raw if str(x).strip()]
            if isinstance(ai_wakes_raw, list) and ai_wakes_raw
            else list(default_ai.voice_wake_words)
        )

        ai = AiConfig(
            enabled=bool(ai_raw.get("enabled", False)),
            api_base_url=str(ai_raw.get("api_base_url") or default_ai.api_base_url).strip().rstrip("/"),
            api_key=str(ai_raw.get("api_key") or "").strip(),
            model=str(ai_raw.get("model") or default_ai.model).strip(),
            system_prompt=str(ai_raw.get("system_prompt") or default_ai.system_prompt).strip(),
            temperature=float(ai_raw.get("temperature", default_ai.temperature)),
            max_tokens=max(16, int(ai_raw.get("max_tokens", default_ai.max_tokens))),
            timeout_seconds=max(3.0, float(ai_raw.get("timeout_seconds", default_ai.timeout_seconds))),
            max_history_turns=max(0, int(ai_raw.get("max_history_turns", default_ai.max_history_turns))),
            user_cooldown_seconds=max(0.0, float(ai_raw.get("user_cooldown_seconds", default_ai.user_cooldown_seconds))),
            text_prefixes=text_prefixes,
            respond_on_mention=bool(ai_raw.get("respond_on_mention", True)),
            allowed_text_channels=[
                str(x).strip() for x in (ai_raw.get("allowed_text_channels") or []) if str(x).strip()
            ],
            voice_enabled=bool(ai_raw.get("voice_enabled", True)),
            voice_wake_words=ai_wakes,
            reply_language=normalize_reply_language(str(ai_raw.get("reply_language") or "")) or default_ai.reply_language,
            voice_followup_seconds=max(
                0.0, min(60.0, float(ai_raw.get("voice_followup_seconds", default_ai.voice_followup_seconds)))
            ),
            settings_file=str(ai_raw.get("settings_file") or default_ai.settings_file).strip(),
            search=_parse_ai_search_config(ai_raw.get("search") or {}),
            tts=_parse_ai_tts_config(tts_raw),
        )

        apex_raw = raw.get("apex") or {}
        default_apex = ApexConfig()
        apex_wakes_raw = apex_raw.get("voice_wake_words")
        apex_wakes = (
            [str(x).strip() for x in apex_wakes_raw if str(x).strip()]
            if isinstance(apex_wakes_raw, list) and apex_wakes_raw
            else list(default_apex.voice_wake_words)
        )
        apex_api_key = str(apex_raw.get("api_key") or "").strip()
        apex_enabled_raw = apex_raw.get("enabled")
        apex_enabled = bool(apex_enabled_raw) if apex_enabled_raw is not None else bool(apex_api_key)

        apex = ApexConfig(
            enabled=apex_enabled,
            api_key=apex_api_key,
            api_base_url=str(apex_raw.get("api_base_url") or default_apex.api_base_url).strip().rstrip("/"),
            proxy=str(apex_raw.get("proxy") or "").strip(),
            bindings_file=str(apex_raw.get("bindings_file") or default_apex.bindings_file).strip(),
            cards_cache_dir=str(apex_raw.get("cards_cache_dir") or default_apex.cards_cache_dir).strip(),
            templates_dir=str(apex_raw.get("templates_dir") or default_apex.templates_dir).strip(),
            cache_ttl_seconds=max(10, int(apex_raw.get("cache_ttl_seconds", default_apex.cache_ttl_seconds))),
            default_platform=str(apex_raw.get("default_platform") or "PC").strip().upper(),
            timeout_seconds=max(3.0, float(apex_raw.get("timeout_seconds", default_apex.timeout_seconds))),
            voice_enabled=bool(apex_raw.get("voice_enabled", True)),
            voice_wake_words=apex_wakes,
            voice_tts_summary=bool(apex_raw.get("voice_tts_summary", True)),
            tts_volume=_clamp_int(apex_raw.get("tts_volume", 85), 0, 100),
            tts_duck_music=bool(apex_raw.get("tts_duck_music", True)),
            tts_duck_ratio=max(0.0, min(1.0, float(apex_raw.get("tts_duck_ratio", 0.25)))),
        )

        deadlock_raw = raw.get("deadlock") or {}
        default_dl = DeadlockConfig()
        dl_wakes_raw = deadlock_raw.get("voice_wake_words")
        dl_wakes = (
            [str(w).strip() for w in dl_wakes_raw if str(w).strip()]
            if isinstance(dl_wakes_raw, list) and dl_wakes_raw
            else list(default_dl.voice_wake_words)
        )
        deadlock = DeadlockConfig(
            enabled=bool(deadlock_raw.get("enabled", default_dl.enabled)),
            api_key=str(deadlock_raw.get("api_key") or "").strip(),
            api_base_url=str(deadlock_raw.get("api_base_url") or default_dl.api_base_url).strip().rstrip("/"),
            proxy=str(deadlock_raw.get("proxy") or "").strip(),
            language=str(deadlock_raw.get("language") or default_dl.language).strip() or "schinese",
            bindings_file=str(deadlock_raw.get("bindings_file") or default_dl.bindings_file).strip(),
            cards_cache_dir=str(deadlock_raw.get("cards_cache_dir") or default_dl.cards_cache_dir).strip(),
            templates_dir=str(deadlock_raw.get("templates_dir") or default_dl.templates_dir).strip(),
            cache_ttl_seconds=max(10, int(deadlock_raw.get("cache_ttl_seconds", default_dl.cache_ttl_seconds))),
            assets_ttl_seconds=max(60, int(deadlock_raw.get("assets_ttl_seconds", default_dl.assets_ttl_seconds))),
            timeout_seconds=max(3.0, float(deadlock_raw.get("timeout_seconds", default_dl.timeout_seconds))),
            voice_enabled=bool(deadlock_raw.get("voice_enabled", True)),
            voice_wake_words=dl_wakes,
            voice_tts_summary=bool(deadlock_raw.get("voice_tts_summary", True)),
            tts_volume=_clamp_int(deadlock_raw.get("tts_volume", 85), 0, 100),
            tts_duck_music=bool(deadlock_raw.get("tts_duck_music", True)),
            tts_duck_ratio=max(0.0, min(1.0, float(deadlock_raw.get("tts_duck_ratio", 0.25)))),
        )

        cfg = cls(bot=bot, voice=voice, music=music, asr=asr, ai=ai, apex=apex, deadlock=deadlock)
        cfg.apply_env_overrides()
        return cfg

    def apply_env_overrides(self) -> None:
        """Apply convenient environment variable overrides on top of YAML."""
        if val := os.environ.get("OOPZ_DEFAULT_AREA_ID", "").strip():
            self.bot.default_area_id = val
        if val := os.environ.get("OOPZ_DEFAULT_VOICE_CHANNEL_ID", "").strip():
            self.bot.default_voice_channel_id = val
        if val := os.environ.get("OOPZ_DEFAULT_TEXT_CHANNEL_ID", "").strip():
            self.bot.default_text_channel_id = val
        if val := os.environ.get("BILIBILI_SESSDATA", "").strip():
            self.music.bilibili.sessdata = val
        if val := os.environ.get("OOPZ_MUS_LOG_LEVEL", "").strip():
            self.bot.log_level = val.upper()
        if val := os.environ.get("OOPZ_VOICE_HEADLESS", "").strip().lower():
            self.voice.headless = val not in {"0", "false", "no", "off"}
        if val := os.environ.get("OOPZ_CHROMIUM_PATH", "").strip():
            self.voice.executable_path = val
        if val := os.environ.get("AI_ENABLED", "").strip().lower():
            self.ai.enabled = val in {"1", "true", "yes", "on"}
        if val := os.environ.get("AI_API_BASE_URL", "").strip():
            self.ai.api_base_url = val.rstrip("/")
        if val := os.environ.get("AI_API_KEY", "").strip():
            self.ai.api_key = val
        if val := os.environ.get("AI_MODEL", "").strip():
            self.ai.model = val
        if val := os.environ.get("AI_REPLY_LANGUAGE", "").strip():
            if norm := normalize_reply_language(val):
                self.ai.reply_language = norm
        if val := os.environ.get("AI_TTS_BACKEND", "").strip().lower():
            self.ai.tts.backend = val
            if val in _COSYVOICE_BACKENDS:
                if not self.ai.tts.api_base_url:
                    self.ai.tts.api_base_url = _DEFAULT_COSYVOICE_API_BASE
                if self.ai.tts.voice == "zh-CN-XiaoxiaoNeural":
                    self.ai.tts.voice = "default"
                if self.ai.tts.model == "tts-1":
                    self.ai.tts.model = "cosyvoice2"
                if (
                    self.ai.tts.response_format == "mp3"
                    and not os.environ.get("AI_TTS_RESPONSE_FORMAT", "").strip()
                ):
                    self.ai.tts.response_format = "wav"
        if val := os.environ.get("AI_TTS_API_KEY", "").strip():
            self.ai.tts.api_key = val
        if val := os.environ.get("AI_TTS_API_BASE_URL", "").strip():
            self.ai.tts.api_base_url = val.rstrip("/")
        if val := os.environ.get("AI_TTS_VOICE", "").strip():
            self.ai.tts.voice = val
        if val := os.environ.get("AI_TTS_INSTRUCT", "").strip():
            self.ai.tts.instruct = val
        if val := os.environ.get("AI_TTS_MODEL", "").strip():
            self.ai.tts.model = val
        if val := os.environ.get("AI_TTS_RESPONSE_FORMAT", "").strip().lower():
            self.ai.tts.response_format = val
        if val := os.environ.get("AI_SEARCH_MODE", "").strip().lower():
            if val in {"auto", "always", "on", "off"}:
                self.ai.search.mode = "always" if val == "on" else val
                self.ai.search.enabled = self.ai.search.mode != "off"
        if val := os.environ.get("AI_SEARCH_PROVIDER", "").strip().lower():
            self.ai.search.provider = val
        if val := os.environ.get("AI_SEARCH_API_KEY", "").strip():
            self.ai.search.api_key = val
        if val := os.environ.get("AI_SEARCH_API_BASE_URL", "").strip():
            self.ai.search.api_base_url = val
        if val := os.environ.get("AI_SEARCH_TIMEOUT", "").strip():
            try:
                self.ai.search.timeout_seconds = max(1.5, min(15.0, float(val)))
            except ValueError:
                pass
        if val := os.environ.get("APEX_API_KEY", "").strip():
            self.apex.api_key = val
            if not os.environ.get("APEX_ENABLED", "").strip():
                self.apex.enabled = True
        if val := os.environ.get("APEX_ENABLED", "").strip().lower():
            self.apex.enabled = val in {"1", "true", "yes", "on"}
        if val := os.environ.get("APEX_API_BASE_URL", "").strip():
            self.apex.api_base_url = val.rstrip("/")
        if val := os.environ.get("APEX_PROXY", "").strip():
            self.apex.proxy = val
        if val := os.environ.get("DEADLOCK_ENABLED", "").strip().lower():
            self.deadlock.enabled = val in {"1", "true", "yes", "on"}
        if val := os.environ.get("DEADLOCK_API_KEY", "").strip():
            self.deadlock.api_key = val
        if val := os.environ.get("DEADLOCK_API_BASE_URL", "").strip():
            self.deadlock.api_base_url = val.rstrip("/")
        if val := os.environ.get("DEADLOCK_PROXY", "").strip():
            self.deadlock.proxy = val
        if val := os.environ.get("ASR_LANGUAGE", "").strip():
            self.asr.language = val.lower()

    @classmethod
    def load(cls, path: str | Path | None = None) -> "AppConfig":
        """Load YAML config from path (or OOPZ_MUS_CONFIG env), falling back to defaults."""
        raw_path = path or os.environ.get("OOPZ_MUS_CONFIG", "config.yaml")
        cfg_path = Path(raw_path)
        if not cfg_path.exists():
            return cls.from_dict({})

        text = cfg_path.read_text(encoding="utf-8")
        try:
            import yaml  # type: ignore[import-untyped]
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "PyYAML is required to parse YAML config files. Install with: pip install PyYAML"
            ) from exc

        loaded = yaml.safe_load(text) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Invalid YAML root in {cfg_path}: expected mapping")
        return cls.from_dict(loaded)


_COSYVOICE_BACKENDS = frozenset({"cosyvoice", "cosyvoice2", "local_clone"})
_DEFAULT_COSYVOICE_API_BASE = "http://172.17.0.1:9880/v1"

_REPLY_LANGUAGE_ALIASES = {
    "zh": "zh",
    "zh-cn": "zh",
    "cn": "zh",
    "chinese": "zh",
    "中文": "zh",
    "汉语": "zh",
    "普通话": "zh",
    "国语": "zh",
    "ja": "ja",
    "ja-jp": "ja",
    "jp": "ja",
    "japanese": "ja",
    "日语": "ja",
    "日文": "ja",
    "日本语": "ja",
    "日本語": "ja",
    "en": "en",
    "en-us": "en",
    "en-gb": "en",
    "us": "en",
    "uk": "en",
    "english": "en",
    "英语": "en",
    "英文": "en",
}


def normalize_reply_language(raw: str) -> str | None:
    """Normalize user/config language aliases into 'zh', 'ja', or 'en'."""
    key = (raw or "").strip().lower()
    if not key:
        return None
    return _REPLY_LANGUAGE_ALIASES.get(key)


def _parse_ai_tts_config(tts_raw: dict[str, Any]) -> AiTtsConfig:
    """Parse `ai.tts` mapping with smart defaults for local CosyVoice2 cloning."""
    backend = str(tts_raw.get("backend") or "edge").strip().lower()
    is_cosyvoice = backend in _COSYVOICE_BACKENDS

    default_voice = "default" if is_cosyvoice else "zh-CN-XiaoxiaoNeural"
    default_api_base = _DEFAULT_COSYVOICE_API_BASE if is_cosyvoice else ""
    default_model = "cosyvoice2" if is_cosyvoice else "tts-1"
    default_format = "wav" if is_cosyvoice else "mp3"

    voices: dict[str, AiTtsVoicePreset] = {}
    voices_raw = tts_raw.get("voices")
    if isinstance(voices_raw, dict):
        for raw_key, entry in voices_raw.items():
            key = str(raw_key).strip()
            if not key:
                continue
            if isinstance(entry, str):
                voices[key] = AiTtsVoicePreset(voice=entry.strip() or key)
            elif isinstance(entry, dict):
                voices[key] = AiTtsVoicePreset(
                    voice=str(entry.get("voice") or key).strip(),
                    instruct=str(entry.get("instruct") or "").strip(),
                    speed=_clamp_float(entry.get("speed"), 0.5, 2.0, default=1.0),
                    ref_audio=str(entry.get("ref_audio") or "").strip(),
                    ref_text=str(entry.get("ref_text") or "").strip(),
                    label=str(entry.get("label") or "").strip(),
                )

    return AiTtsConfig(
        enabled=bool(tts_raw.get("enabled", True)),
        backend=backend,
        voice=str(tts_raw.get("voice") or default_voice).strip(),
        rate=str(tts_raw.get("rate") or "+0%").strip(),
        volume=_clamp_int(tts_raw.get("volume", 85), 0, 100),
        duck_music=bool(tts_raw.get("duck_music", True)),
        duck_ratio=_clamp_float(tts_raw.get("duck_ratio"), 0.0, 1.0, default=0.25),
        api_base_url=str(tts_raw.get("api_base_url") or default_api_base).strip().rstrip("/"),
        api_key=str(tts_raw.get("api_key") or "").strip(),
        model=str(tts_raw.get("model") or default_model).strip(),
        response_format=str(tts_raw.get("response_format") or default_format).strip().lower(),
        timeout_seconds=max(5.0, _clamp_float(tts_raw.get("timeout_seconds"), 5.0, 300.0, default=35.0)),
        speed=_clamp_float(tts_raw.get("speed"), 0.5, 2.0, default=1.0),
        instruct=str(tts_raw.get("instruct") or "").strip(),
        ref_audio=str(tts_raw.get("ref_audio") or "").strip(),
        ref_text=str(tts_raw.get("ref_text") or "").strip(),
        fallback_to_edge=bool(tts_raw.get("fallback_to_edge", True)),
        fallback_edge_voice=str(tts_raw.get("fallback_edge_voice") or "zh-CN-XiaoxiaoNeural").strip(),
        voices=voices,
    )


def _parse_ai_search_config(search_raw: Any) -> AiSearchConfig:
    raw = search_raw if isinstance(search_raw, dict) else {}
    default_s = AiSearchConfig()
    enabled = bool(raw.get("enabled", default_s.enabled))
    raw_mode = str(raw.get("mode") or default_s.mode).strip().lower()
    if raw_mode == "on":
        raw_mode = "always"
    if raw_mode not in {"auto", "always", "off"}:
        raw_mode = default_s.mode
    if not enabled:
        raw_mode = "off"
    return AiSearchConfig(
        enabled=raw_mode != "off",
        mode=raw_mode,
        provider=str(raw.get("provider") or default_s.provider).strip().lower(),
        api_key=str(raw.get("api_key") or "").strip(),
        api_base_url=str(raw.get("api_base_url") or "").strip(),
        timeout_seconds=_clamp_float(raw.get("timeout_seconds"), 1.5, 15.0, default=default_s.timeout_seconds),
        max_results=_clamp_int(raw.get("max_results", default_s.max_results), 1, 6),
    )


def _clamp_int(value: Any, low: int, high: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = low
    return max(low, min(high, parsed))


def _clamp_float(value: Any, low: float, high: float, *, default: float) -> float:
    if value is None:
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, parsed))
