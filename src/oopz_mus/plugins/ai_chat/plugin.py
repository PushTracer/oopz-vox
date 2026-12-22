"""Isolated AI Chat & Voice TTS Plugin (priority=50).

Strictly separated from MusicPlugin:
- Runs only after MusicPlugin declines an event (priority 50 > 10).
- All LLM & TTS calls run inside bounded timeouts & isolated async locks/tasks so slow
  or failing AI APIs can never block music controls or Oopz heartbeats.
- TTS plays on the dedicated speech bus (`runtime.speak_file`), gently ducking music
  without stopping or restarting the active song.
- Supports cloud/chat runtime editing of persona prompt (`/ai prompt`), voice wake
  words (`/ai wake`), forced reply & speech language (`/ai lang zh|ja|en`), and
  cloned voices (`/ai voice`), persisted to `data/ai_settings.json`.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
import re
import time
from typing import Any

from oopz_mus.asr.fuzzy import HAS_PYPINYIN, apply_asr_corrections, extract_after_wake_word
from oopz_mus.config import AppConfig, normalize_reply_language
from oopz_mus.core.plugin import (
    BotActionContext,
    BotActionResult,
    BotPlugin,
    BotRuntime,
    TextMessageContext,
    VoiceTranscriptContext,
)
from oopz_mus.parser.voice_parser import clean_asr_text
from oopz_mus.plugins.ai_chat.llm import BaseLlmClient, ConversationMemory, OpenAiCompatLlmClient
from oopz_mus.plugins.ai_chat.search import (
    WebSearcher,
    format_search_context,
    normalize_search_mode,
    should_trigger_web_search,
)
from oopz_mus.plugins.ai_chat.store import AiSettingsStore
from oopz_mus.plugins.ai_chat.tts import BaseTtsSynthesizer, create_tts_synthesizer

logger = logging.getLogger(__name__)
_CST = timezone(timedelta(hours=8))

_VOICE_INTERRUPT_PHRASES = (
    "别说了",
    "闭嘴",
    "停嘴",
    "不要说了",
    "安静",
    "住口",
    "黙って",
    "やめて",
    "止まって",
    "静かに",
    "shutup",
    "bequiet",
    "stoptalking",
)

_WAKE_SPLIT_RE = re.compile(r"[\s,，、|;/；]+")

_LANGUAGE_LABELS = {
    "zh": "中文 (zh)",
    "ja": "日语 (ja)",
    "en": "英语 (en)",
}

_SYSTEM_KNOWLEDGE_SUMMARY = """【本机器人（oopz-mus）核心系统知识】
• 底层架构：基于无头 Chromium + 声网 Agora RTC 双总线混音；放歌音轨与 AI 语音音轨完全独立，AI 说话时会自动短暂压低背景音乐但绝不打断放歌；搭载本地离线 SenseVoice 语音识别（ASR），支持本地 GPU CosyVoice2 音色克隆与 Edge-TTS 自动兜底。
• AI 云端热管理：支持在 Oopz 频道直接用 `/ai prompt` 修改人格提示词、`/ai wake` 修改语音激活词、`/ai lang <zh|ja|en>` 切换中/日/英强制回复与语音播报语言、`/ai voice <list|音色名>` 热切换克隆音色（全部持久化保存在 `data/ai_settings.json`）。
• 音乐点歌（B站音源）：支持关键词搜歌、BV/AV 号、b23.tv 短链，支持多 P 视频、合集（Season）与公开收藏夹通过 `/playlist <链接>` 整单导入；支持 `/search` 回复数字 1~5 选歌、`/seek <分:秒|+30|-15>` 空降快进、`/vol <0-100>`、`/mode <顺序/单曲/列表/随机>`、`/skip`、`/clear`。
• Apex Legends 战绩档案：数据来自 Apex Legends Status（国内直连）；使用本地 Chromium 渲染 2× 高清暗黑电竞卡片，内置 39 枚游戏原版高清 PNG 徽章（骷髅海、4K 双锤、刺客四把刀、猎杀者、10·10·10 等）；默认采用东八区（UTC+8）时间；支持外部 HTML 模板热加载（修改 `data/templates/apex/*.html` 保存即生效）。
• Apex 重名账号如何精准绑定：上 `https://apexlegendsstatus.com/` 搜索自己（重名时点击页面 `deep search` 通过等级/段位分辨），点开个人页后点击玩家名上方的 `PC`（或对应平台）按钮，地址栏链接 `.../profile/uid/PC/<一串数字>` 末尾数字即 EA 数字 UID；发送 `/apex bind uid:<数字>` 完成绑定。UID 仅保存在服务器本地 `data/apex_bindings.json` 用于查号，绝对不会渲染在战绩图上。
• 语音与打断：语音频道可直接唤醒说点歌、查战绩/地图/猎杀线或与 AI 聊天；喊「别说了 / 闭嘴」或文字发 `/ai stop` 只会停掉 AI 说话，不影响放歌。
• Deadlock（死锁）战绩卡片：免 API Key 直连 `api.deadlock-api.com`，支持 `/dl bind <Steam好友码|SteamID64|Steam昵称>` 绑定、`/dl search <昵称>` 查重名 ID、`/dl` 或 `死锁战绩` 生成高清战绩档案卡（段位、总胜率、KDA、分均魂数、常用英雄与近 8 场明细）、`/dl meta` 或 `死锁英雄榜` 生成近 14 天全服英雄胜率榜卡片（模板热加载目录 `data/templates/deadlock/`）。
• AI 系统操作权限：AI 已被授权通过内置动作协议直接真实控制音乐（点歌/插播/切歌/暂停/继续/停止/调音量/切换循环模式/快进后退/查当前播放与队列）、查询并发送 Apex 战绩/地图/猎杀线高清卡片、查询并发送 Deadlock 死锁战绩/英雄胜率榜高清卡片、进退语音频道以及调整自身语言/音色/联网/追问设置。"""


_BOT_KNOWLEDGE_KEYWORDS = (
    "指令",
    "命令",
    "帮助",
    "怎么用",
    "用法",
    "功能",
    "点歌",
    "放歌",
    "切歌",
    "歌单",
    "音量",
    "进房",
    "退房",
    "apex",
    "死锁",
    "deadlock",
    "/dl",
    "英雄榜",
    "胜率榜",
    "战绩",
    "猎杀",
    "地图轮换",
    "绑定",
    "uid",
    "音色",
    "克隆",
    "唤醒",
    "激活词",
    "提示词",
    "人设",
    "人格",
    "切换语言",
    "机器人",
    "报错",
    "配置",
    "/ai",
    "/play",
    "/apex",
    "help",
    "command",
    "コマンド",
    "ヘルプ",
    "使い方",
)

_STRONG_END_CHARS = frozenset("。！？!?\n")
_SOFT_CLAUSE_CHARS = frozenset("，,、；;：:")

_BOT_ACTION_KEYWORDS = (
    # Music controls (Chinese + English + common ASR homophones)
    "点歌",
    "放歌",
    "放一首",
    "放首",
    "来一首",
    "来首",
    "挑一首",
    "换一首",
    "换首",
    "播放",
    "开始播",
    "开始放",
    "插播",
    "切歌",
    "切掉",
    "下一首",
    "跳过",
    "跳掉",
    "删掉",
    "删除",
    "移除",
    "杀除",
    "暂停",
    "继续",
    "恢复",
    "停止播",
    "停歌",
    "把歌",
    "这首",
    "那首",
    "音乐",
    "音量",
    "大声",
    "小声",
    "调大",
    "调小",
    "调低",
    "调高",
    "声音",
    "静音",
    "快进",
    "后退",
    "跳转",
    "空降",
    "单曲循环",
    "列表循环",
    "随机播放",
    "顺序播放",
    "播放模式",
    "歌单",
    "队列",
    "清空队列",
    "什么歌",
    "skip",
    "pause",
    "resume",
    "volume",
    "/play",
    "/skip",
    "/vol",
    # Apex & Deadlock stats / map / predator / hero meta (including common ASR homophones)
    "战绩",
    "战记",
    "战机",
    "段位",
    "多少分",
    "什么图",
    "哪张图",
    "查图",
    "地图",
    "猎杀",
    "顶猎",
    "apex",
    "派克斯",
    "死锁",
    "思索",
    "死所",
    "死索",
    "deadlock",
    "英雄榜",
    "胜率榜",
    "强势英雄",
    "什么英雄厉害",
    "英雄胜率",
    # Voice room & AI settings
    "进房",
    "退房",
    "退出语音",
    "离开语音",
    "说日语",
    "用日语",
    "换日语",
    "换成日语",
    "改成日语",
    "切日语",
    "切回日语",
    "日语说",
    "说中文",
    "用中文",
    "换中文",
    "换成中文",
    "改成中文",
    "切中文",
    "切回中文",
    "中文说",
    "说英语",
    "说英文",
    "用英语",
    "用英文",
    "换英语",
    "换成英语",
    "换成英文",
    "改成英语",
    "切英语",
    "切回英语",
    "切换语言",
    "换语言",
    "改语言",
    "音色",
    "换声音",
    "换个声音",
    "换成声音",
    "roxy",
    "联网",
    "追问",
    "免唤醒",
    "清空记忆",
    "忘掉",
)

_FOLLOWUP_ACTION_CONFIRM_KEYWORDS = (
    "放吧",
    "播吧",
    "切吧",
    "查吧",
    "调吧",
    "换吧",
    "改吧",
    "没错",
    "就是她",
    "就是他",
    "就是它",
    "对对对",
    "再小一点",
    "再大一点",
    "再低一点",
    "再高一点",
    "再来一首",
    "换一个",
    "再查一次",
)

_EXPLICIT_WEB_SEARCH_HINTS = (
    "联网",
    "搜一下",
    "搜一搜",
    "搜索",
    "百度",
    "谷歌",
    "什么梗",
    "啥梗",
    "热梗",
    "什么意思",
    "啥意思",
    "新闻",
    "热搜",
)

_ACTION_TAG_RE = re.compile(
    r"\[{1,2}\s*ACTION\s*[:：]\s*([a-zA-Z0-9_]+)(?:\s+(\{.*?\}))?\s*\]{1,2}",
    flags=re.IGNORECASE | re.DOTALL,
)

_BOT_ACTION_PROTOCOL_PROMPT = """【系统操作权限（真实执行协议）】
你拥有直接操作本机器人系统的真实权限。需要执行系统操作时，**必须**在回复最开头输出动作标签：`[[ACTION:动作名 {"参数":"值"}]]`（无参数写 `[[ACTION:动作名]]`），系统会自动真实执行，并在播报前剥离标签。
示例：
• 用户说“切歌/skip” → `[[ACTION:music_skip]] 好的，这就切到下一首。`
• 用户说“继续播放” → `[[ACTION:music_resume]] 好的，继续放歌啦。`
• 用户说“音量15” → `[[ACTION:music_volume {"volume":15}]] 已经把音量调到15%了。`
执行铁律：
1. 严禁口头假装已改音量/放歌/切歌/恢复播放/查战绩，也严禁自己编造“[系统执行结果]”字样！必须输出 `[[ACTION:...]]` 标签才会真正生效。
2. 语音点歌若遇到明显 ASR 谐音错字（如“他的斯威福特”→“泰勒斯威夫特”），请直接把纠正后的正确歌名/歌手填入 `query`。
3. 调用查询类动作（`apex_stats`/`apex_map`/`apex_predator`/`deadlock_stats`/`deadlock_meta`/`music_now_playing`/`music_queue`/`ai_list_voices`）时，只输出动作标签本身，严禁提前编造数据，系统查到真实结果后会交给你口播。
可用动作清单：
• 音乐：`music_play {"query":"歌名/链接"}`、`music_play_next {"query":"歌名"}`、`music_skip`、`music_pause`、`music_resume`、`music_stop`、`music_remove {"title":"歌名"}` 或 `{"index":1}`、`music_volume {"volume":0~100}` 或 `{"delta":-15}`、`music_mode {"mode":"sequential|loop_one|loop_all|shuffle"}`、`music_seek {"position":"+30|-15|2:30"}`、`music_clear`、`music_now_playing`、`music_queue`
• Apex（自动发高清卡片到频道）：`apex_stats`（查当前说话人已绑定战绩，或传 `{"player":"EA名"}`）、`apex_map`、`apex_predator`
• Deadlock 死锁（自动发高清卡片到频道）：`deadlock_stats`（查当前说话人已绑定死锁战绩，或传 `{"player":"Steam名或ID"}`）、`deadlock_meta`（查近14天全服英雄胜率榜）
• 房间与自身设置：`voice_join`、`voice_leave`、`ai_set_language {"language":"zh|ja|en"}`、`ai_set_voice {"voice":"音色名"}`、`ai_list_voices`、`ai_set_search_mode {"mode":"auto|always|off"}`、`ai_set_followup {"seconds":15}`（0=关）、`ai_clear_memory`"""


def needs_bot_knowledge(user_prompt: str) -> bool:
    """Return True only when the user appears to ask about bot commands, features, or setup."""
    low = (user_prompt or "").strip().lower()
    if not low:
        return False
    return any(kw in low for kw in _BOT_KNOWLEDGE_KEYWORDS)


def needs_bot_actions(user_prompt: str, *, recent_context: str = "") -> bool:
    """Return True when the prompt (or a follow-up confirmation) asks to operate bot features."""
    low = (user_prompt or "").strip().lower()
    if not low:
        return False
    if any(kw in low for kw in _BOT_ACTION_KEYWORDS):
        return True
    if recent_context:
        rec_low = recent_context.lower()
        if any(kw in rec_low for kw in _BOT_ACTION_KEYWORDS) and any(
            c in low for c in _FOLLOWUP_ACTION_CONFIRM_KEYWORDS
        ):
            return True
    return False


def _should_skip_web_search_for_bot_action(user_prompt: str, *, enable_actions: bool) -> bool:
    """Avoid wasting ~0.5-1.5s on Bing CN when the user is clearly issuing a local bot action."""
    if not enable_actions:
        return False
    low = (user_prompt or "").strip().lower()
    if any(hint in low for hint in _EXPLICIT_WEB_SEARCH_HINTS):
        return False
    return True


def parse_action_directives(raw_text: str) -> tuple[list[tuple[str, dict[str, Any]]], str]:
    """Extract `[[ACTION:name {...}]]` directives and return `(actions, cleaned_spoken_text)`."""
    if not raw_text:
        return [], ""

    directives: list[tuple[str, dict[str, Any]]] = []

    def _collect(match: re.Match[str]) -> str:
        name = (match.group(1) or "").strip().lower()
        raw_json = (match.group(2) or "").strip()
        params: dict[str, Any] = {}
        if raw_json:
            normalized_json = (
                raw_json.replace("“", '"')
                .replace("”", '"')
                .replace("‘", "'")
                .replace("’", "'")
            )
            try:
                parsed = json.loads(normalized_json)
                if isinstance(parsed, dict):
                    params = parsed
            except json.JSONDecodeError:
                # Best-effort fallback for single-quoted pseudo-JSON
                try:
                    parsed = json.loads(normalized_json.replace("'", '"'))
                    if isinstance(parsed, dict):
                        params = parsed
                except json.JSONDecodeError:
                    logger.debug("Ignored unparseable action JSON params: %r", raw_json)
        if name:
            directives.append((name, params))
        return " "

    cleaned = _ACTION_TAG_RE.sub(_collect, raw_text)
    # Strip any residual malformed [[ACTION:...]] fragments or hallucinated [系统执行结果] blocks
    cleaned = re.sub(r"\[{1,2}\s*ACTION\b[^\]]*\]{1,2}", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n*\[\s*系统执行结果\s*\][\s\S]*$", "", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return directives, cleaned


class SentenceStreamBuffer:
    """Incremental multilingual (ZH/JA/EN) sentence splitter for non-PCM streaming TTS."""

    def __init__(
        self,
        *,
        min_first_chars: int = 8,
        first_clause_chars: int = 14,
        split_first_comma: bool = False,
        min_next_chars: int = 16,
        max_chunk_chars: int = 80,
    ) -> None:
        self.min_first_chars = max(1, int(min_first_chars))
        self.first_clause_chars = max(self.min_first_chars, int(first_clause_chars))
        self.split_first_comma = bool(split_first_comma)
        self.min_next_chars = max(1, int(min_next_chars))
        self.max_chunk_chars = max(20, int(max_chunk_chars))
        self._buf = ""
        self._emitted_count = 0

    def push(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        out: list[str] = []
        while True:
            cut = self._find_split_index()
            if cut is None:
                break
            chunk = self._buf[:cut].strip()
            self._buf = self._buf[cut:].lstrip()
            if chunk:
                out.append(chunk)
                self._emitted_count += 1
        return out

    def flush(self) -> list[str]:
        rem = self._buf.strip()
        self._buf = ""
        if not rem:
            return []
        self._emitted_count += 1
        return [rem]

    def _find_split_index(self) -> int | None:
        buf = self._buf
        n = len(buf)
        if n == 0:
            return None

        is_first = self._emitted_count == 0
        min_chars = self.min_first_chars if is_first else self.min_next_chars

        # 1. Strong sentence boundary (。！？!?\n or English `. ` not inside numbers like 3.5)
        for i, ch in enumerate(buf):
            if ch in _STRONG_END_CHARS:
                if i + 1 >= min_chars:
                    return i + 1
            elif ch == "." and i + 1 < n and buf[i + 1].isspace():
                prev_ch = buf[i - 1] if i > 0 else ""
                if not prev_ch.isdigit() and i + 1 >= min_chars:
                    return i + 1

        # 2. Optional eager first-clause split on comma/semicolon (disabled by default to preserve prosody)
        if self.split_first_comma and is_first and n >= self.first_clause_chars:
            for i in range(self.first_clause_chars - 1, n):
                if buf[i] in _SOFT_CLAUSE_CHARS:
                    return i + 1

        # 3. Safety cap if LLM emits a long unpunctuated run
        if n >= self.max_chunk_chars:
            for i in range(self.max_chunk_chars - 1, max(min_chars - 1, 0), -1):
                if buf[i] in _SOFT_CLAUSE_CHARS or buf[i].isspace():
                    return i + 1
            return self.max_chunk_chars

        return None


_CORRECTION_PAIR_SEP_RE = re.compile(r"(?:->|=>|→|=|＝)")


def parse_correction_pairs(raw: str) -> list[tuple[str, str]]:
    """Parse ASR correction rules like `洛奇西=洛琪希 魔发都市->魔法都市` or `魔发都市 魔法都市`."""
    text = (raw or "").strip()
    if not text:
        return []
    pairs: list[tuple[str, str]] = []
    # Split on whitespace / commas / semicolons when using explicit separator tokens
    if _CORRECTION_PAIR_SEP_RE.search(text):
        for token in re.split(r"[\s,，;；]+", text):
            token = token.strip()
            if not token:
                continue
            parts = _CORRECTION_PAIR_SEP_RE.split(token, maxsplit=1)
            if len(parts) == 2:
                wrong, right = parts[0].strip(), parts[1].strip()
                if wrong and right:
                    pairs.append((wrong, right))
        return pairs

    # Fallback: single pair separated by whitespace (`wrong right`)
    parts = text.split(None, 1)
    if len(parts) == 2 and parts[0].strip() and parts[1].strip():
        pairs.append((parts[0].strip(), parts[1].strip()))
    return pairs


def parse_wake_words_arg(raw: str) -> list[str]:
    """Parse space/comma/pipe separated wake words while deduplicating case-insensitively."""
    seen: set[str] = set()
    result: list[str] = []
    for part in _WAKE_SPLIT_RE.split((raw or "").strip()):
        token = part.strip().strip("\"'“”‘’「」")
        if not token:
            continue
        low = token.lower()
        if low in seen:
            continue
        seen.add(low)
        result.append(token)
    return result


def _sort_wake_words(words: list[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for w in words:
        token = w.strip()
        if not token:
            continue
        low = token.lower()
        if low in seen:
            continue
        seen.add(low)
        cleaned.append(token)
    return sorted(cleaned, key=len, reverse=True)


class AiChatPlugin(BotPlugin):
    """Independent text + voice AI conversation plugin with runtime cloud settings."""

    name = "ai_chat"
    priority = 50

    def __init__(
        self,
        config: AppConfig,
        *,
        llm_client: BaseLlmClient | None = None,
        tts: BaseTtsSynthesizer | None = None,
        settings_store: AiSettingsStore | None = None,
        searcher: WebSearcher | None = None,
    ) -> None:
        self.config = config
        self.ai_cfg = config.ai
        self._default_model = (config.ai.model or "deepseek-chat").strip()
        self.enabled = bool(config.ai.enabled)

        self._runtime: BotRuntime | None = None
        self._store = settings_store or AiSettingsStore(config.ai.settings_file)
        saved = self._store.get()

        if saved.model:
            self.ai_cfg.model = saved.model

        self._llm: BaseLlmClient = llm_client or OpenAiCompatLlmClient(config.ai)
        self._tts: BaseTtsSynthesizer | None = (
            tts if tts is not None else create_tts_synthesizer(config.ai, cache_root=config.music.cache_dir)
        )
        self._searcher: WebSearcher = searcher or WebSearcher(config.ai.search)
        self._search_mode: str = (
            saved.search_mode
            or (config.ai.search.mode if config.ai.search.enabled else "off")
            or "auto"
        )
        self._memory = ConversationMemory(max_turns=config.ai.max_history_turns)
        self._voice_reply_enabled = bool(config.ai.voice_enabled)

        self._system_prompt: str = (saved.system_prompt or config.ai.system_prompt or "").strip()
        self._reply_language: str = (
            saved.reply_language
            or normalize_reply_language(config.ai.reply_language)
            or "zh"
        )
        self._wake_words: list[str] = _sort_wake_words(
            saved.voice_wake_words if saved.voice_wake_words else list(config.ai.voice_wake_words)
        )
        self._text_prefixes = sorted(
            [p.strip() for p in config.ai.text_prefixes if p.strip()],
            key=len,
            reverse=True,
        )

        # Sync persisted language & voice into the active TTS synthesizer on startup.
        if self._tts is not None:
            self._tts.set_language(self._reply_language)
            if saved.active_voice:
                self._tts.set_voice(saved.active_voice)

        self._cooldowns: dict[str, float] = {}
        self._last_voice_reply_ts: dict[str, float] = {}
        self._followup_seconds: float = (
            saved.followup_seconds
            if saved.followup_seconds is not None
            else float(config.ai.voice_followup_seconds)
        )
        self._asr_corrections: dict[str, str] = dict(saved.asr_corrections or {})
        self._inflight_tasks: set[asyncio.Task[Any]] = set()
        self._speech_lock = asyncio.Lock()
        self._speech_turn_seq = 0

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    @property
    def wake_words(self) -> list[str]:
        return list(self._wake_words)

    @property
    def reply_language(self) -> str:
        return self._reply_language

    @property
    def followup_seconds(self) -> float:
        return self._followup_seconds

    @property
    def asr_corrections(self) -> dict[str, str]:
        return dict(self._asr_corrections)

    @property
    def search_mode(self) -> str:
        return self._search_mode

    @property
    def active_model(self) -> str:
        return self.ai_cfg.model

    # -------------------- Runtime Cloud Config Mutators --------------------

    def set_system_prompt(self, new_prompt: str | None) -> str:
        if new_prompt is None or not new_prompt.strip():
            self._system_prompt = (self.ai_cfg.system_prompt or "").strip()
            self._store.set_system_prompt(None)
            logger.info("[AiChatPlugin CONFIG] system_prompt reset to default")
        else:
            self._system_prompt = new_prompt.strip()
            self._store.set_system_prompt(self._system_prompt)
            logger.info("[AiChatPlugin CONFIG] system_prompt updated (%d chars)", len(self._system_prompt))
        self._memory.clear_all()
        return self._system_prompt

    def append_system_prompt(self, extra: str) -> str:
        addition = (extra or "").strip()
        if not addition:
            return self._system_prompt
        combined = f"{self._system_prompt}\n{addition}".strip() if self._system_prompt else addition
        self._system_prompt = combined
        self._store.set_system_prompt(self._system_prompt)
        self._memory.clear_all()
        logger.info("[AiChatPlugin CONFIG] system_prompt appended (%d chars total)", len(self._system_prompt))
        return self._system_prompt

    def set_wake_words(self, words: list[str] | None) -> list[str]:
        if words is None:
            self._wake_words = _sort_wake_words(list(self.ai_cfg.voice_wake_words))
            self._store.set_voice_wake_words(None)
        else:
            sorted_words = _sort_wake_words(words)
            if sorted_words:
                self._wake_words = sorted_words
                self._store.set_voice_wake_words(self._wake_words)
        logger.info("[AiChatPlugin CONFIG] wake_words=%s", self._wake_words)
        return list(self._wake_words)

    def add_wake_words(self, words: list[str]) -> list[str]:
        merged = _sort_wake_words(list(self._wake_words) + list(words))
        if merged:
            self._wake_words = merged
            self._store.set_voice_wake_words(self._wake_words)
        logger.info("[AiChatPlugin CONFIG] wake_words=%s", self._wake_words)
        return list(self._wake_words)

    def remove_wake_words(self, words: list[str]) -> tuple[bool, list[str], str]:
        targets = {w.strip().lower() for w in words if w and w.strip()}
        if not targets:
            return False, list(self._wake_words), "请提供要删除的激活词。"
        remaining = [w for w in self._wake_words if w.lower() not in targets]
        if len(remaining) == len(self._wake_words):
            return False, list(self._wake_words), "未找到匹配的激活词。"
        if not remaining:
            return False, list(self._wake_words), "至少需要保留 1 个激活词，无法全部清空。"
        self._wake_words = _sort_wake_words(remaining)
        self._store.set_voice_wake_words(self._wake_words)
        logger.info("[AiChatPlugin CONFIG] wake_words=%s", self._wake_words)
        return True, list(self._wake_words), "已删除指定激活词。"

    def set_reply_language(self, raw_lang: str) -> tuple[bool, str]:
        norm = normalize_reply_language(raw_lang)
        if not norm:
            return False, "不支持的语言，请使用：`zh`（中文）/ `ja`（日语）/ `en`（英语）。"
        self._reply_language = norm
        self._store.set_reply_language(norm)
        self._memory.clear_all()
        if self._tts is not None:
            self._tts.set_language(norm)
        logger.info("[AiChatPlugin CONFIG] reply_language=%s", norm)
        label = _LANGUAGE_LABELS.get(norm, norm)
        return (
            True,
            f"已切换 AI 回复与语音语言为 **{label}**（无论你说什么语言，都将用 {label} 回复与播报；已清空旧记忆）。",
        )

    def set_followup_seconds(self, seconds: float | None) -> float:
        if seconds is None:
            self._followup_seconds = float(self.ai_cfg.voice_followup_seconds)
            self._store.set_followup_seconds(None)
        else:
            self._followup_seconds = max(0.0, min(60.0, float(seconds)))
            self._store.set_followup_seconds(self._followup_seconds)
        logger.info("[AiChatPlugin CONFIG] followup_seconds=%.1f", self._followup_seconds)
        return self._followup_seconds

    def add_asr_corrections(self, pairs: list[tuple[str, str]]) -> dict[str, str]:
        for wrong, right in pairs:
            w, r = wrong.strip(), right.strip()
            if w and r:
                self._asr_corrections[w] = r
        self._store.set_asr_corrections(self._asr_corrections)
        logger.info("[AiChatPlugin CONFIG] asr_corrections=%s", self._asr_corrections)
        return dict(self._asr_corrections)

    def remove_asr_corrections(self, keys: list[str]) -> tuple[bool, dict[str, str]]:
        removed = False
        for k in keys:
            key = k.strip()
            if key in self._asr_corrections:
                del self._asr_corrections[key]
                removed = True
        if removed:
            self._store.set_asr_corrections(self._asr_corrections)
            logger.info("[AiChatPlugin CONFIG] asr_corrections=%s", self._asr_corrections)
        return removed, dict(self._asr_corrections)

    def clear_asr_corrections(self) -> None:
        self._asr_corrections.clear()
        self._store.set_asr_corrections(None)
        logger.info("[AiChatPlugin CONFIG] asr_corrections cleared")

    def set_search_mode(self, raw_mode: str | None) -> tuple[bool, str]:
        if raw_mode is None:
            default_mode = self.ai_cfg.search.mode if self.ai_cfg.search.enabled else "off"
            self._search_mode = default_mode
            self._store.set_search_mode(None)
            logger.info("[AiChatPlugin CONFIG] search_mode reset to %s", self._search_mode)
            return True, f"已恢复默认联网搜索模式：**{self._search_mode}**。"
        norm = normalize_search_mode(raw_mode)
        if not norm:
            return False, "无效模式，请使用：`auto`（智能按需，推荐）/ `on`（始终联网）/ `off`（关闭）。"
        self._search_mode = norm
        self._store.set_search_mode(norm)
        logger.info("[AiChatPlugin CONFIG] search_mode=%s", self._search_mode)
        desc = {
            "auto": "智能按需（热梗/新词/实时资讯/“查一下”自动联网，普通闲聊 0 延迟）",
            "always": "始终联网（几乎每句对话都先联网检索）",
            "off": "已关闭联网检索",
        }[norm]
        return True, f"已切换联网检索模式为 **{norm}**（{desc}，重启后保留）。"

    def set_model(self, model_name: str | None) -> str:
        if model_name is None or not model_name.strip():
            self.ai_cfg.model = self._default_model
            self._store.set_model(None)
            logger.info("[AiChatPlugin CONFIG] model reset to %s", self.ai_cfg.model)
        else:
            self.ai_cfg.model = model_name.strip()
            self._store.set_model(self.ai_cfg.model)
            logger.info("[AiChatPlugin CONFIG] model=%s", self.ai_cfg.model)
        return self.ai_cfg.model

    # -------------------- Lifecycle --------------------

    async def start(self, runtime: BotRuntime) -> None:
        self._runtime = runtime
        logger.info(
            "AiChatPlugin ready (model=%s, tts=%s, voice=%s, lang=%s, search=%s/%s, wakes=%s, followup=%.0fs, fixes=%d, pinyin=%s, voice_enabled=%s)",
            self.ai_cfg.model,
            self.ai_cfg.tts.backend if self._tts else "none",
            self._tts.active_voice if self._tts else "-",
            self._reply_language,
            self._search_mode,
            self.ai_cfg.search.provider,
            self._wake_words[:4],
            self._followup_seconds,
            len(self._asr_corrections),
            "pypinyin" if HAS_PYPINYIN else "builtin",
            self._voice_reply_enabled,
        )

    async def stop(self) -> None:
        for task in list(self._inflight_tasks):
            task.cancel()
        if self._inflight_tasks:
            await asyncio.gather(*self._inflight_tasks, return_exceptions=True)
            self._inflight_tasks.clear()

        await self._llm.close()
        await self._searcher.close()
        if self._tts is not None:
            await self._tts.close()

    def help_section(self) -> str:
        wakes = " / ".join(self._wake_words[:3]) if self._wake_words else "小欧"
        tts_state = f"已启用 ({self.ai_cfg.tts.backend})" if self._tts else "仅文字"
        lang_label = _LANGUAGE_LABELS.get(self._reply_language, self._reply_language)
        followup_label = f"{self._followup_seconds:.0f}秒免唤醒" if self._followup_seconds > 0 else "已关"
        return "\n".join(
            [
                f"【AI 聊天助手】（模型：{self.ai_cfg.model} | 语音：{tts_state} | 语言：{lang_label} | 联网：{self._search_mode} | 追问：{followup_label}）",
                "• /ai <内容> 或 @机器人 <内容>：与 AI 对话（不干扰音乐播放）",
                "• /ai search <auto|on|off|test 关键词>：开关或测试外挂联网热梗检索（默认 auto 智能按需）",
                "• /ai model <模型名|reset>：云端查看或热切换 LLM 模型名",
                "• /ai prompt <show|新提示词|append 追加|reset>：云端查看或修改 AI 人格提示词",
                "• /ai wake <list|set|add|del|reset> [词...]：云端查看或修改 AI 语音激活词（内置拼音模糊容错）",
                "• /ai followup <on|off|秒数|reset>：开关或调整连续对话免唤醒窗口（默认 15 秒）",
                "• /ai fix <list|add 错词=正确词|del 错词|clear>：云端配置 ASR 语音识别纠偏词表",
                "• /ai lang <zh|ja|en|中文|日语|英语>：强制切换 AI 回复与语音播报语言",
                "• /ai voice <on/off/list/音色名>：开关语音对话、查看或切换本地克隆音色",
                "• /ai clear：清空本频道对话记忆 | /ai stop：打断 AI 说话（不影响放歌）",
                f"• 语音直接对话：「{wakes} <问题>」 / 「{wakes} 查一下 <热梗>」 / 「{wakes} 别说了」",
            ]
        )

    # -------------------- Text Command Routing --------------------

    async def on_text_message(self, ctx: TextMessageContext) -> bool:
        if self.ai_cfg.allowed_text_channels and ctx.channel not in self.ai_cfg.allowed_text_channels:
            return False

        prompt = self._extract_text_prompt(ctx)
        if prompt is None:
            return False

        scope_key = f"text:{ctx.area}:{ctx.channel}"
        raw_prompt = prompt.strip()
        lower = raw_prompt.lower()

        if lower in {"clear", "reset", "清空", "重置", "忘记"}:
            self._memory.clear(scope_key)
            if ctx.reply:
                await ctx.reply("🧹 已清空本频道的 AI 对话记忆。")
            return True

        if lower in {"stop", "shut up", "闭嘴", "别说了", "停止说话"}:
            self._speech_turn_seq += 1
            if self._runtime:
                await self._runtime.stop_speech()
            if ctx.reply:
                await ctx.reply("🤐 已停止 AI 语音播报（音乐不受影响）。")
            return True

        head_parts = raw_prompt.split(None, 1)
        cmd = head_parts[0].lower()
        arg_raw = head_parts[1].strip() if len(head_parts) > 1 else ""

        if cmd in {"voice", "voices", "音色"}:
            return await self._handle_voice_command(arg_raw, ctx)

        if cmd in {"prompt", "persona", "人设", "人格"}:
            return await self._handle_prompt_command(arg_raw, ctx)

        if cmd in {"wake", "wakeword", "wakewords", "唤醒词", "激活词"}:
            return await self._handle_wake_command(arg_raw, ctx)

        if cmd in {"lang", "language", "语言", "语种"}:
            return await self._handle_lang_command(arg_raw, ctx)

        if cmd in {"followup", "follow", "连续对话", "追问", "免唤醒"}:
            return await self._handle_followup_command(arg_raw, ctx)

        if cmd in {"fix", "asrfix", "correct", "纠错", "词表", "替换"}:
            return await self._handle_fix_command(arg_raw, ctx)

        if cmd in {"search", "web", "联网", "搜索"}:
            return await self._handle_search_command(arg_raw, ctx)

        if cmd in {"model", "模型"}:
            return await self._handle_model_command(arg_raw, ctx)

        if not self._check_and_mark_cooldown(f"text:{ctx.sender_id}"):
            if ctx.reply:
                await ctx.reply("⏳ 回复太快啦，请稍等一两秒再问~")
            return True

        # Run LLM + optional TTS in a detached task so text/music handling is never blocked
        action_ctx = BotActionContext(
            source="text",
            area=ctx.area,
            channel=ctx.channel,
            sender_id=ctx.sender_id,
            sender_name=ctx.sender_name or ctx.sender_id,
            reply=ctx.reply,
            reply_image=ctx.reply_image,
            message_id=ctx.message_id,
        )
        self._spawn(
            self._respond_and_optionally_speak(
                scope_key=scope_key,
                user_prompt=prompt,
                speaker_label=ctx.sender_name or ctx.sender_id,
                reply_fn=ctx.reply,
                speak_in_voice=False,
                action_ctx=action_ctx,
            ),
            name=f"ai-text-{ctx.sender_id[:8]}",
        )
        return True

    async def _handle_prompt_command(self, arg_raw: str, ctx: TextMessageContext) -> bool:
        arg_low = arg_raw.lower()
        if not arg_raw or arg_low in {"show", "view", "get", "查看", "当前"}:
            is_custom = self._store.get().system_prompt is not None
            preview = self._system_prompt
            if len(preview) > 500:
                preview = preview[:500].rstrip() + "……"
            lang_label = _LANGUAGE_LABELS.get(self._reply_language, self._reply_language)
            voice_label = self._tts.active_voice if self._tts else "仅文字"
            wakes_str = "、".join(f"`{w}`" for w in self._wake_words) or "（无）"
            msg = "\n".join(
                [
                    f"🧠 当前 AI 人格（{'云端自定义' if is_custom else 'config.yaml 默认'}）：",
                    preview or "（空）",
                    f"• 激活词：{wakes_str}",
                    f"• 回复与语音语言：{lang_label} ｜ 当前音色：`{voice_label}`",
                    "• 用法：`/ai prompt <新提示词>` ｜ `/ai prompt append <追加规则>` ｜ `/ai prompt reset`",
                ]
            )
            if ctx.reply:
                await ctx.reply(msg)
            return True

        if arg_low in {"reset", "default", "重置", "恢复", "默认"}:
            self.set_system_prompt(None)
            if ctx.reply:
                await ctx.reply("♻️ 已恢复 `config.yaml` 默认 AI 人格提示词，并清空所有对话记忆。")
            return True

        sub_parts = arg_raw.split(None, 1)
        sub_cmd = sub_parts[0].lower()
        sub_body = sub_parts[1].strip() if len(sub_parts) > 1 else ""

        if sub_cmd in {"set", "设置", "修改"}:
            if not sub_body:
                if ctx.reply:
                    await ctx.reply("⚠️ 请提供新的人格提示词，例如：`/ai prompt set 你是温柔认真的洛琪希...`")
                return True
            updated = self.set_system_prompt(sub_body)
            preview = updated[:140] + ("…" if len(updated) > 140 else "")
            if ctx.reply:
                await ctx.reply(f"✅ 已更新 AI 人格提示词（已持久化保存并清空旧记忆）：\n{preview}")
            return True

        if sub_cmd in {"append", "add", "追加", "补充"}:
            if not sub_body:
                if ctx.reply:
                    await ctx.reply("⚠️ 请提供要追加的规则，例如：`/ai prompt append 每次回答末尾带一句吐槽`")
                return True
            self.append_system_prompt(sub_body)
            if ctx.reply:
                await ctx.reply(f"✅ 已追加规则到当前人格提示词（已持久化保存并清空旧记忆）：\n+ {sub_body[:140]}")
            return True

        # Direct shorthand: `/ai prompt 你是洛琪希...`
        updated = self.set_system_prompt(arg_raw)
        preview = updated[:140] + ("…" if len(updated) > 140 else "")
        if ctx.reply:
            await ctx.reply(f"✅ 已更新 AI 人格提示词（已持久化保存并清空旧记忆）：\n{preview}")
        return True

    async def _handle_wake_command(self, arg_raw: str, ctx: TextMessageContext) -> bool:
        arg_low = arg_raw.lower()
        if not arg_raw or arg_low in {"list", "ls", "show", "查看", "列表"}:
            wakes_str = "、".join(f"`{w}`" for w in self._wake_words) or "（无）"
            is_custom = self._store.get().voice_wake_words is not None
            msg = "\n".join(
                [
                    f"🔔 当前 AI 语音激活词（{'云端自定义' if is_custom else '默认'}）：{wakes_str}",
                    "• 替换全部：`/ai wake set 洛琪希 洛奇希 roxy`",
                    "• 新增词条：`/ai wake add 洛琪希` ｜ 删除词条：`/ai wake del 小欧`",
                    "• 恢复默认：`/ai wake reset`（建议把同音词一起加上，识别更稳）",
                ]
            )
            if ctx.reply:
                await ctx.reply(msg)
            return True

        if arg_low in {"reset", "default", "重置", "恢复", "默认"}:
            restored = self.set_wake_words(None)
            wakes_str = "、".join(f"`{w}`" for w in restored)
            if ctx.reply:
                await ctx.reply(f"♻️ 已恢复默认 AI 语音激活词：{wakes_str}")
            return True

        sub_parts = arg_raw.split(None, 1)
        sub_cmd = sub_parts[0].lower()
        sub_body = sub_parts[1].strip() if len(sub_parts) > 1 else ""

        if sub_cmd in {"set", "设置", "替换"}:
            parsed = parse_wake_words_arg(sub_body)
            if not parsed:
                if ctx.reply:
                    await ctx.reply("⚠️ 请提供至少一个激活词，例如：`/ai wake set 洛琪希 洛奇希 roxy`")
                return True
            updated = self.set_wake_words(parsed)
            wakes_str = "、".join(f"`{w}`" for w in updated)
            if ctx.reply:
                await ctx.reply(f"✅ 已更新 AI 语音激活词（已持久化生效）：{wakes_str}")
            return True

        if sub_cmd in {"add", "新增", "添加"}:
            parsed = parse_wake_words_arg(sub_body)
            if not parsed:
                if ctx.reply:
                    await ctx.reply("⚠️ 请提供要新增的激活词，例如：`/ai wake add 洛琪希 roxy`")
                return True
            updated = self.add_wake_words(parsed)
            wakes_str = "、".join(f"`{w}`" for w in updated)
            if ctx.reply:
                await ctx.reply(f"✅ 已新增 AI 语音激活词：{wakes_str}")
            return True

        if sub_cmd in {"del", "delete", "rm", "remove", "删除", "移除"}:
            parsed = parse_wake_words_arg(sub_body)
            ok, updated, msg_txt = self.remove_wake_words(parsed)
            wakes_str = "、".join(f"`{w}`" for w in updated)
            if ctx.reply:
                icon = "✅" if ok else "⚠️"
                await ctx.reply(f"{icon} {msg_txt} 当前激活词：{wakes_str}")
            return True

        # Shorthand: `/ai wake 洛琪希 roxy`
        parsed = parse_wake_words_arg(arg_raw)
        if not parsed:
            if ctx.reply:
                await ctx.reply("⚠️ 请提供有效的激活词。")
            return True
        updated = self.set_wake_words(parsed)
        wakes_str = "、".join(f"`{w}`" for w in updated)
        if ctx.reply:
            await ctx.reply(f"✅ 已更新 AI 语音激活词（已持久化生效）：{wakes_str}")
        return True

    async def _handle_lang_command(self, arg_raw: str, ctx: TextMessageContext) -> bool:
        arg_low = arg_raw.lower()
        if not arg_raw or arg_low in {"list", "ls", "show", "查看"}:
            lang_label = _LANGUAGE_LABELS.get(self._reply_language, self._reply_language)
            msg = "\n".join(
                [
                    f"🌐 当前 AI 回复与语音语言：**{lang_label}**",
                    "• 无论你用什么语言说话/打字，AI 都会严格用当前指定语言回复并播报语音。",
                    "• 切换用法：`/ai lang zh`（中文）｜ `/ai lang ja`（日语）｜ `/ai lang en`（英语）",
                ]
            )
            if ctx.reply:
                await ctx.reply(msg)
            return True

        ok, msg = self.set_reply_language(arg_raw)
        if ctx.reply:
            icon = "🌐" if ok else "⚠️"
            await ctx.reply(f"{icon} {msg}")
        return True

    async def _handle_voice_command(self, arg_raw: str, ctx: TextMessageContext) -> bool:
        arg_low = arg_raw.lower()
        if arg_low in {"on", "1", "开", "开启"}:
            self._voice_reply_enabled = True
            if ctx.reply:
                await ctx.reply("🗣️ AI 语音对话已开启。")
            return True
        if arg_low in {"off", "0", "关", "关闭"}:
            self._voice_reply_enabled = False
            if self._runtime:
                await self._runtime.stop_speech()
            if ctx.reply:
                await ctx.reply("🔇 AI 语音对话已关闭（文字 `/ai` 仍可用）。")
            return True

        if self._tts is None:
            if ctx.reply:
                await ctx.reply("⚠️ AI 语音合成未启用（当前为仅文字模式）。")
            return True

        if arg_low in {"", "list", "ls", "列表", "查看"}:
            presets = self._tts.list_voices()
            remote = await self._tts.fetch_remote_voices()
            lang_label = _LANGUAGE_LABELS.get(self._reply_language, self._reply_language)
            lines = [
                f"🎙️ AI 语音后端：`{self.ai_cfg.tts.backend}` ｜ 当前音色：`{self._tts.active_voice or '-'}` ｜ 语言：{lang_label}",
            ]
            if presets:
                preset_items = [
                    f"`{k}`" + (f"（{desc}）" if desc and desc != k else "")
                    for k, desc in presets.items()
                ]
                lines.append("• 已配置预设：" + "、".join(preset_items))
            if remote:
                remote_items = [
                    f"`{item['id']}`"
                    + (f"（{item['label']}）" if item.get("label") and item.get("label") != item["id"] else "")
                    for item in remote
                    if item.get("id")
                ]
                if remote_items:
                    lines.append("• 本地服务端音色：" + "、".join(remote_items))
            elif self.ai_cfg.tts.backend in {"cosyvoice", "cosyvoice2", "local_clone"}:
                lines.append("• 未检测到本地 CosyVoice2 音色列表（请确认宿主机服务已启动且 `data/voices/` 下有参考音频）")
            lines.append("• 用法：`/ai voice <音色名>` 切换音色 ｜ `/ai voice on|off` 开关语音")
            if ctx.reply:
                await ctx.reply("\n".join(lines))
            return True

        ok, msg = self._tts.set_voice(arg_raw)
        if ok:
            self._store.set_active_voice(self._tts.active_voice)
        if ctx.reply:
            icon = "🎙️" if ok else "⚠️"
            await ctx.reply(f"{icon} {msg}")
        return True

    async def _handle_followup_command(self, arg_raw: str, ctx: TextMessageContext) -> bool:
        arg = arg_raw.strip()
        low = arg.lower()
        if not arg or low in {"show", "status", "查看"}:
            status = f"开启（{self._followup_seconds:.0f} 秒内追问无需重复喊激活词）" if self._followup_seconds > 0 else "已关闭"
            if ctx.reply:
                await ctx.reply(
                    f"💬 连续对话免唤醒：{status}\n"
                    "• `/ai followup on`（开启 15 秒） | `/ai followup off`（关闭） | `/ai followup 20`（自定义秒数）"
                )
            return True

        if low in {"on", "enable", "开启", "开"}:
            secs = self.set_followup_seconds(15.0 if self._followup_seconds <= 0 else self._followup_seconds)
            if ctx.reply:
                await ctx.reply(f"💬 已开启连续对话免唤醒窗口（**{secs:.0f} 秒**，同一说话人可直接追问，重启后保留）。")
            return True

        if low in {"off", "disable", "关闭", "关", "0"}:
            self.set_followup_seconds(0.0)
            if ctx.reply:
                await ctx.reply("💬 已关闭连续对话免唤醒（每次对话均需喊激活词，重启后保留）。")
            return True

        if low in {"reset", "default", "重置", "恢复默认"}:
            secs = self.set_followup_seconds(None)
            if ctx.reply:
                await ctx.reply(f"💬 已恢复默认连续对话免唤醒窗口：**{secs:.0f} 秒**。")
            return True

        num_str = low.rstrip("s秒")
        try:
            val = float(num_str)
        except ValueError:
            if ctx.reply:
                await ctx.reply("⚠️ 用法：`/ai followup on|off|<秒数>`（例如 `/ai followup 15`）。")
            return True

        secs = self.set_followup_seconds(val)
        if ctx.reply:
            if secs <= 0:
                await ctx.reply("💬 已关闭连续对话免唤醒窗口。")
            else:
                await ctx.reply(f"💬 已设置连续对话免唤醒窗口为 **{secs:.0f} 秒**（范围 0~60 秒，重启后保留）。")
        return True

    async def _handle_fix_command(self, arg_raw: str, ctx: TextMessageContext) -> bool:
        arg = arg_raw.strip()
        if not arg:
            sub, rest = "list", ""
        else:
            parts = arg.split(None, 1)
            sub = parts[0].lower()
            rest = parts[1].strip() if len(parts) > 1 else ""

        if sub in {"list", "show", "查看"}:
            if not self._asr_corrections:
                body = "当前未配置 ASR 纠偏词表（已内置中文拼音模糊唤醒容错）。"
            else:
                lines = [f"• `{k}` → `{v}`" for k, v in self._asr_corrections.items()]
                body = "📝 当前 ASR 纠偏词表：\n" + "\n".join(lines)
            if ctx.reply:
                await ctx.reply(
                    f"{body}\n"
                    "• 添加：`/ai fix add 错词=正确词`（支持一次写多组）\n"
                    "• 删除：`/ai fix del 错词` | 清空：`/ai fix clear`"
                )
            return True

        if sub in {"clear", "reset", "清空", "重置"}:
            self.clear_asr_corrections()
            if ctx.reply:
                await ctx.reply("🧹 已清空全部 ASR 纠偏词表。")
            return True

        if sub in {"del", "delete", "rm", "remove", "删除", "移除"}:
            keys = parse_wake_words_arg(rest)
            if not keys:
                if ctx.reply:
                    await ctx.reply("⚠️ 请提供要删除的错词，例如：`/ai fix del 魔发都市`")
                return True
            removed, remaining = self.remove_asr_corrections(keys)
            if ctx.reply:
                if removed:
                    await ctx.reply(f"📝 已删除纠偏词条，当前剩余 {len(remaining)} 条。")
                else:
                    await ctx.reply("⚠️ 词表中未找到指定错词。")
            return True

        # Support both `/ai fix add A=B` and shorthand `/ai fix A=B`
        raw_pairs = rest if sub in {"add", "set", "新增", "添加", "设置"} else arg
        pairs = parse_correction_pairs(raw_pairs)
        if not pairs:
            if ctx.reply:
                await ctx.reply(
                    "⚠️ 格式示例：\n"
                    "• `/ai fix add 魔发都市=魔法都市 洛奇夕=洛琪希`\n"
                    "• `/ai fix add 魔发都市 魔法都市`"
                )
            return True

        updated = self.add_asr_corrections(pairs)
        added_preview = "、".join(f"`{w}`→`{r}`" for w, r in pairs)
        if ctx.reply:
            await ctx.reply(f"📝 已添加 ASR 纠偏：{added_preview}（共 {len(updated)} 条，重启后保留）。")
        return True

    async def _handle_search_command(self, arg_raw: str, ctx: TextMessageContext) -> bool:
        arg = arg_raw.strip()
        if not arg or arg.lower() in {"show", "status", "查看"}:
            provider = self.ai_cfg.search.provider
            has_key = "已配置 API Key" if self.ai_cfg.search.api_key else "免 Key（Bing 中文 + 萌娘百科兜底）"
            if ctx.reply:
                await ctx.reply(
                    f"🌐 外挂联网检索模式：**{self._search_mode}** | 引擎：`{provider}`（{has_key}）\n"
                    "• `/ai search auto`（智能按需：热梗/新词/实时资讯/“查一下”自动联网，闲聊 0 延迟）\n"
                    "• `/ai search on`（始终联网） | `/ai search off`（关闭）\n"
                    "• `/ai search test <关键词>`（立即测试联网检索效果）"
                )
            return True

        parts = arg.split(None, 1)
        sub = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if sub in {"test", "测试", "查", "搜"}:
            if not rest:
                if ctx.reply:
                    await ctx.reply("⚠️ 用法：`/ai search test <关键词>`，例如 `/ai search test 魔法都市`")
                return True
            t0 = time.monotonic()
            results = await self._searcher.search(rest)
            ms = (time.monotonic() - t0) * 1000.0
            if ctx.reply:
                if not results:
                    await ctx.reply(f"⚠️ 未检索到「{rest}」的结果（耗时 {ms:.0f}ms），请检查服务器网络或配置 Bocha/Tavily API Key。")
                else:
                    lines = [f"🌐 检索「{rest}」命中 {len(results)} 条（{ms:.0f}ms，源：`{results[0].source}`）："]
                    for idx, item in enumerate(results, 1):
                        lines.append(f"{idx}. **{item.title}**：{item.snippet[:120]}")
                    await ctx.reply("\n".join(lines))
            return True

        if sub in {"reset", "default", "重置", "恢复默认"}:
            _, msg = self.set_search_mode(None)
            if ctx.reply:
                await ctx.reply(f"🌐 {msg}")
            return True

        ok, msg = self.set_search_mode(sub)
        if ctx.reply:
            icon = "🌐" if ok else "⚠️"
            await ctx.reply(f"{icon} {msg}")
        return True

    async def _handle_model_command(self, arg_raw: str, ctx: TextMessageContext) -> bool:
        arg = arg_raw.strip()
        if not arg or arg.lower() in {"show", "view", "查看"}:
            if ctx.reply:
                await ctx.reply(
                    f"🧠 当前 AI 模型：`{self.ai_cfg.model}`（接口：`{self.ai_cfg.api_base_url}`）\n"
                    "• 切换模型：`/ai model <模型名>`（例如 `/ai model deepseek-chat`）\n"
                    "• 恢复默认：`/ai model reset`"
                )
            return True
        if arg.lower() in {"reset", "default", "重置", "恢复默认"}:
            name = self.set_model(None)
            if ctx.reply:
                await ctx.reply(f"🧠 已恢复默认模型：`{name}`")
            return True
        name = self.set_model(arg)
        if ctx.reply:
            await ctx.reply(f"🧠 已切换 AI 模型为：`{name}`（立即生效，重启后保留）。")
        return True

    # -------------------- Voice Transcript Routing --------------------

    async def on_voice_transcript(self, ctx: VoiceTranscriptContext) -> bool:
        if not self._voice_reply_enabled:
            return False

        cleaned = clean_asr_text(ctx.raw_transcript)
        if not cleaned:
            return False

        # Apply user-defined ASR glossary corrections before wake matching and LLM
        corrected = apply_asr_corrections(cleaned, self._asr_corrections)
        if not corrected:
            return False

        body, matched_wake, match_mode = extract_after_wake_word(corrected, self._wake_words)

        # Follow-up window: allow same speaker to continue chatting without repeating wake word
        if body is None:
            now = time.monotonic()
            last_reply = self._last_voice_reply_ts.get(ctx.speaker_uid, 0.0)
            if self._followup_seconds > 0 and last_reply > 0 and (now - last_reply) <= self._followup_seconds:
                compact_full = corrected.replace(" ", "").lower()
                if any(p in compact_full for p in _VOICE_INTERRUPT_PHRASES):
                    self._speech_turn_seq += 1
                    if self._runtime:
                        await self._runtime.stop_speech()
                    return True
                if len(compact_full) < 3:
                    return False
                body = corrected
                matched_wake = "(followup)"
                match_mode = "followup"
            else:
                return False

        if not body:
            return False

        # Voice interrupt: stops ONLY AI speech bus, never music
        compact = body.replace(" ", "").lower()
        if any(p in compact for p in _VOICE_INTERRUPT_PHRASES):
            self._speech_turn_seq += 1
            if self._runtime:
                await self._runtime.stop_speech()
            return True

        # Ignore tiny accidental triggers (e.g. just "小欧 啊")
        if len(compact) < 2:
            return False

        if not self._check_and_mark_cooldown(f"voice:{ctx.speaker_uid}"):
            return True

        scope_key = f"voice:{ctx.area}:{ctx.voice_channel}"
        short_uid = ctx.speaker_uid[-4:] if len(ctx.speaker_uid) > 4 else ctx.speaker_uid
        logger.info(
            "[AiChatPlugin VOICE] uid=%s mode=%s wake=%r prompt=%r",
            ctx.speaker_uid,
            match_mode,
            matched_wake,
            body,
        )

        async def announce(msg: str) -> None:
            if ctx.announce is not None:
                await ctx.announce(msg)
            elif self._runtime is not None:
                await self._runtime.send_announcement(msg)

        action_ctx = BotActionContext(
            source="voice",
            area=ctx.area,
            channel="",
            speaker_uid=ctx.speaker_uid,
            sender_name=f"语音队友({short_uid})",
            reply=announce,
        )
        self._spawn(
            self._respond_and_optionally_speak(
                scope_key=scope_key,
                user_prompt=body,
                speaker_label=f"语音队友({short_uid})",
                reply_fn=announce,
                speak_in_voice=True,
                asr_elapsed_ms=ctx.asr_elapsed_ms,
                vad_silence_ms=ctx.vad_silence_ms,
                speaker_uid=ctx.speaker_uid,
                action_ctx=action_ctx,
            ),
            name=f"ai-voice-{ctx.speaker_uid[:8]}",
        )
        return True

    async def execute_action(
        self,
        action: str,
        params: dict[str, Any],
        ctx: BotActionContext,
    ) -> BotActionResult | None:
        """Handle safe AI self-configuration actions invoked via voice/text AI tool protocol."""
        if action == "ai_set_language":
            raw_lang = str(params.get("language") or params.get("lang") or "").strip()
            ok, msg = self.set_reply_language(raw_lang)
            # Trigger a brief grounded reply so the confirmation itself is spoken in the NEW language!
            return BotActionResult(ok=ok, message=msg, spoken_summary=msg, needs_followup_reply=ok)

        if action == "ai_set_voice":
            if self._tts is None:
                return BotActionResult(ok=False, message="当前未启用语音合成（TTS）。")
            voice_name = str(params.get("voice") or params.get("name") or "").strip()
            if not voice_name:
                return BotActionResult(ok=False, message="请指定要切换的音色名。")
            ok, msg = self._tts.set_voice(voice_name)
            if ok:
                self._store.set_active_voice(self._tts.active_voice)
            return BotActionResult(ok=ok, message=msg, spoken_summary=msg)

        if action == "ai_list_voices":
            if self._tts is None:
                return BotActionResult(
                    ok=False,
                    message="当前未启用语音合成（TTS）。",
                    needs_followup_reply=True,
                )
            voices = list(self._tts.list_voices())
            fetch_fn = getattr(self._tts, "fetch_remote_voices", None)
            if callable(fetch_fn):
                try:
                    remote_voices = await fetch_fn()
                    for rv in remote_voices:
                        vid = str(rv.get("id") or "").strip()
                        if vid and vid not in voices:
                            voices.append(vid)
                except Exception:
                    pass
            cur = self._tts.active_voice
            if voices:
                msg = f"当前使用音色 {cur}，可用音色包括：{'、'.join(voices[:10])}。"
            else:
                msg = f"当前使用音色 {cur}。"
            return BotActionResult(ok=True, message=msg, spoken_summary=msg, needs_followup_reply=True)

        if action == "ai_set_search_mode":
            raw_mode = str(params.get("mode") or "").strip()
            ok, msg = self.set_search_mode(raw_mode)
            return BotActionResult(ok=ok, message=msg, spoken_summary=msg)

        if action == "ai_set_followup":
            raw_sec = params.get("seconds")
            if isinstance(raw_sec, bool):
                sec = 15.0 if raw_sec else 0.0
            else:
                try:
                    sec = float(raw_sec if raw_sec is not None else 15.0)
                except (TypeError, ValueError):
                    return BotActionResult(ok=False, message=f"无效的追问秒数：{raw_sec}")
            eff = self.set_followup_seconds(sec)
            msg = (
                "已关闭连续对话免唤醒窗口。"
                if eff <= 0
                else f"已设置连续对话免唤醒窗口为 {eff:.0f} 秒。"
            )
            return BotActionResult(ok=True, message=msg, spoken_summary=msg)

        if action == "ai_clear_memory":
            scope_key = (
                f"voice:{ctx.area}:{self._runtime.voice_channel_id if self._runtime else ''}"
                if ctx.source == "voice"
                else f"text:{ctx.area}:{ctx.channel}"
            )
            self._memory.clear(scope_key)
            return BotActionResult(ok=True, message="已清空本频道的对话记忆。", spoken_summary="已经帮你清空对话记忆了。")

        return None

    def _extract_text_prompt(self, ctx: TextMessageContext) -> str | None:
        raw = (ctx.text or "").strip()
        if not raw:
            return None

        lower = raw.lower()
        for prefix in self._text_prefixes:
            p_low = prefix.lower()
            if lower.startswith(p_low):
                rest = raw[len(prefix) :].strip()
                # Avoid matching e.g. "/air" for "/ai"
                if prefix.isascii() and len(raw) > len(prefix) and not raw[len(prefix)].isspace():
                    continue
                return rest or None

        if ctx.is_mention_bot and self.ai_cfg.respond_on_mention:
            # Strip leading @mention tokens if any
            cleaned = re.sub(r"^@\S+\s*", "", raw).strip()
            return cleaned or None

        return None

    def _extract_after_wake_word(self, cleaned: str) -> str | None:
        corrected = apply_asr_corrections(cleaned, self._asr_corrections)
        body, _, _ = extract_after_wake_word(corrected, self._wake_words)
        return body

    def _check_and_mark_cooldown(self, key: str) -> bool:
        cooldown = self.ai_cfg.user_cooldown_seconds
        if cooldown <= 0:
            return True
        now = time.monotonic()
        last = self._cooldowns.get(key, 0.0)
        if (now - last) < cooldown:
            return False
        self._cooldowns[key] = now
        return True

    def build_system_prompt(
        self,
        *,
        speak_in_voice: bool,
        user_prompt: str = "",
        search_context: str = "",
        enable_actions: bool = False,
    ) -> str:
        """Assemble persona, current date, optional web search snippets, action protocol, bot docs, and language rules.

        In voice mode (`speak_in_voice=True`), heavy bot-command documentation is only injected
        when `user_prompt` actually asks about commands/features, cutting LLM prefill latency.
        """
        parts: list[str] = []
        base = (self._system_prompt or "").strip()
        if base:
            parts.append(base)

        now_date = datetime.now(_CST).strftime("%Y年%m月%d日")
        parts.append(f"【当前日期】今天是 {now_date}（东八区 UTC+8）。")

        if search_context.strip():
            parts.append(search_context.strip())

        if enable_actions:
            parts.append(_BOT_ACTION_PROTOCOL_PROMPT)

        include_bot_docs = (not speak_in_voice) or needs_bot_knowledge(user_prompt)

        if include_bot_docs:
            in_voice = bool(getattr(self._runtime, "is_in_voice", False))
            asr_enabled = bool(getattr(self._runtime, "asr_enabled", False))
            lang_label = _LANGUAGE_LABELS.get(self._reply_language, self._reply_language)
            wakes_preview = " / ".join(self._wake_words[:4]) if self._wake_words else "小欧"
            parts.append(
                f"【实时运行状态】当前模型：{self.ai_cfg.model} | "
                f"回复与语音语言：{lang_label} | "
                f"语音激活词：{wakes_preview} | "
                f"语音频道：{'已连麦在房' if in_voice else '未在语音频道'} | "
                f"语音识别：{'开启' if asr_enabled else '关闭'}"
            )
            parts.append(_SYSTEM_KNOWLEDGE_SUMMARY)

            help_fn = getattr(self._runtime, "get_help_sections", None)
            if callable(help_fn):
                try:
                    sections = [str(s).strip() for s in help_fn() if str(s).strip()]
                except Exception:
                    sections = []
                if sections:
                    parts.append("【当前已启用插件真实指令清单（回答用法以这里为准）】\n" + "\n\n".join(sections))

        if speak_in_voice:
            if self._reply_language == "ja":
                parts.append(
                    "【输出要求：语音频道实时口播模式】\n"
                    "仅输出 1~2 句简短自然的日语口语（约 45 字以内），严禁使用 Markdown 符号（**、#、` 等）、括号动作描写、罗马音或中文翻译。\n"
                    "如果对方发来的语音识别文本明显是半截话或乱码，用符合当前人格的简短一句日语提醒没听清，不要强行瞎编。"
                )
            elif self._reply_language == "en":
                parts.append(
                    "【输出要求：语音频道实时口播模式】\n"
                    "Output ONLY 1-2 short natural spoken English sentences (under ~25 words). "
                    "Strictly forbid Markdown symbols (**, #, `), stage directions in parentheses, or Chinese translations.\n"
                    "If the ASR transcript is obviously garbled or truncated, reply with one brief in-character English line asking them to repeat."
                )
            else:
                parts.append(
                    "【输出要求：语音频道实时口播模式】\n"
                    "仅输出 1~2 句超短纯口语（尽量控制在 35 字以内，干脆利落不废话），严禁使用 Markdown 符号（**、#、` 等）或编号列表。\n"
                    "如果对方发来的语音识别文本明显是半截话、断句乱码或误唤醒，请用符合当前人格的简短一句吐槽或提醒没听清，不要强行瞎编。"
                )
        else:
            parts.append(
                "【输出要求：文字频道模式】\n"
                "严格保持你当前设定的人格与说话风格；若对方询问本机器人功能、指令、Apex UID 绑定或排障步骤，请给出完整准确的真实指令与要点，严禁编造不存在的命令。"
            )

        # Put forced output language instruction LAST so it takes highest priority regardless of input language.
        if self._reply_language == "ja":
            parts.append(
                "【强制输出语言：日语（日本語）】\n"
                "无论用户使用中文、英语、日语还是其他任何语言与你交流，你都必须严格只使用自然地道的日语（日本語）回复！\n"
                "严禁附带中文翻译、罗马音或双语对照，直接输出纯日语正文（指令名如 `/ai` 除外）。"
            )
        elif self._reply_language == "en":
            parts.append(
                "【强制输出语言：英语（English）】\n"
                "Regardless of whether the user speaks Chinese, Japanese, English, or any other language, "
                "you MUST reply STRICTLY in natural, idiomatic English ONLY!\n"
                "Do NOT include Chinese translations or bilingual notes; output pure English directly (command names like `/ai` may remain verbatim)."
            )
        else:
            parts.append(
                "【强制输出语言：中文】\n"
                "无论用户使用中文、日语、英语还是其他任何语言与你交流，你都必须严格只使用自然地道的中文回复（专有名词、指令名或常见游戏术语除外）。"
            )

        return "\n\n".join(parts)

    async def _dispatch_speech_chunk(
        self,
        *,
        is_first: bool,
        audio_path: Any,
        mime_type: str,
        stream_id: str,
    ) -> None:
        if self._runtime is None:
            return
        kwargs: dict[str, Any] = {
            "mime_type": mime_type,
            "volume": self.ai_cfg.tts.volume,
            "duck_music": self.ai_cfg.tts.duck_music,
            "duck_ratio": self.ai_cfg.tts.duck_ratio,
        }
        if not is_first:
            enqueue_fn = getattr(self._runtime, "enqueue_speech_file", None)
            if callable(enqueue_fn):
                await enqueue_fn(audio_path, stream_id=stream_id, **kwargs)
                return
        speak_fn = self._runtime.speak_file
        try:
            await speak_fn(audio_path, stream_id=stream_id, **kwargs)
        except TypeError:
            # Backwards-compatible fallback for minimal test runtimes without stream_id kwarg
            await speak_fn(audio_path, **kwargs)

    async def _execute_single_action(
        self,
        action_name: str,
        params: dict[str, Any],
        action_ctx: BotActionContext,
    ) -> BotActionResult:
        # Handle AI self-control actions directly even on minimal test runtimes
        if action_name.startswith("ai_"):
            self_res = await self.execute_action(action_name, params, action_ctx)
            if self_res is not None:
                return self_res

        exec_fn = getattr(self._runtime, "execute_action", None) if self._runtime is not None else None
        if callable(exec_fn):
            try:
                return await exec_fn(action_name, params, action_ctx)
            except Exception as exc:
                logger.warning("[AiChatPlugin ACTION] %s raised error: %s", action_name, exc)
                return BotActionResult(ok=False, message=f"执行 {action_name} 时出错：{exc}")

        return BotActionResult(ok=False, message=f"当前运行环境未挂载系统动作执行器（{action_name}）。")

    async def _resolve_answer_with_actions(
        self,
        raw_answer: str,
        *,
        user_prompt: str,
        speak_in_voice: bool,
        action_ctx: BotActionContext | None,
    ) -> tuple[str, str]:
        """Parse and execute any `[[ACTION:...]]` directives in `raw_answer`.

        Returns `(final_user_facing_text, memory_note)`.
        Guarantees action tags are always stripped and never spoken aloud.
        """
        directives, cleaned_text = parse_action_directives(raw_answer)
        if not directives:
            return cleaned_text, ""

        ctx = action_ctx or BotActionContext(source="voice" if speak_in_voice else "text")
        executed: list[tuple[str, dict[str, Any], BotActionResult]] = []
        for action_name, params in directives[:3]:
            res = await self._execute_single_action(action_name, params, ctx)
            executed.append((action_name, params, res))
            logger.info(
                "[AiChatPlugin ACTION] action=%s params=%s ok=%s card=%s msg=%r",
                action_name,
                params,
                res.ok,
                res.card_sent,
                res.message[:120],
            )

        # Format executed action tags in the exact [[ACTION:...]] syntax for ConversationMemory so
        # multi-turn few-shot context REINFORCES real action tags (and NEVER teaches hallucinated
        # "[系统执行结果]" text blocks!).
        tag_parts: list[str] = []
        for name, params, res in executed:
            if res.ok:
                if params:
                    tag_parts.append(f"[[ACTION:{name} {json.dumps(params, ensure_ascii=False)}]]")
                else:
                    tag_parts.append(f"[[ACTION:{name}]]")
        action_tags_note = " ".join(tag_parts)

        summary_lines = [
            f"- {name} ({'成功' if res.ok else '失败'}): {res.spoken_summary or res.message}"
            for name, _, res in executed
        ]
        results_summary = "\n".join(summary_lines)
        any_failed = any(not res.ok for _, _, res in executed)
        any_query = any(res.needs_followup_reply for _, _, res in executed)

        # Fast 0-extra-LLM path: all write/control actions succeeded and AI already gave a clean reply!
        if not any_failed and not any_query and cleaned_text:
            return cleaned_text, action_tags_note

        # Query result / failure / empty-text path: generate a brief, truthful, in-character reply
        # strictly grounded in the real system execution outcome.
        fallback_spoken = "；".join(
            (res.spoken_summary or res.message).strip()
            for _, _, res in executed
            if (res.spoken_summary or res.message).strip()
        )
        try:
            followup_sys = self.build_system_prompt(
                speak_in_voice=speak_in_voice,
                user_prompt=user_prompt,
                enable_actions=False,
            )
            followup_user = (
                f"用户刚才说：{user_prompt}\n"
                f"系统已执行完动作并得到以下真实结果（严禁编造、严禁在回复中输出任何方括号系统标签）：\n{results_summary}\n"
                "请严格依据以上真实执行结果，用符合你当前人设与语言要求的 1 句简短自然口语回复用户（若执行失败请如实告知原因，切勿谎称成功）。"
            )
            grounded = await asyncio.wait_for(
                self._llm.chat(
                    [
                        {"role": "system", "content": followup_sys},
                        {"role": "user", "content": followup_user},
                    ]
                ),
                timeout=min(self.ai_cfg.timeout_seconds, 15.0),
            )
            _, clean_grounded = parse_action_directives(grounded)
            if clean_grounded:
                return clean_grounded, action_tags_note
        except Exception as exc:
            logger.debug("Action follow-up phrasing fell back to factual summary: %s", exc)

        return fallback_spoken or cleaned_text, action_tags_note

    async def _respond_and_optionally_speak(
        self,
        *,
        scope_key: str,
        user_prompt: str,
        speaker_label: str,
        reply_fn: Any,
        speak_in_voice: bool,
        asr_elapsed_ms: float = 0.0,
        vad_silence_ms: int = 0,
        speaker_uid: str = "",
        action_ctx: BotActionContext | None = None,
    ) -> None:
        t_start = time.monotonic()
        will_speak = bool(
            speak_in_voice
            and self._tts is not None
            and self._runtime is not None
            and self._runtime.is_in_voice
        )

        # In voice mode, start pre-warming Agora immediately so it overlaps with any web search + LLM!
        turn_seq = self._speech_turn_seq
        stream_id = ""
        if will_speak and self._runtime is not None:
            self._speech_turn_seq += 1
            turn_seq = self._speech_turn_seq
            stream_id = f"ai-{turn_seq}"
            prewarm_fn = getattr(self._runtime, "prewarm_speech", None)
            if callable(prewarm_fn):
                async def _safe_prewarm() -> None:
                    try:
                        await prewarm_fn()
                    except Exception:
                        logger.debug("Prewarm speech failed (non-fatal)", exc_info=True)

                asyncio.create_task(_safe_prewarm())

        recent_ctx = self._memory.last_turn_text(scope_key)
        enable_actions = needs_bot_actions(user_prompt, recent_context=recent_ctx)

        # Optional plug-in web search (smart auto-trigger for memes/news/unknown terms; 0ms on casual chat & local bot actions)
        search_context = ""
        search_ms = 0.0
        if not _should_skip_web_search_for_bot_action(user_prompt, enable_actions=enable_actions):
            do_search, search_query = should_trigger_web_search(user_prompt, mode=self._search_mode)
        else:
            do_search, search_query = False, ""
        if do_search and search_query:
            t_search0 = time.monotonic()
            try:
                search_results = await asyncio.wait_for(
                    self._searcher.search(search_query),
                    timeout=self.ai_cfg.search.timeout_seconds + 0.5,
                )
                search_ms = (time.monotonic() - t_search0) * 1000.0
                if search_results:
                    search_context = format_search_context(search_query, search_results)
                    logger.info(
                        "[AiChatPlugin SEARCH] query=%r results=%d source=%s (%.0fms)",
                        search_query,
                        len(search_results),
                        search_results[0].source,
                        search_ms,
                    )
                else:
                    logger.info("[AiChatPlugin SEARCH] query=%r results=0 (%.0fms)", search_query, search_ms)
            except Exception as exc:
                search_ms = (time.monotonic() - t_search0) * 1000.0
                logger.debug("Web search skipped after error (%.0fms): %s", search_ms, exc)

        effective_system = self.build_system_prompt(
            speak_in_voice=speak_in_voice,
            user_prompt=user_prompt,
            search_context=search_context,
            enable_actions=enable_actions,
        )
        formatted_user = f"{speaker_label}: {user_prompt}" if speaker_label else user_prompt
        messages = self._memory.build_messages(
            scope_key,
            effective_system,
            formatted_user,
        )

        # Text-only mode: keep single-shot chat path simple and predictable.
        if not will_speak or self._tts is None or self._runtime is None:
            try:
                raw_answer = await asyncio.wait_for(
                    self._llm.chat(messages),
                    timeout=self.ai_cfg.timeout_seconds + 2.0,
                )
            except asyncio.TimeoutError:
                logger.warning("AiChatPlugin LLM request timed out")
                if reply_fn:
                    await reply_fn("⚠️ AI 思考超时了，请稍后再试。")
                return
            except Exception as exc:
                logger.warning("AiChatPlugin LLM error: %s", exc)
                if reply_fn:
                    await reply_fn(f"⚠️ AI 暂时不可用：{exc}")
                return

            answer, action_note = await self._resolve_answer_with_actions(
                raw_answer,
                user_prompt=user_prompt,
                speak_in_voice=False,
                action_ctx=action_ctx,
            )
            if not answer:
                return

            mem_entry = f"{action_note} {answer}".strip() if action_note else answer
            self._memory.record_turn(scope_key, formatted_user, mem_entry)
            if reply_fn:
                prefix = "🤖 " if not speak_in_voice else f"🤖（回「{user_prompt[:20]}」）"
                try:
                    await reply_fn(f"{prefix}{answer}")
                except Exception:
                    logger.debug("AiChatPlugin failed to send text reply", exc_info=True)
            return

        tts_engine = self._tts
        runtime = self._runtime
        can_pcm_stream = bool(
            tts_engine.supports_pcm_stream
            and callable(getattr(runtime, "start_pcm_stream", None))
            and callable(getattr(runtime, "push_pcm_chunk", None))
            and callable(getattr(runtime, "finish_pcm_stream", None))
        )

        # ---- Plan B: Cohesive Single-Pass Prosody + True CosyVoice2 Native PCM Streaming ----
        # Also used for non-PCM backends when `enable_actions=True` so [[ACTION:...]] tags are
        # always intercepted and executed BEFORE any TTS synthesis begins.
        if can_pcm_stream or enable_actions:
            t_llm0 = time.monotonic()
            answer_parts: list[str] = []

            async def _collect_stream() -> None:
                async for delta in self._llm.chat_stream(messages):
                    if delta:
                        answer_parts.append(delta)

            try:
                await asyncio.wait_for(
                    _collect_stream(),
                    timeout=self.ai_cfg.timeout_seconds + 2.0,
                )
            except asyncio.TimeoutError:
                logger.warning("AiChatPlugin LLM stream request timed out")
                if reply_fn:
                    await reply_fn("⚠️ AI 思考超时了，请稍后再试。")
                return
            except Exception as exc:
                logger.warning("AiChatPlugin LLM error: %s", exc)
                if reply_fn:
                    await reply_fn(f"⚠️ AI 暂时不可用：{exc}")
                return

            raw_answer = "".join(answer_parts).strip()
            answer, action_note = await self._resolve_answer_with_actions(
                raw_answer,
                user_prompt=user_prompt,
                speak_in_voice=True,
                action_ctx=action_ctx,
            )
            llm_total_ms = (time.monotonic() - t_llm0) * 1000.0
            if not answer:
                return

            mem_entry = f"{action_note} {answer}".strip() if action_note else answer
            self._memory.record_turn(scope_key, formatted_user, mem_entry)
            if speaker_uid:
                self._last_voice_reply_ts[speaker_uid] = time.monotonic()

            # If voice_leave just disconnected us from voice, only send the text confirmation
            if not runtime.is_in_voice:
                if reply_fn:
                    try:
                        await reply_fn(f"🤖（回「{user_prompt[:20]}」）{answer}")
                    except Exception:
                        logger.debug("AiChatPlugin failed to send post-action text reply", exc_info=True)
                return

            async def _send_text() -> None:
                if reply_fn:
                    prefix = f"🤖（回「{user_prompt[:20]}」）"
                    try:
                        await reply_fn(f"{prefix}{answer}")
                    except Exception:
                        logger.debug("AiChatPlugin failed to send text reply", exc_info=True)

            text_task = asyncio.create_task(_send_text())

            if not can_pcm_stream:
                async with self._speech_lock:
                    try:
                        audio_path, mime_type = await tts_engine.synthesize(answer)
                        await self._dispatch_speech_chunk(
                            is_first=True,
                            audio_path=audio_path,
                            mime_type=mime_type,
                            stream_id=stream_id,
                        )
                        if speaker_uid:
                            self._last_voice_reply_ts[speaker_uid] = time.monotonic()
                    except Exception as exc:
                        logger.warning("AiChatPlugin action TTS playback failed: %s", exc)
                await text_task
                return

            async with self._speech_lock:
                t_tts0 = time.monotonic()
                tts_first_ms = 0.0
                play_first_ms = 0.0
                first_audio_ms = 0.0
                pcm_chunks = 0
                started_stream = False
                try:
                    async for pcm_bytes, sr in tts_engine.synthesize_pcm_stream(answer):
                        if self._speech_turn_seq != turn_seq:
                            break
                        if not started_stream:
                            tts_first_ms = (time.monotonic() - t_tts0) * 1000.0
                            t_play0 = time.monotonic()
                            ok = await runtime.start_pcm_stream(
                                sample_rate=sr,
                                volume=self.ai_cfg.tts.volume,
                                duck_music=self.ai_cfg.tts.duck_music,
                                duck_ratio=self.ai_cfg.tts.duck_ratio,
                                stream_id=stream_id,
                            )
                            if not ok:
                                raise RuntimeError("Agora bridge failed to start PCM stream")
                            started_stream = True
                            await runtime.push_pcm_chunk(pcm_bytes, stream_id=stream_id)
                            play_first_ms = (time.monotonic() - t_play0) * 1000.0
                            first_audio_ms = asr_elapsed_ms + (time.monotonic() - t_start) * 1000.0
                        else:
                            await runtime.push_pcm_chunk(pcm_bytes, stream_id=stream_id)
                        pcm_chunks += 1

                    if started_stream:
                        await runtime.finish_pcm_stream(stream_id=stream_id)
                        tts_total_ms = (time.monotonic() - t_tts0) * 1000.0
                        if speaker_uid:
                            self._last_voice_reply_ts[speaker_uid] = time.monotonic()
                        perceived_ms = vad_silence_ms + first_audio_ms
                        logger.info(
                            "[AiChatPlugin LATENCY] mode=pcm_stream | vad_tail=%dms | asr=%.0fms | search=%.0fms | llm=%.0fms | tts_first=%.0fms | play=%.0fms | first_audio=%.0fms (perceived≈%.0fms) | tts_total=%.0fms | pcm_chunks=%d | chars=%d | lang=%s | voice=%s",
                            vad_silence_ms,
                            asr_elapsed_ms,
                            search_ms,
                            llm_total_ms,
                            tts_first_ms,
                            play_first_ms,
                            first_audio_ms,
                            perceived_ms,
                            tts_total_ms,
                            pcm_chunks,
                            len(answer),
                            self._reply_language,
                            tts_engine.active_voice,
                        )
                except asyncio.CancelledError:
                    if started_stream:
                        try:
                            await runtime.stop_speech()
                        except Exception:
                            pass
                    raise
                except Exception as exc:
                    if started_stream:
                        try:
                            await runtime.finish_pcm_stream(stream_id=stream_id)
                        except Exception:
                            pass
                        logger.warning("AiChatPlugin PCM stream interrupted: %s", exc)
                    else:
                        # Clean automatic fallback to standard synthesize() (triggers Edge-TTS if CosyVoice is down)
                        logger.warning(
                            "Primary PCM stream failed (%s); falling back to standard TTS synthesis",
                            exc,
                        )
                        try:
                            t_fb0 = time.monotonic()
                            audio_path, mime_type = await tts_engine.synthesize(answer)
                            tts_fb_ms = (time.monotonic() - t_fb0) * 1000.0
                            t_play0 = time.monotonic()
                            await self._dispatch_speech_chunk(
                                is_first=True,
                                audio_path=audio_path,
                                mime_type=mime_type,
                                stream_id=stream_id,
                            )
                            play_fb_ms = (time.monotonic() - t_play0) * 1000.0
                            first_fb_ms = asr_elapsed_ms + (time.monotonic() - t_start) * 1000.0
                            if speaker_uid:
                                self._last_voice_reply_ts[speaker_uid] = time.monotonic()
                            logger.info(
                                "[AiChatPlugin LATENCY] mode=fallback | vad_tail=%dms | asr=%.0fms | llm=%.0fms | tts=%.0fms | play=%.0fms | first_audio=%.0fms (perceived≈%.0fms) | chars=%d | lang=%s | voice=%s",
                                vad_silence_ms,
                                asr_elapsed_ms,
                                llm_total_ms,
                                tts_fb_ms,
                                play_fb_ms,
                                first_fb_ms,
                                vad_silence_ms + first_fb_ms,
                                len(answer),
                                self._reply_language,
                                tts_engine.active_voice,
                            )
                        except Exception as fb_exc:
                            logger.warning(
                                "AiChatPlugin TTS fallback playback failed (music unaffected): %s",
                                fb_exc,
                            )

            await text_task
            return

        # ---- Non-PCM backends (Edge-TTS / OpenAI TTS): strong-sentence pipelined TTS ----
        tts_queue: asyncio.Queue[tuple[int, str, asyncio.Task[tuple[Any, str, float]]] | None] = asyncio.Queue()
        pending_tts_tasks: list[asyncio.Task[Any]] = []
        metrics: dict[str, Any] = {
            "llm_first_ms": 0.0,
            "tts_first_ms": 0.0,
            "play_first_ms": 0.0,
            "first_audio_ms": 0.0,
            "chunks": 0,
        }

        async def _timed_tts(sentence: str) -> tuple[Any, str, float]:
            t_tts0 = time.monotonic()
            path, mime = await tts_engine.synthesize(sentence)
            return path, mime, (time.monotonic() - t_tts0) * 1000.0

        async def _playback_worker() -> None:
            async with self._speech_lock:
                while True:
                    item = await tts_queue.get()
                    if item is None:
                        break
                    idx, _sentence, tts_task = item
                    if self._speech_turn_seq != turn_seq:
                        if not tts_task.done():
                            tts_task.cancel()
                        continue
                    try:
                        audio_path, mime_type, tts_ms = await tts_task
                        if self._speech_turn_seq != turn_seq:
                            continue
                        t_play0 = time.monotonic()
                        await self._dispatch_speech_chunk(
                            is_first=(idx == 0),
                            audio_path=audio_path,
                            mime_type=mime_type,
                            stream_id=stream_id,
                        )
                        play_ms = (time.monotonic() - t_play0) * 1000.0
                        if idx == 0:
                            metrics["tts_first_ms"] = tts_ms
                            metrics["play_first_ms"] = play_ms
                            metrics["first_audio_ms"] = asr_elapsed_ms + (time.monotonic() - t_start) * 1000.0
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning("AiChatPlugin TTS playback failed (chunk=%d, music unaffected): %s", idx, exc)

        worker_task = asyncio.create_task(_playback_worker())
        splitter = SentenceStreamBuffer(split_first_comma=False)
        answer_parts_non_pcm: list[str] = []
        chunk_idx = 0
        t_llm0 = time.monotonic()

        def _submit_sentence(sentence: str) -> None:
            nonlocal chunk_idx
            if not sentence or self._speech_turn_seq != turn_seq:
                return
            if chunk_idx == 0:
                metrics["llm_first_ms"] = (time.monotonic() - t_llm0) * 1000.0
            task = asyncio.create_task(_timed_tts(sentence))
            pending_tts_tasks.append(task)
            tts_queue.put_nowait((chunk_idx, sentence, task))
            chunk_idx += 1
            metrics["chunks"] = chunk_idx

        async def _consume_llm_stream() -> None:
            async for delta in self._llm.chat_stream(messages):
                if not delta:
                    continue
                answer_parts_non_pcm.append(delta)
                for sentence in splitter.push(delta):
                    _submit_sentence(sentence)
            for rem in splitter.flush():
                _submit_sentence(rem)

        try:
            await asyncio.wait_for(
                _consume_llm_stream(),
                timeout=self.ai_cfg.timeout_seconds + 2.0,
            )
        except asyncio.TimeoutError:
            logger.warning("AiChatPlugin LLM stream request timed out")
            for t in pending_tts_tasks:
                if not t.done():
                    t.cancel()
            tts_queue.put_nowait(None)
            await worker_task
            if not answer_parts_non_pcm and reply_fn:
                await reply_fn("⚠️ AI 思考超时了，请稍后再试。")
            return
        except Exception as exc:
            logger.warning("AiChatPlugin LLM error: %s", exc)
            for t in pending_tts_tasks:
                if not t.done():
                    t.cancel()
            tts_queue.put_nowait(None)
            await worker_task
            if not answer_parts_non_pcm and reply_fn:
                await reply_fn(f"⚠️ AI 暂时不可用：{exc}")
            return

        llm_total_ms = (time.monotonic() - t_llm0) * 1000.0
        tts_queue.put_nowait(None)

        answer = "".join(answer_parts_non_pcm).strip()
        if not answer:
            await worker_task
            return

        self._memory.record_turn(scope_key, formatted_user, answer)
        if speaker_uid:
            self._last_voice_reply_ts[speaker_uid] = time.monotonic()

        if reply_fn:
            prefix = f"🤖（回「{user_prompt[:20]}」）"
            try:
                await reply_fn(f"{prefix}{answer}")
            except Exception:
                logger.debug("AiChatPlugin failed to send text reply", exc_info=True)

        await worker_task
        if speaker_uid:
            self._last_voice_reply_ts[speaker_uid] = time.monotonic()

        if metrics["chunks"] > 0 and metrics["first_audio_ms"] > 0:
            perceived_ms = vad_silence_ms + metrics["first_audio_ms"]
            active_voice = self._tts.active_voice if self._tts is not None else ""
            logger.info(
                "[AiChatPlugin LATENCY] mode=sentence_queue | vad_tail=%dms | asr=%.0fms | llm_first=%.0fms | tts_first=%.0fms | play=%.0fms | first_audio=%.0fms (perceived≈%.0fms) | llm_total=%.0fms | chunks=%d | chars=%d | lang=%s | voice=%s",
                vad_silence_ms,
                asr_elapsed_ms,
                metrics["llm_first_ms"],
                metrics["tts_first_ms"],
                metrics["play_first_ms"],
                metrics["first_audio_ms"],
                perceived_ms,
                llm_total_ms,
                metrics["chunks"],
                len(answer),
                self._reply_language,
                active_voice,
            )

    def _spawn(self, coro: Any, *, name: str) -> None:
        async def _guarded() -> None:
            try:
                await coro
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Isolated background error in AiChatPlugin (%s)", name)

        task = asyncio.create_task(_guarded(), name=name)
        self._inflight_tasks.add(task)
        task.add_done_callback(self._inflight_tasks.discard)
