"""Voice ASR transcript parser with wake-word filtering and Chinese numeral support."""

from __future__ import annotations

import re
from collections.abc import Sequence

from oopz_mus.models import CommandAction, ParsedCommand, QueueMode

# SenseVoice emits special tags such as <|zh|><|NEUTRAL|><|Speech|><|woitn|>
_SENSEVOICE_TAG_RE = re.compile(r"<\|[^|]+\|>")
_PUNCT_RE = re.compile(r"[，。！？、,.!?;；:：\"'“”‘’（）()【】\[\]~～·`]+")
_POLITE_LEAD_RE = re.compile(r"^(?:请|麻烦|帮我|给我|帮忙|快|赶紧|现在|立刻|马上|稍微|把|将|音乐|歌曲|声音|音量)+\s*")

_PLAY_NEXT_RE = re.compile(
    r"^(?:插播|优先播放|下一首放|下一首播|下一首听)(?:一首|首|一下|个)?\s*(.+)$"
)
_PLAY_RE = re.compile(
    r"^(?:播放|放一首|放首|点一首|点首|点歌|来一首|来首|我想听|我要听|听一首|听一下|唱一首|放一下|放个|来个)(?:歌曲|歌)?\s*(.+)$"
)
_VOL_SET_RE = re.compile(
    r"(?:音量|声音)(?:调到|调成|设为|设置为|改成|调至|到|为)?\s*([0-9一二两三四五六七八九十百零〇]+)\s*(?:%|百分之)?$"
)
_VOL_UP_RE = re.compile(
    r"(?:大声一点|大声点|声音大一点|声音大点|音量调大|音量大一点|调大音量|声音放大|加点音量|音量加)"
)
_VOL_DOWN_RE = re.compile(
    r"(?:小声一点|小声点|声音小一点|声音小点|音量调小|音量小一点|调小音量|声音放小|轻一点|音量减)"
)
_SEEK_REL_RE = re.compile(
    r"(快进|前进|往后跳|后退|倒退|往前跳)\s*([0-9一二两三四五六七八九十百零〇]+)?\s*(分钟|分|秒钟|秒)?"
)
_SEEK_ABS_RE = re.compile(
    r"(?:跳到|跳转到|空降到|空降|进度到|进度调到)\s*第?\s*(?:([0-9一二两三四五六七八九十百零〇]+)\s*(?:小时|时))?\s*(?:([0-9一二两三四五六七八九十百零〇]+)\s*(?:分钟|分))?\s*(?:([0-9一二两三四五六七八九十百零〇]+)\s*(?:秒钟|秒)?)?"
)
_DIRECT_REQUEST_RE = re.compile(r"^(?:点歌|点一首|点首)\s*(.+)$")

_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}


def clean_asr_text(text: str) -> str:
    """Strip SenseVoice tags, punctuation, and collapse whitespace."""
    cleaned = _SENSEVOICE_TAG_RE.sub("", text or "")
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def parse_chinese_number(token: str) -> int | None:
    """Parse Arabic or simple Chinese numerals (0..100) such as '50', '五十', '三十五', '一百'."""
    t = token.strip()
    if not t:
        return None
    if t.isdigit():
        return int(t)
    if t == "一百" or t == "百":
        return 100
    if t in _CN_DIGITS:
        return _CN_DIGITS[t]
    if "十" in t:
        parts = t.split("十", 1)
        tens = 1 if parts[0] == "" else _CN_DIGITS.get(parts[0])
        ones = 0 if parts[1] == "" else _CN_DIGITS.get(parts[1])
        if tens is not None and ones is not None:
            return tens * 10 + ones
    return None


class VoiceCommandParser:
    """Extracts music commands from ASR transcripts using wake-word gating."""

    def __init__(
        self,
        *,
        wake_words: Sequence[str] = ("小欧", "小偶", "晓欧", "小o", "机器人", "点歌台"),
        require_wake_word: bool = True,
        allow_direct_request_prefix: bool = True,
    ) -> None:
        # Sort longest first so "小欧点歌" matches before "小欧"
        self.wake_words = sorted(
            [w.strip() for w in wake_words if w.strip()],
            key=len,
            reverse=True,
        )
        self.require_wake_word = require_wake_word
        self.allow_direct_request_prefix = allow_direct_request_prefix

    def parse(self, raw_transcript: str) -> ParsedCommand | None:
        cleaned = clean_asr_text(raw_transcript)
        if not cleaned:
            return None

        command_body = self._extract_after_wake_word(cleaned)

        if command_body is None:
            if not self.require_wake_word:
                command_body = cleaned
            elif self.allow_direct_request_prefix:
                direct = _DIRECT_REQUEST_RE.match(cleaned)
                if direct:
                    query = _strip_trailing_fillers(direct.group(1))
                    if query:
                        return ParsedCommand(
                            action=CommandAction.PLAY,
                            query=query,
                            source="voice",
                            raw_text=cleaned,
                        )
                return None
            else:
                return None

        if not command_body:
            return None

        return self._parse_body(command_body, cleaned)

    def _extract_after_wake_word(self, cleaned: str) -> str | None:
        lower = cleaned.lower()
        for wake in self.wake_words:
            w_lower = wake.lower()
            idx = lower.find(w_lower)
            if idx != -1:
                # Allow short leading interjections ("喂 小欧 播放晴天" / "嗨 小欧 切歌")
                if idx <= 4:
                    return cleaned[idx + len(wake) :].strip()
        return None

    def _parse_body(self, body: str, raw_cleaned: str) -> ParsedCommand | None:
        compact = body.replace(" ", "")

        # Playback controls (check specific control phrases before play patterns)
        if any(k in compact for k in ("单曲循环", "循环这首", "单曲播放")):
            return ParsedCommand(
                action=CommandAction.MODE,
                mode_arg=QueueMode.LOOP_ONE,
                source="voice",
                raw_text=raw_cleaned,
            )
        if any(k in compact for k in ("列表循环", "全部循环", "循环播放")):
            return ParsedCommand(
                action=CommandAction.MODE,
                mode_arg=QueueMode.LOOP_ALL,
                source="voice",
                raw_text=raw_cleaned,
            )
        if any(k in compact for k in ("随机播放", "随便放", "打乱播放")):
            return ParsedCommand(
                action=CommandAction.MODE,
                mode_arg=QueueMode.SHUFFLE,
                source="voice",
                raw_text=raw_cleaned,
            )
        if any(k in compact for k in ("顺序播放", "取消循环", "正常播放")):
            return ParsedCommand(
                action=CommandAction.MODE,
                mode_arg=QueueMode.SEQUENTIAL,
                source="voice",
                raw_text=raw_cleaned,
            )

        # Volume controls
        vol_match = _VOL_SET_RE.search(compact)
        if vol_match:
            val = parse_chinese_number(vol_match.group(1))
            if val is not None:
                return ParsedCommand(
                    action=CommandAction.VOLUME_SET,
                    int_arg=max(0, min(100, val)),
                    source="voice",
                    raw_text=raw_cleaned,
                )

        if _VOL_UP_RE.search(compact):
            return ParsedCommand(action=CommandAction.VOLUME_UP, source="voice", raw_text=raw_cleaned)
        if _VOL_DOWN_RE.search(compact):
            return ParsedCommand(action=CommandAction.VOLUME_DOWN, source="voice", raw_text=raw_cleaned)

        # Seek controls (relative and absolute)
        rel_match = _SEEK_REL_RE.search(compact)
        if rel_match:
            direction = -1 if rel_match.group(1) in {"后退", "倒退", "往前跳"} else 1
            amount = parse_chinese_number(rel_match.group(2) or "") if rel_match.group(2) else 15
            if amount is not None and amount > 0:
                unit = rel_match.group(3) or "秒"
                seconds = amount * 60 if unit in {"分", "分钟"} else amount
                return ParsedCommand(
                    action=CommandAction.SEEK_RELATIVE,
                    int_arg=direction * seconds,
                    source="voice",
                    raw_text=raw_cleaned,
                )

        abs_match = _SEEK_ABS_RE.search(compact)
        if abs_match and any(abs_match.groups()):
            h = parse_chinese_number(abs_match.group(1) or "") if abs_match.group(1) else 0
            m = parse_chinese_number(abs_match.group(2) or "") if abs_match.group(2) else 0
            s = parse_chinese_number(abs_match.group(3) or "") if abs_match.group(3) else 0
            if h is not None and m is not None and s is not None:
                total_sec = h * 3600 + m * 60 + s
                if total_sec >= 0:
                    return ParsedCommand(
                        action=CommandAction.SEEK,
                        int_arg=total_sec,
                        source="voice",
                        raw_text=raw_cleaned,
                    )

        # Queue & room controls
        if any(k in compact for k in ("退房", "离开语音", "退出语音", "离开频道", "出去吧", "下线")):
            return ParsedCommand(action=CommandAction.LEAVE, source="voice", raw_text=raw_cleaned)

        if any(k in compact for k in ("清空歌单", "清空队列", "清空列表", "停止播放", "别放了", "别唱了", "关掉音乐", "关闭音乐")):
            return ParsedCommand(action=CommandAction.STOP, source="voice", raw_text=raw_cleaned)

        if any(k in compact for k in ("下一首", "切歌", "换一首", "换首歌", "跳过这首", "跳过")):
            # Guard against "下一首放晴天" which should be PLAY_NEXT
            if not _PLAY_NEXT_RE.match(_strip_leading_polite(body)):
                return ParsedCommand(action=CommandAction.SKIP, source="voice", raw_text=raw_cleaned)

        if any(k in compact for k in ("暂停", "停一下", "先停一下", "先别放")):
            return ParsedCommand(action=CommandAction.PAUSE, source="voice", raw_text=raw_cleaned)

        if any(k in compact for k in ("继续播放", "继续放", "恢复播放", "接着放", "继续")) and len(compact) <= 6:
            return ParsedCommand(action=CommandAction.RESUME, source="voice", raw_text=raw_cleaned)

        if any(k in compact for k in ("查看歌单", "播放列表", "队列", "还有什么歌")):
            return ParsedCommand(action=CommandAction.QUEUE, source="voice", raw_text=raw_cleaned)

        if any(k in compact for k in ("这首歌叫什么", "当前播放", "正在放什么", "什么歌")):
            return ParsedCommand(action=CommandAction.NOW_PLAYING, source="voice", raw_text=raw_cleaned)

        # Song request patterns
        trimmed = _strip_leading_polite(body)
        m_next = _PLAY_NEXT_RE.match(trimmed)
        if m_next:
            query = _strip_trailing_fillers(m_next.group(1))
            if query:
                return ParsedCommand(
                    action=CommandAction.PLAY_NEXT,
                    query=query,
                    source="voice",
                    raw_text=raw_cleaned,
                )

        m_play = _PLAY_RE.match(trimmed)
        if m_play:
            query = _strip_trailing_fillers(m_play.group(1))
            if query:
                return ParsedCommand(
                    action=CommandAction.PLAY,
                    query=query,
                    source="voice",
                    raw_text=raw_cleaned,
                )

        return None


def _strip_leading_polite(text: str) -> str:
    return _POLITE_LEAD_RE.sub("", text.strip()).strip()


def _strip_trailing_fillers(query: str) -> str:
    cleaned = re.sub(r"\s*(?:吧|啊|呀|好吗|行吗|谢谢|感谢|谢谢啦|谢谢你)$", "", query.strip())
    return cleaned.strip()
