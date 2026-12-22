"""Text chat command parser for Oopz channels."""

from __future__ import annotations

import re

from oopz_mus.models import CommandAction, ParsedCommand, QueueMode

_PREFIX_RE = re.compile(r"^[/!！.．]\s*(\S+)(?:\s+(.*))?$", re.DOTALL)
_SELECT_RE = re.compile(r"^(?:选|选择|选歌|播放第)?\s*([1-9]|1[0-9]|20)\s*(?:号|首)?$")
_DIRECT_CN_QUERY_RE = re.compile(
    r"^(点歌|点一首|播放歌单|导入歌单|歌单导入|合集|播放|放歌|放一首|来一首|插播|搜歌|搜索|查歌|移除|删除|音量|模式|循环|语音点歌|进房|加入语音频道|跳转|空降|进度|快进|后退|倒退)\s*(.*)$",
    re.DOTALL,
)

_EXACT_CN_COMMANDS: dict[str, CommandAction] = {
    "切歌": CommandAction.SKIP,
    "下一首": CommandAction.SKIP,
    "换一首": CommandAction.SKIP,
    "跳过": CommandAction.SKIP,
    "暂停": CommandAction.PAUSE,
    "暂停播放": CommandAction.PAUSE,
    "继续": CommandAction.RESUME,
    "继续播放": CommandAction.RESUME,
    "恢复": CommandAction.RESUME,
    "恢复播放": CommandAction.RESUME,
    "停止": CommandAction.STOP,
    "停止播放": CommandAction.STOP,
    "歌单": CommandAction.QUEUE,
    "队列": CommandAction.QUEUE,
    "播放列表": CommandAction.QUEUE,
    "清空": CommandAction.CLEAR,
    "清空队列": CommandAction.CLEAR,
    "清空歌单": CommandAction.CLEAR,
    "当前播放": CommandAction.NOW_PLAYING,
    "正在播放": CommandAction.NOW_PLAYING,
    "进房": CommandAction.JOIN,
    "加入语音": CommandAction.JOIN,
    "退房": CommandAction.LEAVE,
    "离开语音": CommandAction.LEAVE,
    "退出语音": CommandAction.LEAVE,
    "帮助": CommandAction.HELP,
    "点歌帮助": CommandAction.HELP,
    "大声点": CommandAction.VOLUME_UP,
    "音量加": CommandAction.VOLUME_UP,
    "小声点": CommandAction.VOLUME_DOWN,
    "音量减": CommandAction.VOLUME_DOWN,
}


def parse_text_command(
    text: str,
    *,
    has_active_search: bool = False,
) -> ParsedCommand | None:
    """Parse a text message from Oopz into a ParsedCommand, or None if not a command."""
    raw = (text or "").strip()
    if not raw:
        return None

    # Allow bare numeric selection (1..20) when user has an active /search list
    if has_active_search:
        sel = _SELECT_RE.match(raw)
        if sel:
            return ParsedCommand(
                action=CommandAction.SELECT,
                int_arg=int(sel.group(1)),
                source="text",
                raw_text=raw,
            )

    # Exact Chinese standalone commands
    if raw in _EXACT_CN_COMMANDS:
        return ParsedCommand(
            action=_EXACT_CN_COMMANDS[raw],
            source="text",
            raw_text=raw,
        )

    # Slash / bang prefix commands: /play 晴天, !skip, /vol 60
    match = _PREFIX_RE.match(raw)
    if match:
        cmd = match.group(1).lower()
        arg = (match.group(2) or "").strip()
        return _dispatch_prefixed_command(cmd, arg, raw)

    # Natural Chinese prefix commands without slash: 点歌 晴天 / 音量 50 / 搜歌 稻香
    cn_match = _DIRECT_CN_QUERY_RE.match(raw)
    if cn_match:
        keyword = cn_match.group(1)
        arg = (cn_match.group(2) or "").strip()
        return _dispatch_cn_prefix_command(keyword, arg, raw)

    return None


def _dispatch_prefixed_command(cmd: str, arg: str, raw: str) -> ParsedCommand | None:
    if cmd in {"play", "p", "点歌", "播放"}:
        if not arg:
            return ParsedCommand(action=CommandAction.HELP, source="text", raw_text=raw)
        return ParsedCommand(action=CommandAction.PLAY, query=arg, source="text", raw_text=raw)

    if cmd in {"playnext", "pn", "nextplay", "插播"}:
        if not arg:
            return ParsedCommand(action=CommandAction.HELP, source="text", raw_text=raw)
        return ParsedCommand(action=CommandAction.PLAY_NEXT, query=arg, source="text", raw_text=raw)

    if cmd in {"playlist", "pl", "album", "fav", "合集", "导入歌单", "播放歌单"}:
        if not arg:
            return ParsedCommand(action=CommandAction.HELP, source="text", raw_text=raw)
        return ParsedCommand(action=CommandAction.PLAYLIST, query=arg, source="text", raw_text=raw)

    if cmd in {"seek", "jump", "goto", "跳转", "空降", "进度"}:
        return _parse_seek_arg(arg, raw)

    if cmd in {"ff", "forward", "快进"}:
        sec = parse_timestamp_seconds(arg) if arg else 15
        if sec is None:
            return None
        return ParsedCommand(action=CommandAction.SEEK_RELATIVE, int_arg=abs(sec), source="text", raw_text=raw)

    if cmd in {"rw", "rewind", "back", "后退", "倒退"}:
        sec = parse_timestamp_seconds(arg) if arg else 15
        if sec is None:
            return None
        return ParsedCommand(action=CommandAction.SEEK_RELATIVE, int_arg=-abs(sec), source="text", raw_text=raw)

    if cmd in {"search", "s", "搜歌", "搜索"}:
        if not arg:
            return ParsedCommand(action=CommandAction.HELP, source="text", raw_text=raw)
        return ParsedCommand(action=CommandAction.SEARCH, query=arg, source="text", raw_text=raw)

    if cmd in {"select", "pick", "选"}:
        idx = _parse_positive_int(arg)
        if idx is None:
            return None
        return ParsedCommand(action=CommandAction.SELECT, int_arg=idx, source="text", raw_text=raw)

    if cmd in {"skip", "next", "n", "切歌", "下一首"}:
        return ParsedCommand(action=CommandAction.SKIP, source="text", raw_text=raw)

    if cmd in {"pause", "暂停"}:
        return ParsedCommand(action=CommandAction.PAUSE, source="text", raw_text=raw)

    if cmd in {"resume", "unpause", "继续", "恢复"}:
        return ParsedCommand(action=CommandAction.RESUME, source="text", raw_text=raw)

    if cmd in {"stop", "停止"}:
        return ParsedCommand(action=CommandAction.STOP, source="text", raw_text=raw)

    if cmd in {"list", "queue", "q", "歌单", "队列"}:
        return ParsedCommand(action=CommandAction.QUEUE, source="text", raw_text=raw)

    if cmd in {"remove", "rm", "del", "移除", "删除"}:
        idx = _parse_positive_int(arg)
        if idx is None:
            return None
        return ParsedCommand(action=CommandAction.REMOVE, int_arg=idx, source="text", raw_text=raw)

    if cmd in {"clear", "清空"}:
        return ParsedCommand(action=CommandAction.CLEAR, source="text", raw_text=raw)

    if cmd in {"np", "now", "nowplaying", "当前"}:
        return ParsedCommand(action=CommandAction.NOW_PLAYING, source="text", raw_text=raw)

    if cmd in {"vol", "volume", "v", "音量"}:
        return _parse_volume_arg(arg, raw)

    if cmd in {"mode", "loop", "模式", "循环"}:
        mode = QueueMode.parse(arg) if arg else None
        return ParsedCommand(action=CommandAction.MODE, mode_arg=mode, query=arg, source="text", raw_text=raw)

    if cmd in {"join", "connect", "进房"}:
        return ParsedCommand(action=CommandAction.JOIN, query=arg, source="text", raw_text=raw)

    if cmd in {"leave", "disconnect", "dc", "退房"}:
        return ParsedCommand(action=CommandAction.LEAVE, source="text", raw_text=raw)

    if cmd in {"voice", "asr", "语音", "语音点歌"}:
        toggle = _parse_bool_toggle(arg)
        return ParsedCommand(action=CommandAction.VOICE_TOGGLE, bool_arg=toggle, source="text", raw_text=raw)

    if cmd in {"help", "h", "帮助", "menu"}:
        return ParsedCommand(action=CommandAction.HELP, source="text", raw_text=raw)

    return None


def _dispatch_cn_prefix_command(keyword: str, arg: str, raw: str) -> ParsedCommand | None:
    if keyword in {"点歌", "点一首", "播放", "放歌", "放一首", "来一首"}:
        if not arg:
            return None
        return ParsedCommand(action=CommandAction.PLAY, query=arg, source="text", raw_text=raw)

    if keyword == "插播":
        if not arg:
            return None
        return ParsedCommand(action=CommandAction.PLAY_NEXT, query=arg, source="text", raw_text=raw)

    if keyword in {"播放歌单", "导入歌单", "歌单导入", "合集"}:
        if not arg:
            return None
        return ParsedCommand(action=CommandAction.PLAYLIST, query=arg, source="text", raw_text=raw)

    if keyword in {"跳转", "空降", "进度"}:
        return _parse_seek_arg(arg, raw)

    if keyword == "快进":
        sec = parse_timestamp_seconds(arg) if arg else 15
        if sec is None:
            return None
        return ParsedCommand(action=CommandAction.SEEK_RELATIVE, int_arg=abs(sec), source="text", raw_text=raw)

    if keyword in {"后退", "倒退"}:
        sec = parse_timestamp_seconds(arg) if arg else 15
        if sec is None:
            return None
        return ParsedCommand(action=CommandAction.SEEK_RELATIVE, int_arg=-abs(sec), source="text", raw_text=raw)

    if keyword in {"搜歌", "搜索", "查歌"}:
        if not arg:
            return None
        return ParsedCommand(action=CommandAction.SEARCH, query=arg, source="text", raw_text=raw)

    if keyword in {"移除", "删除"}:
        idx = _parse_positive_int(arg)
        if idx is None:
            return None
        return ParsedCommand(action=CommandAction.REMOVE, int_arg=idx, source="text", raw_text=raw)

    if keyword == "音量":
        return _parse_volume_arg(arg, raw)

    if keyword in {"模式", "循环"}:
        mode = QueueMode.parse(arg) if arg else None
        return ParsedCommand(action=CommandAction.MODE, mode_arg=mode, query=arg, source="text", raw_text=raw)

    if keyword == "语音点歌":
        toggle = _parse_bool_toggle(arg)
        return ParsedCommand(action=CommandAction.VOICE_TOGGLE, bool_arg=toggle, source="text", raw_text=raw)

    if keyword in {"进房", "加入语音频道"}:
        return ParsedCommand(action=CommandAction.JOIN, query=arg, source="text", raw_text=raw)

    return None


def _parse_positive_int(text: str) -> int | None:
    cleaned = text.strip().lstrip("#").lstrip("第").rstrip("首号")
    if cleaned.isdigit():
        val = int(cleaned)
        if val >= 1:
            return val
    return None


def _parse_volume_arg(arg: str, raw: str) -> ParsedCommand | None:
    norm = arg.strip().lower().rstrip("%")
    if norm in {"+", "up", "高", "大", "大声", "加"}:
        return ParsedCommand(action=CommandAction.VOLUME_UP, source="text", raw_text=raw)
    if norm in {"-", "down", "低", "小", "小声", "减"}:
        return ParsedCommand(action=CommandAction.VOLUME_DOWN, source="text", raw_text=raw)
    if norm.isdigit():
        return ParsedCommand(
            action=CommandAction.VOLUME_SET,
            int_arg=max(0, min(100, int(norm))),
            source="text",
            raw_text=raw,
        )
    return None


def _parse_bool_toggle(arg: str) -> bool | None:
    norm = arg.strip().lower()
    if norm in {"on", "1", "true", "open", "start", "开", "开启", "打开"}:
        return True
    if norm in {"off", "0", "false", "close", "stop", "关", "关闭"}:
        return False
    return None


def parse_timestamp_seconds(text: str) -> int | None:
    """Parse '90', '90s', '1:30', '1:05:20', '2分30秒', '1小时2分' into total seconds."""
    cleaned = (text or "").strip().replace("：", ":").lower()
    if not cleaned:
        return None

    # Colon format: MM:SS or HH:MM:SS
    if ":" in cleaned:
        parts = cleaned.split(":")
        if len(parts) in {2, 3} and all(p.isdigit() for p in parts):
            nums = [int(p) for p in parts]
            if len(nums) == 2:
                return nums[0] * 60 + nums[1]
            return nums[0] * 3600 + nums[1] * 60 + nums[2]
        return None

    # Pure integer seconds (with optional 's' / '秒')
    bare = re.sub(r"(?:秒钟|秒|sec|s)$", "", cleaned).strip()
    if bare.isdigit():
        return int(bare)

    # Chinese / English unit mix: e.g. 1小时20分30秒 / 2分30秒 / 3m20s
    unit_re = re.fullmatch(
        r"(?:(\d+)\s*(?:小时|时|h))?\s*(?:(\d+)\s*(?:分钟|分|m))?\s*(?:(\d+)\s*(?:秒钟|秒|s)?)?",
        cleaned,
    )
    if unit_re and any(unit_re.groups()):
        h = int(unit_re.group(1) or 0)
        m = int(unit_re.group(2) or 0)
        s = int(unit_re.group(3) or 0)
        return h * 3600 + m * 60 + s

    return None


def _parse_seek_arg(arg: str, raw: str) -> ParsedCommand | None:
    cleaned = (arg or "").strip()
    if not cleaned:
        return None
    if cleaned.startswith(("+", "-")):
        sign = 1 if cleaned[0] == "+" else -1
        sec = parse_timestamp_seconds(cleaned[1:])
        if sec is None:
            return None
        return ParsedCommand(
            action=CommandAction.SEEK_RELATIVE,
            int_arg=sign * sec,
            source="text",
            raw_text=raw,
        )
    sec = parse_timestamp_seconds(cleaned)
    if sec is None:
        return None
    return ParsedCommand(
        action=CommandAction.SEEK,
        int_arg=sec,
        source="text",
        raw_text=raw,
    )
