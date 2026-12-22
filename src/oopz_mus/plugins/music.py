"""Isolated Music Plugin (priority=10) handling text/voice song requests and Bilibili playback."""

from __future__ import annotations

import logging
import time
from typing import Any

from oopz_mus.config import AppConfig
from oopz_mus.core.plugin import (
    BotActionContext,
    BotActionResult,
    BotPlugin,
    BotRuntime,
    TextMessageContext,
    VoiceTranscriptContext,
)
from oopz_mus.models import CommandAction, ParsedCommand, QueueMode, SearchSession, Track
from oopz_mus.parser.text_parser import parse_text_command, parse_timestamp_seconds
from oopz_mus.parser.voice_parser import VoiceCommandParser
from oopz_mus.player.controller import MusicPlayerController
from oopz_mus.sources.bilibili import (
    BilibiliSource,
    extract_direct_bilibili_ref,
    extract_favorite_id,
    has_explicit_page_param,
)
from oopz_mus.sources.cache import AudioCache

logger = logging.getLogger(__name__)


def format_seconds(sec: float) -> str:
    total = max(0, int(sec))
    minutes, seconds = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


class MusicPlugin(BotPlugin):
    """Self-contained music player plugin isolated from AI chat and other features."""

    name = "music"
    priority = 10

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.enabled = True
        self.cache = AudioCache(
            config.music.cache_dir,
            max_size_mb=config.music.max_cache_mb,
        )
        self.source = BilibiliSource(
            config.music.bilibili,
            self.cache,
            max_duration_seconds=config.music.max_duration_seconds,
        )
        self._voice_parser = VoiceCommandParser(
            wake_words=config.asr.wake_words,
            require_wake_word=config.asr.require_wake_word,
            allow_direct_request_prefix=config.asr.allow_direct_request_prefix,
        )
        self._runtime: BotRuntime | None = None
        self.player: MusicPlayerController | None = None
        self._search_sessions: dict[tuple[str, str, str], SearchSession] = {}
        self._voice_last_trigger: dict[str, float] = {}

    async def start(self, runtime: BotRuntime) -> None:
        self._runtime = runtime
        self.player = MusicPlayerController(
            self.config,
            source=self.source,
            voice=runtime.voice_service,
            media_server=runtime.media_server,
            on_track_started=self._on_track_started,
            on_track_failed=self._on_track_failed,
        )

    async def stop(self) -> None:
        if self.player is not None:
            try:
                await self.player.stop()
            except Exception:
                logger.debug("Error stopping music player during shutdown", exc_info=True)
        await self.source.close()

    async def on_voice_joined(self, area: str, channel: str) -> None:
        if self.player is not None and self._runtime is not None:
            self.player.mark_voice_joined(area, channel)
            try:
                await self._runtime.voice_service.set_volume(self.player.volume)
            except Exception:
                logger.debug("Failed to apply initial music volume on voice join", exc_info=True)

    async def on_voice_left(self) -> None:
        if self.player is not None:
            await self.player.stop()
            self.player.mark_voice_left()

    async def on_playback_event(self, payload: dict[str, Any]) -> None:
        if self.player is not None:
            await self.player.handle_playback_event(payload)

    def help_section(self) -> str:
        wakes = " / ".join(self.config.asr.wake_words[:3]) if self.config.asr.wake_words else "小欧"
        asr_ready = bool(self._runtime and self._runtime.asr_ready)
        asr_status = "已启用" if asr_ready else "未启用（缺少本地模型或依赖）"
        return "\n".join(
            [
                "【打字点歌】",
                "• /play <歌名/BV号/B站链接> 或 点歌 <歌名>：搜歌/直链播放（支持长歌单视频与多P自动展开）",
                "• /playlist <BV号/合集链接/收藏夹链接> 或 播放歌单 <链接>：整张多P/合集/收藏夹导入队列",
                "• /playnext <歌名> 或 插播 <歌名>：插入到下一首播放",
                "• /search <关键词> 或 搜歌 <关键词>：列出前5首，回复数字 1-5 选歌",
                "• /seek <分:秒/+30/-15> (空降/快进/后退) | /skip (切歌) | /pause | /resume | /stop",
                "• /list (歌单) | /np (当前播放) | /remove <序号> | /clear (清空)",
                "• /vol <0-100> (音量) | /mode <顺序/单曲/列表/随机>",
                "• /join [语音频道ID] (进房) | /leave (退房) | /voice <on/off>",
                f"【语音点歌】（状态：{asr_status}，唤醒词：{wakes}）",
                "• 「小欧 播放晴天」 / 「点歌 稻香」 / 「小欧 切歌」 / 「小欧 暂停/继续」",
                "• 「小欧 快进三十秒」 / 「小欧 跳到两分三十秒」 / 「小欧 音量五十」",
            ]
        )

    async def on_text_message(self, ctx: TextMessageContext) -> bool:
        session_key = (ctx.area, ctx.channel, ctx.sender_id)
        active_session = self._get_valid_search_session(session_key)

        cmd = parse_text_command(ctx.text, has_active_search=active_session is not None)
        if cmd is None:
            return False

        async def reply(msg: str) -> None:
            if ctx.reply is not None:
                await ctx.reply(msg)

        await self._execute_command(
            cmd,
            area=ctx.area,
            text_channel=ctx.channel,
            requester_id=ctx.sender_id,
            requester_name=ctx.sender_name,
            reply_fn=reply,
            search_session=active_session,
            search_session_key=session_key,
        )
        return True

    async def on_voice_transcript(self, ctx: VoiceTranscriptContext) -> bool:
        cmd = self._voice_parser.parse(ctx.raw_transcript)
        if cmd is None:
            return False

        now = time.monotonic()
        cooldown = self.config.asr.vad.user_cooldown_seconds
        last_ts = self._voice_last_trigger.get(ctx.speaker_uid, 0.0)
        if cooldown > 0 and (now - last_ts) < cooldown:
            logger.debug("[MusicPlugin] Voice command ignored due to cooldown uid=%s", ctx.speaker_uid)
            return True

        self._voice_last_trigger[ctx.speaker_uid] = now
        logger.info(
            "[MusicPlugin VOICE] uid=%s action=%s query=%r raw=%r",
            ctx.speaker_uid,
            cmd.action.value,
            cmd.query,
            cmd.raw_text,
        )

        if self.player is not None:
            await self.player.duck_temporarily()

        async def announce(msg: str) -> None:
            if ctx.announce is not None:
                await ctx.announce(f"🎙️ {msg}")
            elif self._runtime is not None:
                await self._runtime.send_announcement(f"🎙️ {msg}")

        await self._execute_command(
            cmd,
            area=ctx.area,
            text_channel="",
            requester_id=ctx.speaker_uid,
            requester_name=f"语音用户({ctx.speaker_uid})",
            reply_fn=announce,
        )
        return True

    async def execute_action(
        self,
        action: str,
        params: dict[str, Any],
        ctx: BotActionContext,
    ) -> BotActionResult | None:
        music_actions = {
            "music_play",
            "music_play_next",
            "music_skip",
            "music_pause",
            "music_resume",
            "music_stop",
            "music_volume",
            "music_mode",
            "music_seek",
            "music_remove",
            "music_clear",
            "music_now_playing",
            "music_queue",
        }
        if action not in music_actions:
            return None
        if self.player is None or self._runtime is None:
            return BotActionResult(ok=False, message="音乐播放器尚未初始化。")

        requester_id = ctx.sender_id
        if not requester_id and ctx.speaker_uid:
            requester_id = await self._runtime.resolve_speaker_oopz_uid(ctx.speaker_uid) or ctx.speaker_uid
        requester_name = ctx.sender_name or (f"语音用户({ctx.speaker_uid})" if ctx.speaker_uid else "AI点歌")
        area = ctx.area or self._runtime.voice_area_id

        async def _announce_side_effect(msg: str) -> None:
            if not msg.strip():
                return
            if ctx.source == "voice":
                await self._runtime.send_announcement(f"🎙️ {msg}")
            elif ctx.reply is not None:
                await ctx.reply(msg)

        if action in {"music_play", "music_play_next"}:
            query = str(params.get("query") or params.get("song") or params.get("title") or "").strip()
            if not query:
                return BotActionResult(ok=False, message="没有提供要播放的歌名或链接。")
            captured: list[str] = []

            async def _capture(msg: str) -> None:
                captured.append(msg)

            cmd = ParsedCommand(
                action=CommandAction.PLAY_NEXT if action == "music_play_next" else CommandAction.PLAY,
                query=query,
                source=ctx.source,
                raw_text=query,
            )
            await self._execute_command(
                cmd,
                area=area,
                text_channel=ctx.channel,
                requester_id=requester_id,
                requester_name=requester_name,
                reply_fn=_capture,
            )
            joined = "\n".join(captured).strip() or f"已尝试点播：{query}"
            ok = not any(err in joined for err in ("❌", "未找到", "失败", "已满", "尚未进入"))
            if ok:
                await _announce_side_effect(joined)
            return BotActionResult(ok=ok, message=joined, spoken_summary=joined)

        if action == "music_skip":
            nxt = await self.player.skip()
            msg = (
                "⏭️ 已跳过当前歌曲，播放队列已空。"
                if nxt is None
                else f"⏭️ 已切歌，即将播放：{nxt.display_title} [{nxt.duration_text}]"
            )
            await _announce_side_effect(msg)
            return BotActionResult(ok=True, message=msg, spoken_summary=msg)

        if action == "music_pause":
            ok = await self.player.pause()
            msg = "⏸️ 已暂停音乐播放。" if ok else "当前没有正在播放的歌曲。"
            if ok:
                await _announce_side_effect(msg)
            return BotActionResult(ok=ok, message=msg, spoken_summary=msg)

        if action == "music_resume":
            ok = await self.player.resume()
            msg = "▶️ 已恢复音乐播放。" if ok else "当前不处于暂停状态。"
            if ok:
                await _announce_side_effect(msg)
            return BotActionResult(ok=ok, message=msg, spoken_summary=msg)

        if action == "music_stop":
            await self.player.stop()
            msg = "⏹️ 已停止播放并清空队列。"
            await _announce_side_effect(msg)
            return BotActionResult(ok=True, message=msg, spoken_summary=msg)

        if action == "music_volume":
            raw_vol = params.get("volume")
            raw_delta = params.get("delta")
            direction = str(params.get("direction") or "").strip().lower()
            new_vol: int | None = None
            if raw_vol is not None and str(raw_vol).strip() != "":
                try:
                    val = int(round(float(str(raw_vol).strip().rstrip("%"))))
                    new_vol = await self.player.set_volume(max(0, min(100, val)))
                except (TypeError, ValueError):
                    return BotActionResult(ok=False, message=f"无效的音量数值：{raw_vol}")
            elif raw_delta is not None and str(raw_delta).strip() != "":
                try:
                    delta = int(round(float(str(raw_delta).strip().rstrip("%"))))
                    new_vol = await self.player.adjust_volume(delta)
                except (TypeError, ValueError):
                    return BotActionResult(ok=False, message=f"无效的音量变化值：{raw_delta}")
            elif direction in {"up", "louder", "increase", "+", "大", "大声", "高"}:
                new_vol = await self.player.adjust_volume(self.config.voice.volume_step)
            elif direction in {"down", "quieter", "decrease", "-", "小", "小声", "低"}:
                new_vol = await self.player.adjust_volume(-self.config.voice.volume_step)
            else:
                return BotActionResult(ok=False, message="未指定目标音量（0-100）或增减幅度。")

            msg = f"🔊 音乐音量已调整为 {new_vol}%。"
            await _announce_side_effect(msg)
            return BotActionResult(ok=True, message=msg, spoken_summary=f"音乐音量已调到{new_vol}%。")

        if action == "music_mode":
            raw_mode = str(params.get("mode") or "").strip()
            mode = QueueMode.from_text(raw_mode) if raw_mode else None
            if mode is None:
                return BotActionResult(
                    ok=False,
                    message="无效的播放模式，可选：顺序(sequential) / 单曲循环(loop_one) / 列表循环(loop_all) / 随机(shuffle)。",
                )
            self.player.set_mode(mode)
            msg = f"🔁 播放模式已切换为：{mode.label}"
            await _announce_side_effect(msg)
            return BotActionResult(ok=True, message=msg, spoken_summary=msg)

        if action == "music_seek":
            raw_pos = str(params.get("position") or params.get("offset") or "").strip()
            if not raw_pos:
                return BotActionResult(ok=False, message="请提供跳转时间或相对秒数（如 +30、-15、2:30）。")
            if raw_pos.startswith(("+", "-")):
                sign = 1 if raw_pos[0] == "+" else -1
                sec = parse_timestamp_seconds(raw_pos[1:])
                if sec is None:
                    return BotActionResult(ok=False, message=f"无法解析跳转秒数：{raw_pos}")
                ok, target = await self.player.seek_relative(float(sign * sec))
                if not ok:
                    return BotActionResult(ok=False, message="当前没有正在播放的歌曲，无法调整进度。")
                label = "快进" if sign > 0 else "后退"
                msg = f"⏩ 已{label} {sec} 秒（当前进度 {format_seconds(target)}）。"
                await _announce_side_effect(msg)
                return BotActionResult(ok=True, message=msg, spoken_summary=msg)
            sec = parse_timestamp_seconds(raw_pos)
            if sec is None:
                return BotActionResult(ok=False, message=f"无法解析目标时间：{raw_pos}")
            ok, target = await self.player.seek(float(sec))
            if not ok:
                return BotActionResult(ok=False, message="当前没有正在播放的歌曲，无法跳转进度。")
            msg = f"⏩ 已跳转至 {format_seconds(target)}。"
            await _announce_side_effect(msg)
            return BotActionResult(ok=True, message=msg, spoken_summary=msg)

        if action == "music_remove":
            raw_idx = params.get("index")
            raw_title = str(params.get("title") or params.get("query") or "").strip()
            if raw_idx is not None and str(raw_idx).strip() != "":
                try:
                    idx = int(raw_idx)
                except (TypeError, ValueError):
                    return BotActionResult(ok=False, message=f"无效的队列序号：{raw_idx}")
                removed = self.player.remove_upcoming(idx)
                if removed is None:
                    return BotActionResult(ok=False, message=f"序号 {idx} 超出待播队列范围。")
                msg = f"🗑️ 已从队列移除：{removed.display_title}"
                await _announce_side_effect(msg)
                return BotActionResult(ok=True, message=msg, spoken_summary=msg)

            if raw_title:
                low_title = raw_title.lower()
                snap = await self.player.snapshot()
                for pos, track in enumerate(snap.upcoming, start=1):
                    if low_title in track.display_title.lower() or low_title in track.title.lower():
                        removed = self.player.remove_upcoming(pos)
                        if removed is not None:
                            msg = f"🗑️ 已从队列移除：{removed.display_title}"
                            await _announce_side_effect(msg)
                            return BotActionResult(ok=True, message=msg, spoken_summary=msg)
                if snap.current and (
                    low_title in snap.current.display_title.lower() or low_title in snap.current.title.lower()
                ):
                    cur_title = snap.current.display_title
                    nxt = await self.player.skip()
                    msg = (
                        f"⏭️ 已跳过并移除当前歌曲《{cur_title}》，队列已空。"
                        if nxt is None
                        else f"⏭️ 已跳过《{cur_title}》，即将播放：{nxt.display_title}"
                    )
                    await _announce_side_effect(msg)
                    return BotActionResult(ok=True, message=msg, spoken_summary=msg)
                return BotActionResult(ok=False, message=f"在当前播放和待播队列中未找到包含「{raw_title}」的歌曲。")

            return BotActionResult(ok=False, message="请提供要移除的歌曲序号或歌名。")

        if action == "music_clear":
            count = self.player.clear_upcoming()
            msg = f"🧹 已清空待播队列（移除了 {count} 首）。"
            await _announce_side_effect(msg)
            return BotActionResult(ok=True, message=msg, spoken_summary=msg)

        if action == "music_now_playing":
            snap = await self.player.snapshot()
            if not snap.current:
                return BotActionResult(
                    ok=True,
                    message="当前没有正在播放的歌曲。",
                    spoken_summary="现在没有在放歌。",
                    needs_followup_reply=True,
                )
            t = snap.current
            msg = (
                f"当前正在播放：{t.display_title}，进度 {format_seconds(snap.current_time)} / {t.duration_text}，"
                f"音量 {snap.volume}%，播放模式 {snap.mode.label}。"
            )
            return BotActionResult(ok=True, message=msg, spoken_summary=msg, needs_followup_reply=True)

        # action == "music_queue"
        snap = await self.player.snapshot(voice_listening=self._runtime.asr_enabled)
        parts = [f"播放模式：{snap.mode.label}，音量：{snap.volume}%"]
        if snap.current:
            parts.append(f"正在播放：{snap.current.display_title}")
        else:
            parts.append("当前没有正在播放的歌曲")
        if snap.upcoming:
            preview = "、".join(t.title for t in snap.upcoming[:5])
            parts.append(f"待播队列共 {len(snap.upcoming)} 首（前几首：{preview}）")
        else:
            parts.append("待播队列为空")
        summary = "；".join(parts) + "。"
        return BotActionResult(ok=True, message=summary, spoken_summary=summary, needs_followup_reply=True)

    async def _execute_command(
        self,
        cmd: ParsedCommand,
        *,
        area: str,
        text_channel: str,
        requester_id: str,
        requester_name: str,
        reply_fn: Any,
        search_session: SearchSession | None = None,
        search_session_key: tuple[str, str, str] | None = None,
    ) -> None:
        assert self.player is not None and self._runtime is not None
        action = cmd.action

        if action == CommandAction.HELP:
            sections = self._runtime.get_help_sections()
            header = "🎵 Oopz 机器人指令菜单\n━━━━━━━━━━━━━━━━━━━━"
            await reply_fn(header + "\n" + "\n━━━━━━━━━━━━━━━━━━━━\n".join(sections))
            return

        if action == CommandAction.JOIN:
            target_ch = cmd.query.strip()
            if not target_ch:
                target_ch = await self._runtime.find_user_voice_channel(area, requester_id) or ""
            if not target_ch:
                await reply_fn("❌ 未检测到你所在的语音频道，请先进入语音频道，或使用 `/join <语音频道ID>`。")
                return
            try:
                await self._runtime.join_voice(area, target_ch)
                await reply_fn("✅ 已进入语音频道，随时可以打字或语音点歌！")
            except Exception as exc:
                await reply_fn(f"❌ 进入语音频道失败：{exc}")
            return

        if action == CommandAction.LEAVE:
            if not self._runtime.is_in_voice:
                await reply_fn("当前未在语音频道中。")
                return
            await self._runtime.leave_voice()
            await reply_fn("👋 已退出语音频道并清空队列。")
            return

        if action == CommandAction.VOICE_TOGGLE:
            if not self._runtime.asr_ready:
                await reply_fn("⚠️ 本地语音识别模型未就绪，请先运行 `python scripts/download_asr_model.py` 并安装 `sherpa-onnx`。")
                return
            target_state = (not self._runtime.asr_enabled) if cmd.bool_arg is None else cmd.bool_arg
            effective = await self._runtime.set_asr_listening(target_state)
            await reply_fn(f"🎙️ 语音识别已{'开启' if effective else '关闭'}。")
            return

        if action == CommandAction.SEARCH:
            tracks = await self.source.search(cmd.query, limit=self.config.music.bilibili.search_limit)
            if not tracks:
                await reply_fn(f"未在 B 站找到与「{cmd.query}」相关的歌曲。")
                return
            if search_session_key is not None:
                self._search_sessions[search_session_key] = SearchSession(
                    tracks=tracks,
                    created_at=time.monotonic(),
                    area=area,
                    channel=text_channel,
                    user_id=requester_id,
                )
            lines = [f"🔍 搜索「{cmd.query}」结果（{self.config.music.search_session_ttl}秒内回复数字点歌）："]
            for i, t in enumerate(tracks, start=1):
                lines.append(f"{i}. {t.display_title} [{t.duration_text}]")
            await reply_fn("\n".join(lines))
            return

        if action == CommandAction.SELECT:
            if search_session is None or cmd.int_arg is None:
                await reply_fn("当前没有有效的搜歌列表，请先使用 `/search <关键词>`。")
                return
            idx = cmd.int_arg - 1
            if idx < 0 or idx >= len(search_session.tracks):
                await reply_fn(f"请输入 1 ~ {len(search_session.tracks)} 之间的数字。")
                return
            track = search_session.tracks[idx]
            if search_session_key is not None:
                self._search_sessions.pop(search_session_key, None)
            await self._enqueue_track_with_auto_join(
                track,
                area=area,
                requester_id=requester_id,
                requester_name=requester_name,
                request_source=cmd.source,
                play_next=False,
                reply_fn=reply_fn,
            )
            return

        if action == CommandAction.PLAYLIST:
            query = cmd.query.strip()
            if not query:
                await reply_fn("请提供 B站多P视频、合集或公开收藏夹链接（例如 `/playlist https://www.bilibili.com/video/BV...`）。")
                return
            await self._handle_playlist_import(
                query,
                area=area,
                requester_id=requester_id,
                requester_name=requester_name,
                request_source=cmd.source,
                include_season=True,
                reply_fn=reply_fn,
            )
            return

        if action in {CommandAction.PLAY, CommandAction.PLAY_NEXT}:
            query = cmd.query.strip()
            if not query:
                await reply_fn("请提供要播放的歌名、BV号或 B站链接。")
                return

            if action == CommandAction.PLAY:
                if extract_favorite_id(query):
                    await self._handle_playlist_import(
                        query,
                        area=area,
                        requester_id=requester_id,
                        requester_name=requester_name,
                        request_source=cmd.source,
                        include_season=True,
                        reply_fn=reply_fn,
                    )
                    return

                direct_url, _, _ = extract_direct_bilibili_ref(query)
                if (
                    direct_url
                    and self.config.music.bilibili.auto_expand_multipart
                    and not has_explicit_page_param(query)
                ):
                    pl_title, pl_tracks = await self.source.resolve_playlist(
                        query,
                        max_items=self.config.music.bilibili.max_playlist_items,
                        include_season=False,
                    )
                    if len(pl_tracks) > 1:
                        await self._enqueue_playlist_tracks(
                            pl_title,
                            pl_tracks,
                            area=area,
                            requester_id=requester_id,
                            requester_name=requester_name,
                            request_source=cmd.source,
                            reply_fn=reply_fn,
                        )
                        return
                    if len(pl_tracks) == 1:
                        await self._enqueue_track_with_auto_join(
                            pl_tracks[0],
                            area=area,
                            requester_id=requester_id,
                            requester_name=requester_name,
                            request_source=cmd.source,
                            play_next=False,
                            reply_fn=reply_fn,
                        )
                        return

            track = await self.source.resolve_first(query)
            if track is None:
                await reply_fn(f"❌ 未找到「{query}」，请换个关键词试试。")
                return

            await self._enqueue_track_with_auto_join(
                track,
                area=area,
                requester_id=requester_id,
                requester_name=requester_name,
                request_source=cmd.source,
                play_next=(action == CommandAction.PLAY_NEXT),
                reply_fn=reply_fn,
            )
            return

        if action == CommandAction.SEEK and cmd.int_arg is not None:
            ok, target = await self.player.seek(float(cmd.int_arg))
            if ok:
                await reply_fn(f"⏩ 已跳转至 {format_seconds(target)}。")
            else:
                await reply_fn("当前没有正在播放的歌曲，无法跳转进度。")
            return

        if action == CommandAction.SEEK_RELATIVE and cmd.int_arg is not None:
            ok, target = await self.player.seek_relative(float(cmd.int_arg))
            if ok:
                label = "快进" if cmd.int_arg >= 0 else "后退"
                await reply_fn(f"⏩ 已{label} {abs(cmd.int_arg)} 秒（当前进度 {format_seconds(target)}）。")
            else:
                await reply_fn("当前没有正在播放的歌曲，无法调整进度。")
            return

        if action == CommandAction.SKIP:
            nxt = await self.player.skip()
            if nxt is None:
                await reply_fn("⏭️ 已跳过当前歌曲，播放队列已空。")
            else:
                await reply_fn(f"⏭️ 已切歌，即将播放：{nxt.display_title} [{nxt.duration_text}]")
            return

        if action == CommandAction.PAUSE:
            ok = await self.player.pause()
            await reply_fn("⏸️ 已暂停播放。" if ok else "当前没有正在播放的歌曲。")
            return

        if action == CommandAction.RESUME:
            ok = await self.player.resume()
            await reply_fn("▶️ 已恢复播放。" if ok else "当前不处于暂停状态。")
            return

        if action == CommandAction.STOP:
            await self.player.stop()
            await reply_fn("⏹️ 已停止播放并清空队列。")
            return

        if action == CommandAction.QUEUE:
            snap = await self.player.snapshot(voice_listening=self._runtime.asr_enabled)
            lines = [f"📜 当前歌单（模式：{snap.mode.label} | 音量：{snap.volume}%）"]
            if snap.current:
                status = "⏸️ 暂停中" if snap.state == "paused" else "▶️ 正在播放"
                lines.append(
                    f"{status}：{snap.current.display_title} "
                    f"[{format_seconds(snap.current_time)} / {snap.current.duration_text}]"
                )
            else:
                lines.append("当前没有正在播放的歌曲。")
            if snap.upcoming:
                lines.append(f"待播队列（共 {len(snap.upcoming)} 首）：")
                for i, t in enumerate(snap.upcoming[:10], start=1):
                    lines.append(f"{i}. {t.display_title} [{t.duration_text}]")
                if len(snap.upcoming) > 10:
                    lines.append(f"... 还有 {len(snap.upcoming) - 10} 首")
            await reply_fn("\n".join(lines))
            return

        if action == CommandAction.NOW_PLAYING:
            snap = await self.player.snapshot()
            if not snap.current:
                await reply_fn("当前没有正在播放的歌曲。")
                return
            t = snap.current
            req_tag = f" | 点歌人：{t.requester_name}" if t.requester_name else ""
            await reply_fn(
                f"🎵 正在播放：{t.display_title}\n"
                f"进度：{format_seconds(snap.current_time)} / {t.duration_text} | 模式：{snap.mode.label} | 音量：{snap.volume}%{req_tag}"
            )
            return

        if action == CommandAction.REMOVE:
            if cmd.int_arg is None:
                await reply_fn("请指定要移除的队列序号，例如 `/remove 1`。")
                return
            removed = self.player.remove_upcoming(cmd.int_arg)
            if removed is None:
                await reply_fn(f"❌ 序号 {cmd.int_arg} 超出待播队列范围。")
            else:
                await reply_fn(f"🗑️ 已从队列移除：{removed.display_title}")
            return

        if action == CommandAction.CLEAR:
            count = self.player.clear_upcoming()
            await reply_fn(f"🧹 已清空待播队列（移除了 {count} 首）。")
            return

        if action == CommandAction.VOLUME_SET and cmd.int_arg is not None:
            new_vol = await self.player.set_volume(cmd.int_arg)
            await reply_fn(f"🔊 音量已设为 {new_vol}%。")
            return

        if action == CommandAction.VOLUME_UP:
            new_vol = await self.player.adjust_volume(self.config.voice.volume_step)
            await reply_fn(f"🔊 音量已调大至 {new_vol}%。")
            return

        if action == CommandAction.VOLUME_DOWN:
            new_vol = await self.player.adjust_volume(-self.config.voice.volume_step)
            await reply_fn(f"🔉 音量已调小至 {new_vol}%。")
            return

        if action == CommandAction.MODE:
            if cmd.mode_arg is None:
                order = [
                    QueueMode.SEQUENTIAL,
                    QueueMode.LOOP_ONE,
                    QueueMode.LOOP_ALL,
                    QueueMode.SHUFFLE,
                ]
                cur = self.player.queue.mode
                nxt_mode = order[(order.index(cur) + 1) % len(order)]
                self.player.set_mode(nxt_mode)
                await reply_fn(f"🔁 播放模式已切换为：{nxt_mode.label}")
            else:
                self.player.set_mode(cmd.mode_arg)
                await reply_fn(f"🔁 播放模式已设为：{cmd.mode_arg.label}")
            return

    async def _ensure_in_voice_for_requester(
        self,
        *,
        area: str,
        requester_id: str,
        reply_fn: Any,
    ) -> bool:
        assert self._runtime is not None
        if self._runtime.is_in_voice:
            return True

        target_ch = ""
        if self.config.bot.auto_join_requester_voice and area and requester_id:
            target_ch = await self._runtime.find_user_voice_channel(area, requester_id) or ""
        if not target_ch and self.config.bot.default_voice_channel_id:
            target_ch = self.config.bot.default_voice_channel_id
            area = area or self.config.bot.default_area_id

        if not target_ch or not area:
            await reply_fn("❌ 机器人尚未进入语音频道，请先进入语音频道后再点歌，或使用 `/join <语音频道ID>`。")
            return False
        try:
            await self._runtime.join_voice(area, target_ch)
            return True
        except Exception as exc:
            await reply_fn(f"❌ 自动进入语音频道失败：{exc}")
            return False

    async def _handle_playlist_import(
        self,
        query: str,
        *,
        area: str,
        requester_id: str,
        requester_name: str,
        request_source: str,
        include_season: bool,
        reply_fn: Any,
    ) -> None:
        title, tracks = await self.source.resolve_playlist(
            query,
            max_items=self.config.music.bilibili.max_playlist_items,
            include_season=include_season,
        )
        if not tracks:
            await reply_fn(
                f"❌ 未能从「{query}」解析到可播放的歌曲（收藏夹需设为公开，且链接需包含 BV号或 fid/ml 号）。"
            )
            return
        await self._enqueue_playlist_tracks(
            title,
            tracks,
            area=area,
            requester_id=requester_id,
            requester_name=requester_name,
            request_source=request_source,
            reply_fn=reply_fn,
        )

    async def _enqueue_playlist_tracks(
        self,
        playlist_title: str,
        tracks: list[Track],
        *,
        area: str,
        requester_id: str,
        requester_name: str,
        request_source: str,
        reply_fn: Any,
    ) -> None:
        assert self.player is not None
        if not await self._ensure_in_voice_for_requester(
            area=area,
            requester_id=requester_id,
            reply_fn=reply_fn,
        ):
            return

        for t in tracks:
            t.requester_id = requester_id
            t.requester_name = requester_name
            t.request_source = request_source

        started_first, added = await self.player.enqueue_many(tracks)
        if added == 0:
            await reply_fn(f"❌ 播放队列已满（上限 {self.config.music.max_queue_size} 首），无法继续导入。")
            return

        if len(tracks) == 1:
            t = tracks[0]
            if started_first:
                await reply_fn(f"🎵 正在加载并播放：{t.display_title} [{t.duration_text}]")
            else:
                await reply_fn(f"➕ 已加入队列：{t.display_title} [{t.duration_text}]")
            return

        head = tracks[0]
        extra = f"（受队列上限限制，共导入前 {added}/{len(tracks)} 首）" if added < len(tracks) else ""
        status = f"并开始播放首曲：{head.display_title}" if started_first else f"（首曲：{head.display_title}）"
        await reply_fn(
            f"📀 已导入歌单「{playlist_title}」共 {added} 首{extra}，{status}\n"
            f"可用 `/list` 查看队列、`/mode 随机` 随机播放、`/skip` 切歌。"
        )

    async def _enqueue_track_with_auto_join(
        self,
        track: Track,
        *,
        area: str,
        requester_id: str,
        requester_name: str,
        request_source: str,
        play_next: bool,
        reply_fn: Any,
    ) -> None:
        assert self.player is not None
        if not await self._ensure_in_voice_for_requester(
            area=area,
            requester_id=requester_id,
            reply_fn=reply_fn,
        ):
            return

        track.requester_id = requester_id
        track.requester_name = requester_name
        track.request_source = request_source

        try:
            started, pos = await self.player.enqueue_and_play(track, play_next=play_next)
        except ValueError as exc:
            await reply_fn(f"❌ {exc}")
            return

        if started:
            await reply_fn(f"🎵 正在加载并播放：{track.display_title} [{track.duration_text}]")
        else:
            prefix = "⚡ 已插播到队列首位" if play_next else f"➕ 已加入队列（第 {pos} 位）"
            await reply_fn(f"{prefix}：{track.display_title} [{track.duration_text}]")

    async def _on_track_started(self, track: Track) -> None:
        if self._runtime is None:
            return
        req = f"（点歌：{track.requester_name}）" if track.requester_name else ""
        await self._runtime.send_announcement(
            f"🎶 开始播放：{track.display_title} [{track.duration_text}] {req}".strip()
        )

    async def _on_track_failed(self, track: Track, exc: Exception) -> None:
        if self._runtime is None:
            return
        await self._runtime.send_announcement(
            f"⚠️ 播放《{track.display_title}》失败（{exc}），已自动跳过。"
        )

    def _get_valid_search_session(self, key: tuple[str, str, str]) -> SearchSession | None:
        session = self._search_sessions.get(key)
        if session is None:
            return None
        if (time.monotonic() - session.created_at) > self.config.music.search_session_ttl:
            self._search_sessions.pop(key, None)
            return None
        return session
