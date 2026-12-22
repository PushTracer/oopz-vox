"""Thin platform kernel (`OopzMusicBot`) hosting isolated feature plugins via PluginRouter."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from oopz_mus.asr.pipeline import VoiceAsrPipeline
from oopz_mus.config import AppConfig
from oopz_mus.core.plugin import (
    BotActionContext,
    BotActionResult,
    TextMessageContext,
    VoiceTranscriptContext,
)
from oopz_mus.core.router import PluginRouter
from oopz_mus.plugins.ai_chat import AiChatPlugin
from oopz_mus.plugins.ai_chat.tts import BaseTtsSynthesizer, create_tts_synthesizer
from oopz_mus.plugins.apex import ApexPlugin
from oopz_mus.plugins.deadlock import DeadlockPlugin
from oopz_mus.plugins.music import MusicPlugin
from oopz_mus.voice.media_server import LocalMediaServer
from oopz_mus.voice.transport import EnhancedVoiceTransport

logger = logging.getLogger(__name__)


class OopzMusicBot:
    """Platform kernel managing Oopz connection, Voice/Agora dual-bus bridge, ASR, and PluginRouter.

    Feature logic lives strictly inside isolated plugins:
    - MusicPlugin (priority=10)
    - AiChatPlugin (priority=50)
    """

    def __init__(self, app_config: AppConfig) -> None:
        self.config = app_config
        self.bot: Any = None
        self.transport: EnhancedVoiceTransport | None = None
        self.media_server = LocalMediaServer(
            host=app_config.voice.media_server_host,
            port=app_config.voice.media_server_port,
        )
        self.asr: VoiceAsrPipeline | None = None
        self.router = PluginRouter()

        # Shared TTS synthesizer for AI Chat & 0-token template announcements (e.g. Apex voice stats)
        self._shared_tts: BaseTtsSynthesizer | None = create_tts_synthesizer(
            app_config.ai, cache_root=app_config.music.cache_dir
        )

        # Register isolated feature plugins (Music=10 -> Apex=20 -> Deadlock=25 -> AI Chat=50)
        self.music_plugin = MusicPlugin(app_config)
        self.apex_plugin = ApexPlugin(app_config)
        self.deadlock_plugin = DeadlockPlugin(app_config)
        self.ai_plugin = AiChatPlugin(app_config, tts=self._shared_tts)
        self.router.register(self.music_plugin)
        self.router.register(self.apex_plugin)
        self.router.register(self.deadlock_plugin)
        self.router.register(self.ai_plugin)
        # Cached mapping between Agora numeric PID and Oopz string UID
        self._pid_to_uid: dict[str, str] = {}
        self._uid_to_pid: dict[str, str] = {}

        # Shared voice room state
        self._is_in_voice: bool = False
        self._voice_area_id: str = ""
        self._voice_channel_id: str = ""

        # Bound text channel for announcements & voice feedback
        self._announce_area: str = app_config.bot.default_area_id
        self._announce_channel: str = app_config.bot.default_text_channel_id
        self._empty_leave_task: asyncio.Task[None] | None = None
        self._started = False

    # -------------------- BotRuntime interface --------------------

    @property
    def bot_uid(self) -> str:
        if self.bot is None:
            return ""
        return str(getattr(self.bot.config, "person_uid", "") or "")

    @property
    def is_in_voice(self) -> bool:
        return self._is_in_voice

    @property
    def voice_area_id(self) -> str:
        return self._voice_area_id

    @property
    def voice_channel_id(self) -> str:
        return self._voice_channel_id

    @property
    def asr_ready(self) -> bool:
        return bool(self.asr and self.asr.ready)

    @property
    def asr_enabled(self) -> bool:
        return bool(self.asr and self.asr.enabled)

    @property
    def voice_service(self) -> Any:
        return self.bot.voice if self.bot is not None else None

    def get_help_sections(self) -> list[str]:
        return self.router.collect_help_sections()

    async def set_asr_listening(self, enabled: bool) -> bool:
        if self.asr is None or not self.asr.ready:
            return False
        effective = self.asr.set_enabled(enabled)
        if self.transport is not None:
            await self.transport.set_listen_enabled(effective)
        return effective

    async def find_user_voice_channel(self, area: str, user_uid: str) -> str | None:
        if not area or not user_uid or self.bot is None:
            return None
        try:
            return await self.bot.channels.get_voice_channel_for_user(area, user_uid)
        except Exception as exc:
            logger.debug("get_voice_channel_for_user failed: %s", exc)
            return None

    async def join_voice(self, area: str, channel: str) -> None:
        assert self.bot is not None
        if self._is_in_voice and self._voice_channel_id == channel:
            return
        if self._is_in_voice:
            await self.leave_voice()

        await self.bot.voice.join(area=area, channel=channel)
        self._is_in_voice = True
        self._voice_area_id = area
        self._voice_channel_id = channel
        self._cancel_empty_leave_timer()
        logger.info("Joined voice channel area=%s channel=%s", area, channel)

        if self.transport is not None and self.asr is not None:
            await self.transport.set_listen_enabled(self.asr.enabled)

        await self.router.notify_voice_joined(area, channel)

    async def leave_voice(self) -> None:
        assert self.bot is not None
        self._cancel_empty_leave_timer()
        if self.asr is not None:
            self.asr.clear_speakers()
        try:
            await self.router.notify_voice_left()
        finally:
            try:
                await self.bot.voice.leave()
            finally:
                self._is_in_voice = False
                self._voice_area_id = ""
                self._voice_channel_id = ""

    async def prewarm_speech(self) -> bool:
        """Pre-publish the Agora mixer track while LLM/TTS runs to eliminate cold-start wait."""
        if not self._is_in_voice or self.transport is None:
            return False
        res = await self.transport.prewarm_speech()
        return bool(res and res.get("ok"))

    async def speak_file(
        self,
        file_path: Path,
        *,
        mime_type: str | None = None,
        volume: int = 85,
        duck_music: bool = True,
        duck_ratio: float = 0.25,
        stream_id: str | None = None,
    ) -> bool:
        """Play AI TTS audio on the isolated speech bus without interrupting music."""
        if not self._is_in_voice or self.transport is None:
            return False
        if self.media_server.is_running:
            local_url = self.media_server.register_file(file_path, mime_type=mime_type)
            res = await self.transport.speak_url(
                local_url,
                volume=volume,
                duck_music=duck_music,
                duck_ratio=duck_ratio,
                stream_id=stream_id,
            )
        else:
            data = await asyncio.to_thread(Path(file_path).read_bytes)
            res = await self.transport.speak_bytes(
                data,
                mime_type=mime_type or "audio/mpeg",
                volume=volume,
                duck_music=duck_music,
                duck_ratio=duck_ratio,
                stream_id=stream_id,
            )
        ok = bool(res and res.get("ok"))
        if not ok or (res and (res.get("audioCtxState") not in (None, "running") or res.get("voiceStateOk") is False)):
            logger.warning("[VoiceSpeech speak_file] result=%s", res)
        else:
            logger.info(
                "[VoiceSpeech speak_file] ok=True ctx=%s t=%s track=%s conn=%s localTracks=%s vsOk=%s micMuted=%s",
                res.get("audioCtxState"),
                res.get("audioCtxTime"),
                res.get("trackState"),
                res.get("connState"),
                res.get("localTracks"),
                res.get("voiceStateOk"),
                res.get("micMuted"),
            )
        return ok

    async def enqueue_speech_file(
        self,
        file_path: Path,
        *,
        mime_type: str | None = None,
        volume: int = 85,
        duck_music: bool = True,
        duck_ratio: float = 0.25,
        stream_id: str | None = None,
    ) -> bool:
        """Enqueue a follow-up TTS sentence seamlessly behind active speech on the same stream_id."""
        if not self._is_in_voice or self.transport is None:
            return False
        if self.media_server.is_running:
            local_url = self.media_server.register_file(file_path, mime_type=mime_type)
            res = await self.transport.enqueue_speech_url(
                local_url,
                volume=volume,
                duck_music=duck_music,
                duck_ratio=duck_ratio,
                stream_id=stream_id,
            )
        else:
            data = await asyncio.to_thread(Path(file_path).read_bytes)
            res = await self.transport.enqueue_speech_bytes(
                data,
                mime_type=mime_type or "audio/mpeg",
                volume=volume,
                duck_music=duck_music,
                duck_ratio=duck_ratio,
                stream_id=stream_id,
            )
        return bool(res and res.get("ok"))

    async def start_pcm_stream(
        self,
        *,
        sample_rate: int = 24000,
        volume: int = 85,
        duck_music: bool = True,
        duck_ratio: float = 0.25,
        stream_id: str | None = None,
    ) -> bool:
        if not self._is_in_voice or self.transport is None:
            return False
        res = await self.transport.start_pcm_stream(
            sample_rate=sample_rate,
            volume=volume,
            duck_music=duck_music,
            duck_ratio=duck_ratio,
            stream_id=stream_id,
        )
        ok = bool(res and res.get("ok"))
        if not ok or (res and (res.get("audioCtxState") not in (None, "running") or res.get("voiceStateOk") is False)):
            logger.warning("[VoiceSpeech start_pcm_stream] result=%s", res)
        else:
            logger.info(
                "[VoiceSpeech start_pcm_stream] ok=True ctx=%s t=%s track=%s conn=%s localTracks=%s vsOk=%s micMuted=%s",
                res.get("audioCtxState"),
                res.get("audioCtxTime"),
                res.get("trackState"),
                res.get("connState"),
                res.get("localTracks"),
                res.get("voiceStateOk"),
                res.get("micMuted"),
            )
        return ok

    async def push_pcm_chunk(
        self,
        pcm_bytes: bytes,
        *,
        stream_id: str | None = None,
    ) -> bool:
        if not self._is_in_voice or self.transport is None:
            return False
        res = await self.transport.push_pcm_chunk(pcm_bytes, stream_id=stream_id)
        ok = bool(res and res.get("ok"))
        if not ok:
            logger.warning("[VoiceSpeech push_pcm_chunk] failed: %s", res)
        return ok

    async def finish_pcm_stream(self, *, stream_id: str | None = None) -> bool:
        if not self._is_in_voice or self.transport is None:
            return False
        res = await self.transport.finish_pcm_stream(stream_id=stream_id)
        return bool(res and res.get("ok"))

    async def stop_speech(self) -> None:
        if self.transport is not None:
            await self.transport.stop_speech()

    async def speak_text(
        self,
        text: str,
        *,
        volume: int = 85,
        duck_music: bool = True,
        duck_ratio: float = 0.25,
    ) -> bool:
        """Synthesize and play short template speech on the isolated speech bus (0 AI tokens)."""
        if not self._is_in_voice or self._shared_tts is None or not text.strip():
            return False
        audio_path, mime_type = await self._shared_tts.synthesize(text)
        return await self.speak_file(
            audio_path,
            mime_type=mime_type,
            volume=volume,
            duck_music=duck_music,
            duck_ratio=duck_ratio,
        )

    async def render_html_to_png(
        self,
        html_content: str,
        output_path: Path,
        *,
        width: int = 880,
        selector: str = "#card",
    ) -> Path:
        if self.transport is None:
            raise RuntimeError("Voice browser transport is not initialized")
        return await self.transport.render_html_to_png(
            html_content,
            output_path,
            width=width,
            selector=selector,
        )

    async def send_image(
        self,
        image_path: Path,
        *,
        caption: str = "",
        area: str = "",
        channel: str = "",
        reference_message_id: str = "",
    ) -> bool:
        target_area = area or self._announce_area
        target_channel = channel or self._announce_channel
        if not self.bot or not target_area or not target_channel:
            return False
        try:
            from oopz_sdk.models.segment import Image, Text

            parts: list[Any] = []
            if caption.strip():
                parts.append(Text(caption.strip() + "\n"))
            parts.append(Image.from_file(str(image_path)))

            kwargs: dict[str, Any] = {"area": target_area, "channel": target_channel}
            if reference_message_id:
                kwargs["reference_message_id"] = reference_message_id
            await self.bot.messages.send_message(*parts, **kwargs)
            return True
        except Exception:
            logger.warning(
                "Failed to send image %s to %s/%s",
                image_path,
                target_area,
                target_channel,
                exc_info=True,
            )
            return False

    async def _fetch_person_info(self, oopz_uid: str) -> Any:
        """Fetch user profile via real oopz-sdk Person APIs (`get_person_info` -> `get_person_detail_full`)."""
        if self.bot is None or not oopz_uid:
            return None
        person_svc = getattr(self.bot, "person", None)
        if person_svc is None:
            return None

        info: Any = None
        get_info = getattr(person_svc, "get_person_info", None)
        if callable(get_info):
            try:
                info = await get_info(oopz_uid)
            except Exception as exc:
                logger.warning("get_person_info(%s) failed: %s", oopz_uid, exc)

        if info is not None and str(getattr(info, "pid", "") or "").strip():
            return info

        get_full = getattr(person_svc, "get_person_detail_full", None)
        if callable(get_full):
            try:
                full_info = await get_full(oopz_uid)
                if full_info is not None:
                    return full_info
            except Exception as exc:
                logger.warning("get_person_detail_full(%s) failed: %s", oopz_uid, exc)

        # Compatibility fallback for minimal test doubles
        legacy_fn = getattr(person_svc, "get_person_detail", None)
        if info is None and callable(legacy_fn):
            try:
                return await legacy_fn(oopz_uid)
            except Exception as exc:
                logger.warning("get_person_detail(%s) failed: %s", oopz_uid, exc)

        return info

    async def resolve_user_pid(self, oopz_uid: str) -> str | None:
        uid = str(oopz_uid or "").strip()
        if not uid:
            return None
        if uid in self._uid_to_pid:
            return self._uid_to_pid[uid]
        if self.bot is None:
            return None
        info = await self._fetch_person_info(uid)
        pid = str(getattr(info, "pid", "") or "").strip() if info is not None else ""
        if pid:
            self._uid_to_pid[uid] = pid
            self._pid_to_uid[pid] = uid
            return pid
        return None

    async def resolve_speaker_oopz_uid(self, agora_uid: str) -> str | None:
        pid = str(agora_uid or "").strip()
        if not pid:
            return None
        if pid in self._pid_to_uid:
            return self._pid_to_uid[pid]

        if self.bot is None or not self._voice_area_id or not self._voice_channel_id:
            return None

        # Refresh mapping from current voice channel members (prefer single batch HTTP call)
        try:
            members_res = await self.bot.channels.get_voice_channel_members(area=self._voice_area_id)
            members = members_res.channel_members.get(self._voice_channel_id, [])
            candidate_uids = [
                str(getattr(m, "uid", "") or "").strip()
                for m in members
                if str(getattr(m, "uid", "") or "").strip()
                and str(getattr(m, "uid", "") or "").strip() != self.bot_uid
            ]

            person_svc = getattr(self.bot, "person", None)
            batch_fn = getattr(person_svc, "get_person_infos_batch", None) if person_svc is not None else None
            resolved_uids: set[str] = set()
            if candidate_uids and callable(batch_fn):
                try:
                    users = await batch_fn(candidate_uids)
                    for u in users or []:
                        u_uid = str(getattr(u, "uid", "") or "").strip()
                        u_pid = str(getattr(u, "pid", "") or "").strip()
                        if u_uid and u_pid:
                            self._uid_to_pid[u_uid] = u_pid
                            self._pid_to_uid[u_pid] = u_uid
                            resolved_uids.add(u_uid)
                except Exception as exc:
                    logger.warning("get_person_infos_batch failed during voice PID lookup: %s", exc)

            if pid in self._pid_to_uid:
                return self._pid_to_uid[pid]

            for uid in candidate_uids:
                if uid in resolved_uids:
                    continue
                resolved_pid = await self.resolve_user_pid(uid)
                if resolved_pid == pid:
                    return uid
        except Exception as exc:
            logger.warning("resolve_speaker_oopz_uid scan failed for %s: %s", pid, exc)
        return self._pid_to_uid.get(pid)

    async def execute_action(
        self,
        action: str,
        params: dict[str, Any],
        ctx: BotActionContext,
    ) -> BotActionResult:
        """Execute a whitelisted bot system action (kernel voice actions or plugin actions)."""
        act = str(action or "").strip().lower()
        if act == "voice_leave":
            if not self._is_in_voice:
                return BotActionResult(ok=False, message="机器人当前不在语音频道中。")
            await self.leave_voice()
            await self.send_announcement("👋 已应 AI 语音指令退出语音频道并清空队列。")
            return BotActionResult(ok=True, message="已退出语音频道。")

        if act == "voice_join":
            area = ctx.area or self._announce_area or self.config.bot.default_area_id
            target_ch = str(params.get("channel") or "").strip()
            requester_uid = ctx.sender_id
            if not requester_uid and ctx.speaker_uid:
                requester_uid = await self.resolve_speaker_oopz_uid(ctx.speaker_uid) or ""
            if not target_ch and area and requester_uid:
                target_ch = await self.find_user_voice_channel(area, requester_uid) or ""
            if not target_ch:
                target_ch = self.config.bot.default_voice_channel_id
            if not area or not target_ch:
                return BotActionResult(ok=False, message="未检测到你所在的语音频道，请先进入语音频道或使用 `/join <频道ID>`。")
            try:
                await self.join_voice(area, target_ch)
                return BotActionResult(ok=True, message="已进入语音频道。")
            except Exception as exc:
                return BotActionResult(ok=False, message=f"进入语音频道失败：{exc}")

        return await self.router.execute_action(act, params, ctx)

    async def send_announcement(self, text: str) -> None:
        if not self.bot or not self._announce_area or not self._announce_channel:
            return
        try:
            await self.bot.send(text, area=self._announce_area, channel=self._announce_channel)
        except Exception:
            logger.debug(
                "Failed to send announcement to %s/%s",
                self._announce_area,
                self._announce_channel,
                exc_info=True,
            )

    # -------------------- Kernel Lifecycle --------------------

    async def start(self) -> None:
        from oopz_sdk import OopzBot, OopzConfig

        oopz_cfg = await OopzConfig.from_env_async(
            auto_subscribe_joined_areas=self.config.bot.auto_subscribe_joined_areas,
            voice_browser_headless=self.config.voice.headless,
            voice_browser_executable_path=self.config.voice.executable_path,
            voice_agora_sdk_url=self.config.voice.agora_sdk_url,
        )

        self.bot = OopzBot(oopz_cfg)
        loop = asyncio.get_running_loop()

        self.asr = VoiceAsrPipeline(
            self.config.asr,
            on_transcript=self._on_asr_transcript,
        )

        self.transport = EnhancedVoiceTransport(
            oopz_cfg,
            main_loop=loop,
            on_audio_chunk=self._on_remote_audio_chunk,
            on_playback_event=self.router.notify_playback_event,
            on_speech_event=self.router.notify_speech_event,
            on_remote_user_event=self._on_remote_user_event,
            listen_enabled=self.config.asr.enabled,
            audio_quality=self.config.voice.audio_quality,
            loudness_normalize=self.config.voice.loudness_normalize,
        )
        self.bot.voice.backend = self.transport

        self._register_events()

        await self.media_server.start()
        asr_ok = await self.asr.start()
        if not asr_ok and self.transport is not None:
            self.transport._listen_enabled = False

        await self.router.start_all(self)

        self._started = True
        logger.info("Starting OopzBot (uid=%s)...", oopz_cfg.person_uid)
        await self.bot.run()

    async def stop(self) -> None:
        if not self._started:
            return
        self._started = False
        self._cancel_empty_leave_timer()

        if self.asr is not None:
            await self.asr.stop()

        await self.router.stop_all()
        if self._shared_tts is not None:
            try:
                await self._shared_tts.close()
            except Exception:
                pass

        if self.bot is not None:
            try:
                await self.bot.voice.leave()
            except Exception:
                logger.debug("Error leaving voice during shutdown", exc_info=True)
            try:
                await self.bot.stop()
            except Exception:
                logger.debug("Error stopping OopzBot during shutdown", exc_info=True)

        await self.media_server.close()
        logger.info("OopzMusicBot stopped cleanly")

    # -------------------- Oopz Event Wiring --------------------

    def _register_events(self) -> None:
        bot = self.bot

        @bot.on_ready
        async def on_ready(ctx: Any) -> None:
            logger.info("[READY] OopzBot connected (uid=%s)", ctx.config.person_uid)
            if self.config.bot.default_area_id and self.config.bot.default_voice_channel_id:
                try:
                    await self.join_voice(
                        self.config.bot.default_area_id,
                        self.config.bot.default_voice_channel_id,
                    )
                    logger.info(
                        "Auto-joined default voice channel area=%s channel=%s",
                        self.config.bot.default_area_id,
                        self.config.bot.default_voice_channel_id,
                    )
                except Exception as exc:
                    logger.error("Failed to auto-join default voice channel: %s", exc)

        @bot.on_message
        async def on_message(message: Any, ctx: Any) -> None:
            if message is None:
                return
            await self._handle_text_message(message, ctx)

        @bot.on("voice.leave")
        async def on_voice_leave(ctx: Any, event: Any) -> None:
            await self._check_voice_channel_empty(event)

        @bot.on("voice.enter")
        async def on_voice_enter(ctx: Any, event: Any) -> None:
            if self._is_in_voice and getattr(event, "channel", "") == self._voice_channel_id:
                self._cancel_empty_leave_timer()

        @bot.on_error
        async def on_error(ctx: Any, err: Any) -> None:
            logger.error("[OOPZ ERROR] %s", err)

    def _on_remote_audio_chunk(self, speaker_uid: str, pcm_bytes: bytes, sample_rate: int) -> None:
        if self.asr is not None:
            self.asr.feed_audio(speaker_uid, pcm_bytes, sample_rate)

    def _on_remote_user_event(self, event_type: str, speaker_uid: str) -> None:
        if self.asr is not None:
            self.asr.handle_remote_user_event(event_type, speaker_uid)

    async def _on_asr_transcript(self, speaker_uid: str, raw_transcript: str) -> None:
        ctx = VoiceTranscriptContext(
            speaker_uid=speaker_uid,
            raw_transcript=raw_transcript,
            area=self._voice_area_id or self._announce_area,
            voice_channel=self._voice_channel_id,
            announce=self.send_announcement,
            asr_elapsed_ms=self.asr.last_elapsed_ms if self.asr is not None else 0.0,
            vad_silence_ms=self.config.asr.vad.silence_ms,
        )
        await self.router.dispatch_voice_transcript(ctx)

    async def _handle_text_message(self, message: Any, ctx: Any) -> None:
        area = str(getattr(message, "area", "") or "")
        channel = str(getattr(message, "channel", "") or "")
        sender_id = str(getattr(message, "sender_id", "") or "")

        if self.config.bot.allowed_areas and area not in self.config.bot.allowed_areas:
            return
        if self.config.bot.allowed_text_channels and channel not in self.config.bot.allowed_text_channels:
            return

        text = str(getattr(message, "plain_text", "") or getattr(message, "text", "") or "").strip()
        if not text:
            return

        mentions = getattr(message, "mention_list", None) or []
        mention_uids = [
            str(getattr(m, "person", "") or "")
            for m in mentions
            if str(getattr(m, "person", "") or "")
        ]
        is_mention_bot = bool(self.bot_uid) and (self.bot_uid in mention_uids)
        message_id = str(getattr(message, "message_id", "") or "")

        sender_name = await self._resolve_user_name(sender_id)

        async def reply(msg: str) -> None:
            try:
                await ctx.reply(msg)
            except Exception:
                logger.warning("Failed to reply in channel %s", channel, exc_info=True)

        async def reply_image(img_path: Path, caption: str = "") -> bool:
            return await self.send_image(
                img_path,
                caption=caption,
                area=area,
                channel=channel,
                reference_message_id=message_id,
            )

        msg_ctx = TextMessageContext(
            area=area,
            channel=channel,
            sender_id=sender_id,
            sender_name=sender_name,
            text=text,
            is_mention_bot=is_mention_bot,
            is_private=bool(getattr(ctx.event, "is_private", False)),
            mention_uids=mention_uids,
            message_id=message_id,
            reply=reply,
            reply_image=reply_image,
            raw_message=message,
        )

        consumed_by = await self.router.dispatch_text(msg_ctx)
        if consumed_by and area and channel:
            self._announce_area = area
            self._announce_channel = channel

    async def _resolve_user_name(self, user_uid: str) -> str:
        if not user_uid or self.bot is None:
            return ""
        try:
            info = await self._fetch_person_info(user_uid)
            if info is not None:
                pid = str(getattr(info, "pid", "") or "").strip()
                if pid:
                    self._uid_to_pid[user_uid] = pid
                    self._pid_to_uid[pid] = user_uid
                name = getattr(info, "name", "") or getattr(info, "nickname", "")
                if name:
                    return str(name)
        except Exception:
            pass
        return user_uid[:8]

    async def _check_voice_channel_empty(self, event: Any) -> None:
        timeout = self.config.bot.auto_leave_empty_seconds
        if timeout <= 0 or not self._is_in_voice:
            return
        if getattr(event, "channel", "") != self._voice_channel_id:
            return

        try:
            members_res = await self.bot.channels.get_voice_channel_members(area=self._voice_area_id)
            members = members_res.channel_members.get(self._voice_channel_id, [])
            others = [m for m in members if getattr(m, "uid", "") != self.bot_uid]
            if not others:
                self._schedule_empty_leave(timeout)
        except Exception:
            logger.debug("Failed to check voice channel member count", exc_info=True)

    def _schedule_empty_leave(self, delay_seconds: int) -> None:
        self._cancel_empty_leave_timer()

        async def _leave_later() -> None:
            try:
                await asyncio.sleep(delay_seconds)
                if self._is_in_voice:
                    logger.info("Voice channel empty for %ds, leaving automatically", delay_seconds)
                    await self.leave_voice()
                    await self.send_announcement("💤 语音频道已无人，机器人已自动退出。")
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("Auto-leave task failed", exc_info=True)

        self._empty_leave_task = asyncio.create_task(_leave_later(), name="oopz-auto-leave-empty")

    def _cancel_empty_leave_timer(self) -> None:
        if self._empty_leave_task is not None:
            self._empty_leave_task.cancel()
            self._empty_leave_task = None
