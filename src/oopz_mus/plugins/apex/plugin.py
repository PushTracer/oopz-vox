"""Isolated Apex Legends Plugin (priority=20): text + voice stats/map/predator cards with 0 AI tokens."""

from __future__ import annotations

import asyncio
import logging
import re
import secrets
import time
from pathlib import Path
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
from oopz_mus.parser.voice_parser import clean_asr_text
from oopz_mus.plugins.apex.client import ApexApiClient
from oopz_mus.plugins.apex.models import (
    ApexBinding,
    ApexMapRotation,
    ApexPlayerStats,
    ApexPredatorInfo,
    normalize_platform,
)
from oopz_mus.plugins.apex.renderer import (
    ensure_default_templates,
    is_displayable_alias,
    render_map_card_html,
    render_player_card_html,
    render_predator_card_html,
)
from oopz_mus.plugins.apex.store import ApexBindingStore

logger = logging.getLogger(__name__)

_SLASH_APEX_RE = re.compile(r"^[/!！.．]\s*(?:apex|apx)\b\s*(.*)$", re.IGNORECASE | re.DOTALL)
_CN_BIND_RE = re.compile(r"^(?:绑定\s*apex|apex\s*绑定|绑定战绩)\s+(.+)$", re.IGNORECASE)
_CN_UNBIND_RE = re.compile(r"^(?:解绑\s*apex|apex\s*解绑|解绑战绩)$", re.IGNORECASE)
_CN_STATS_RE = re.compile(r"^(?:查战绩|apex\s*战绩|查\s*apex|我的战绩|战绩查询)\s*(.*)$", re.IGNORECASE)
_CN_MAP_RE = re.compile(r"^(?:apex\s*地图|查地图|现在什么图|排位什么图|地图轮换|apex\s*什么图)$", re.IGNORECASE)
_CN_PRED_RE = re.compile(r"^(?:猎杀线|猎杀分数线|apex\s*猎杀|查猎杀线|顶猎线)$", re.IGNORECASE)

_VOICE_MAP_KEYWORDS = ("什么图", "查地图", "地图轮换", "排位图", "匹配图", "换图", "哪张图")
_VOICE_PRED_KEYWORDS = ("猎杀线", "猎杀分数", "顶猎线", "顶猎分数", "猎杀门槛", "查猎杀")
_VOICE_STATS_KEYWORDS = (
    "查战绩",
    "查战记",
    "查战机",
    "看战绩",
    "看战记",
    "我的战绩",
    "我的战记",
    "查一下战绩",
    "查一下战记",
    "查一下战机",
    "查我的分数",
    "查一下我的段位",
    "我多少分",
    "我什么段位",
)


def format_player_fallback_text(stats: ApexPlayerStats) -> str:
    trackers_str = " | ".join(f"{t.name}: {t.value}" for t in stats.trackers)
    extra = f"\n追踪器：{trackers_str}" if trackers_str else ""
    return (
        f"🎯 Apex 战绩 · {stats.name} ({stats.platform})\n"
        f"段位：{stats.display_rank} ({stats.rank_score:,} RP) | 等级：Lv.{stats.level} | 状态：{stats.current_state_text}\n"
        f"当前传奇：{stats.display_legend}{extra}"
    )


def build_player_voice_summary(stats: ApexPlayerStats) -> str:
    return (
        f"查到了，{stats.name}目前是{stats.spoken_rank}，"
        f"{stats.rank_score}分，等级{stats.level}级，当前选用{stats.display_legend}。"
    )


def build_map_voice_summary(rotation: ApexMapRotation) -> str:
    return (
        f"排位现在是{rotation.ranked.current_map_cn}，还剩{rotation.ranked.remaining_text}，"
        f"下一张是{rotation.ranked.next_map_cn}；"
        f"匹配现在是{rotation.battle_royale.current_map_cn}。"
    )


def build_predator_voice_summary(info: ApexPredatorInfo) -> str:
    pc = next((p for p in info.platforms if p.platform == "PC"), None)
    if pc is None and info.platforms:
        pc = info.platforms[0]
    if pc is None:
        return "暂时没有获取到猎杀者分数线数据。"
    return f"当前{pc.platform}端猎杀者门槛是{pc.val}分，大师和猎杀一共{pc.total_masters_and_preds}人。"


class ApexPlugin(BotPlugin):
    """Self-contained Apex Legends query & esports card rendering plugin (0 AI tokens)."""

    name = "apex"
    priority = 20

    def __init__(
        self,
        config: AppConfig,
        *,
        client: ApexApiClient | None = None,
        store: ApexBindingStore | None = None,
    ) -> None:
        self.config = config
        self.apex_cfg = config.apex
        self.enabled = bool(config.apex.enabled)

        self._runtime: BotRuntime | None = None
        self._client = client or ApexApiClient(config.apex)
        self._store = store or ApexBindingStore(config.apex.bindings_file)
        self._cards_dir = Path(config.apex.cards_cache_dir)
        self._templates_dir = Path(config.apex.templates_dir)
        self._wake_words = sorted(
            [w.strip() for w in config.apex.voice_wake_words if w.strip()],
            key=len,
            reverse=True,
        )
        self._inflight_tasks: set[asyncio.Task[Any]] = set()
        self._cooldowns: dict[str, float] = {}

    async def start(self, runtime: BotRuntime) -> None:
        self._runtime = runtime
        self._cards_dir.mkdir(parents=True, exist_ok=True)
        ensure_default_templates(self._templates_dir)
        logger.info(
            "ApexPlugin ready (base_url=%s, bindings=%d, templates=%s, voice=%s)",
            self.apex_cfg.api_base_url,
            len(self._store.all_bindings()),
            self._templates_dir,
            self.apex_cfg.voice_enabled,
        )

    async def stop(self) -> None:
        for task in list(self._inflight_tasks):
            task.cancel()
        if self._inflight_tasks:
            await asyncio.gather(*self._inflight_tasks, return_exceptions=True)
            self._inflight_tasks.clear()
        await self._client.close()

    def help_section(self) -> str:
        return "\n".join(
            [
                "【Apex 战绩档案】",
                "• /apex bind <EA名|uid:数字UID> [PC|PS4|X1] 或 绑定apex <EA名>：绑定账号（重名可用 uid:数字UID）",
                "• /apex unbind 或 解绑apex：解除当前账号绑定",
                "• /apex 或 查战绩：查询战绩档案图（支持 /apex <EA名|@队友|uid:数字UID>）",
                "• /apex map 或 现在什么图：查看排位/匹配/混合模式实时地图轮换图",
                "• /apex pred 或 猎杀线：查看各平台猎杀者门槛分数线",
                "• 语音直接触发：「小欧 查战绩」 / 「小欧 现在什么图」 / 「小欧 查猎杀线」",
            ]
        )

    # -------------------- Text Command Entry --------------------

    async def on_text_message(self, ctx: TextMessageContext) -> bool:
        raw = (ctx.text or "").strip()
        if not raw:
            return False

        # 1. /apex ...
        m_slash = _SLASH_APEX_RE.match(raw)
        if m_slash:
            rest = (m_slash.group(1) or "").strip()
            self._spawn(self._handle_apex_slash(ctx, rest), name=f"apex-txt-{ctx.sender_id[:8]}")
            return True

        # 2. Chinese shortcuts
        if m_bind := _CN_BIND_RE.match(raw):
            self._spawn(
                self._handle_bind(ctx, m_bind.group(1).strip()),
                name=f"apex-bind-{ctx.sender_id[:8]}",
            )
            return True

        if _CN_UNBIND_RE.match(raw):
            await self._handle_unbind(ctx)
            return True

        if _CN_MAP_RE.match(raw):
            self._spawn(self._handle_map_text(ctx), name="apex-map-txt")
            return True

        if _CN_PRED_RE.match(raw):
            self._spawn(self._handle_pred_text(ctx), name="apex-pred-txt")
            return True

        if m_stats := _CN_STATS_RE.match(raw):
            arg = (m_stats.group(1) or "").strip()
            self._spawn(
                self._handle_stats_text(ctx, arg),
                name=f"apex-stats-{ctx.sender_id[:8]}",
            )
            return True

        return False

    # -------------------- Voice Transcript Entry --------------------

    async def on_voice_transcript(self, ctx: VoiceTranscriptContext) -> bool:
        if not self.apex_cfg.voice_enabled:
            return False

        cleaned = clean_asr_text(ctx.raw_transcript)
        if not cleaned:
            return False

        body = self._extract_after_wake_word(cleaned)
        compact_full = cleaned.replace(" ", "").lower()

        # Allow wake-word-prefixed commands OR direct unprefixed Apex commands (do not steal
        # utterances explicitly addressed to another AI wake word like "洛琪希 查战绩")
        if body is not None:
            target = body.replace(" ", "").lower()
        elif compact_full.startswith(
            (
                "查战绩",
                "查战记",
                "查战机",
                "帮我查战绩",
                "帮我查战记",
                "给我查战绩",
                "查我的战绩",
                "查我的战记",
                "apex什么图",
                "apex地图",
                "查猎杀线",
            )
        ):
            target = compact_full
        else:
            return False

        if not self._check_cooldown(f"voice:{ctx.speaker_uid}", seconds=3.0):
            return True

        if any(k in target for k in _VOICE_MAP_KEYWORDS):
            logger.info("[ApexPlugin VOICE] uid=%s action=map raw=%r", ctx.speaker_uid, cleaned)
            self._spawn(self._handle_map_voice(ctx), name="apex-map-voice")
            return True

        if any(k in target for k in _VOICE_PRED_KEYWORDS):
            logger.info("[ApexPlugin VOICE] uid=%s action=pred raw=%r", ctx.speaker_uid, cleaned)
            self._spawn(self._handle_pred_voice(ctx), name="apex-pred-voice")
            return True

        if any(k in target for k in _VOICE_STATS_KEYWORDS) or (
            ("apex" in target or "派克斯" in target) and any(k in target for k in ("战绩", "段位", "多少分"))
        ):
            logger.info("[ApexPlugin VOICE] uid=%s action=stats raw=%r", ctx.speaker_uid, cleaned)
            self._spawn(self._handle_stats_voice(ctx), name=f"apex-stats-voice-{ctx.speaker_uid}")
            return True

        return False

    # -------------------- Text Command Implementations --------------------

    async def _handle_apex_slash(self, ctx: TextMessageContext, rest: str) -> None:
        if not rest or rest.lower() in {"me", "self", "我的"}:
            await self._handle_stats_text(ctx, "")
            return

        parts = rest.split()
        sub = parts[0].lower()
        tail = rest[len(parts[0]) :].strip()

        if sub in {"bind", "绑定"}:
            await self._handle_bind(ctx, tail)
            return
        if sub in {"unbind", "解绑"}:
            await self._handle_unbind(ctx)
            return
        if sub in {"map", "maps", "地图", "轮换"}:
            await self._handle_map_text(ctx)
            return
        if sub in {"pred", "predator", "猎杀", "猎杀线", "顶猎"}:
            await self._handle_pred_text(ctx)
            return
        if sub in {"help", "帮助"}:
            if ctx.reply:
                await ctx.reply(self.help_section())
            return

        await self._handle_stats_text(ctx, rest)

    async def _handle_bind(self, ctx: TextMessageContext, arg: str) -> None:
        parts = arg.split()
        if not parts:
            if ctx.reply:
                await ctx.reply(
                    "请提供你的 EA 账号名或数字 UID，例如：`/apex bind YourEAName`、`/apex bind uid:10086123456` 或 `/apex bind YourEAName PS4`"
                )
            return

        raw_target = parts[0].strip()
        platform = normalize_platform(
            parts[1] if len(parts) >= 2 else None,
            default=self.apex_cfg.default_platform,
        )

        # Support binding directly by EA numeric UID (e.g. `uid:10086123456` or >=9-digit integer)
        uid_arg = ""
        player_arg = ""
        if raw_target.lower().startswith("uid:"):
            uid_arg = raw_target[4:].strip()
        elif raw_target.isdigit() and len(raw_target) >= 9:
            uid_arg = raw_target
        else:
            player_arg = raw_target

        try:
            stats = await self._client.fetch_player(
                player=player_arg,
                uid=uid_arg,
                platform=platform,
                force=True,
            )
        except Exception as exc:
            if ctx.reply:
                await ctx.reply(f"❌ 绑定校验失败：{exc}")
            return

        agora_pid = ""
        if self._runtime is not None:
            agora_pid = await self._runtime.resolve_user_pid(ctx.sender_id) or ""

        clean_alias = (
            ctx.sender_name
            if is_displayable_alias(ctx.sender_name, player_name=stats.name, oopz_uid=ctx.sender_id)
            else ""
        )
        binding = ApexBinding(
            oopz_uid=ctx.sender_id,
            ea_name=stats.name,
            platform=stats.platform,
            ea_uid=stats.uid,
            agora_pid=agora_pid,
            alias=clean_alias,
        )
        self._store.bind(binding)

        if ctx.reply:
            await ctx.reply(
                f"✅ 绑定成功！\n"
                f"EA 账号：{stats.name} ({stats.platform}) | 当前段位：{stats.display_rank} ({stats.rank_score:,} RP)\n"
                f"之后发 `查战绩` 或在语音频道喊「小欧 查战绩」就能直接出战绩图！"
            )

    async def _handle_unbind(self, ctx: TextMessageContext) -> None:
        removed = self._store.unbind(ctx.sender_id)
        if ctx.reply:
            if removed:
                await ctx.reply(f"🗑️ 已解除 Apex 账号 `{removed.ea_name}` 的绑定。")
            else:
                await ctx.reply("你当前还没有绑定 Apex 账号。")

    async def _handle_stats_text(self, ctx: TextMessageContext, arg: str) -> None:
        binding: ApexBinding | None = None
        player_query = ""
        platform = self.apex_cfg.default_platform
        alias = ""

        # Check if @mentioning a teammate
        bot_uid = self._runtime.bot_uid if self._runtime else ""
        non_bot_mentions = [u for u in ctx.mention_uids if u and u != bot_uid]

        if non_bot_mentions:
            target_uid = non_bot_mentions[0]
            binding = self._store.get_by_oopz_uid(target_uid)
            if binding is None:
                if ctx.reply:
                    await ctx.reply("❌ 你 @ 的队友还没有绑定 Apex 账号，请让他先发 `/apex bind <EA名>`。")
                return
        elif not arg:
            binding = self._store.get_by_oopz_uid(ctx.sender_id)
            if binding is None:
                if ctx.reply:
                    await ctx.reply("你还没有绑定 Apex 账号，先发 `/apex bind <EA游戏名>` 绑定一次吧！")
                return
            # Refresh agora_pid in background if missing
            if not binding.agora_pid and self._runtime:
                pid = await self._runtime.resolve_user_pid(ctx.sender_id)
                if pid:
                    self._store.update_agora_pid(ctx.sender_id, pid)
        else:
            cleaned_arg = re.sub(r"@\S+", "", arg).strip()
            parts = cleaned_arg.split()
            if not parts:
                binding = self._store.get_by_oopz_uid(ctx.sender_id)
            else:
                maybe_bound = self._store.find_by_alias_or_name(parts[0])
                if maybe_bound is not None and len(parts) == 1:
                    binding = maybe_bound
                else:
                    player_query = parts[0]
                    if len(parts) >= 2:
                        platform = normalize_platform(parts[1], default=platform)

        try:
            if binding is not None:
                if is_displayable_alias(binding.alias, player_name=binding.ea_name, oopz_uid=binding.oopz_uid):
                    alias = binding.alias
                elif binding.oopz_uid == ctx.sender_id and is_displayable_alias(
                    ctx.sender_name, player_name=binding.ea_name, oopz_uid=ctx.sender_id
                ):
                    alias = ctx.sender_name
                else:
                    alias = ""
                stats = await self._client.fetch_player(
                    player=binding.ea_name,
                    uid=binding.ea_uid,
                    platform=binding.platform,
                )
            elif player_query.lower().startswith("uid:"):
                stats = await self._client.fetch_player(
                    uid=player_query[4:].strip(),
                    platform=platform,
                )
            elif player_query.isdigit() and len(player_query) >= 9:
                stats = await self._client.fetch_player(
                    uid=player_query,
                    platform=platform,
                )
            else:
                stats = await self._client.fetch_player(player=player_query, platform=platform)
        except Exception as exc:
            if ctx.reply:
                await ctx.reply(f"❌ 查询 Apex 战绩失败：{exc}")
            return

        await self._send_card_to_text_ctx(
            ctx,
            html_content=render_player_card_html(stats, alias=alias, templates_dir=self._templates_dir),
            width=1040,
            fallback_text=format_player_fallback_text(stats),
        )

    async def _handle_map_text(self, ctx: TextMessageContext) -> None:
        try:
            rotation = await self._client.fetch_map_rotation()
        except Exception as exc:
            if ctx.reply:
                await ctx.reply(f"❌ 获取 Apex 地图轮换失败：{exc}")
            return

        fallback = (
            f"🗺️ Apex 地图轮换\n"
            f"• 排位：{rotation.ranked.current_map_cn}（剩余 {rotation.ranked.remaining_text}，下张 {rotation.ranked.next_map_cn}）\n"
            f"• 匹配：{rotation.battle_royale.current_map_cn}（剩余 {rotation.battle_royale.remaining_text}，下张 {rotation.battle_royale.next_map_cn}）"
        )
        await self._send_card_to_text_ctx(
            ctx,
            html_content=render_map_card_html(rotation, templates_dir=self._templates_dir),
            width=820,
            fallback_text=fallback,
        )

    async def _handle_pred_text(self, ctx: TextMessageContext) -> None:
        try:
            info = await self._client.fetch_predator()
        except Exception as exc:
            if ctx.reply:
                await ctx.reply(f"❌ 获取 Apex 猎杀线失败：{exc}")
            return

        lines = ["👑 Apex 猎杀者分数线："]
        for p in info.platforms:
            lines.append(f"• {p.platform_label}：{p.val:,} RP（大师+猎杀 {p.total_masters_and_preds:,} 人）")
        await self._send_card_to_text_ctx(
            ctx,
            html_content=render_predator_card_html(info, templates_dir=self._templates_dir),
            width=780,
            fallback_text="\n".join(lines),
        )

    # -------------------- Voice Command Implementations --------------------

    async def _resolve_voice_binding(self, speaker_uid: str) -> ApexBinding | None:
        """Resolve an Agora numeric speaker UID to a persisted ApexBinding, backfilling missing PIDs."""
        pid = str(speaker_uid or "").strip()
        if not pid:
            return None

        binding = self._store.get_by_agora_pid(pid)
        if binding is not None:
            return binding

        if self._runtime is None:
            return None

        oopz_uid = await self._runtime.resolve_speaker_oopz_uid(pid)
        if oopz_uid:
            binding = self._store.get_by_oopz_uid(oopz_uid)
            if binding is not None:
                self._store.update_agora_pid(oopz_uid, pid)
                return binding

        # Fallback backfill: if channel-member scan missed or lagged, resolve PID for any bound
        # user whose `agora_pid` has not yet been persisted.
        for candidate in self._store.all_bindings():
            if candidate.agora_pid:
                continue
            resolved_pid = await self._runtime.resolve_user_pid(candidate.oopz_uid)
            if resolved_pid:
                self._store.update_agora_pid(candidate.oopz_uid, resolved_pid)
                if resolved_pid == pid:
                    return candidate

        return None

    async def execute_action(
        self,
        action: str,
        params: dict[str, Any],
        ctx: BotActionContext,
    ) -> BotActionResult | None:
        if action not in {"apex_stats", "apex_map", "apex_predator"}:
            return None
        if self._runtime is None:
            return BotActionResult(ok=False, message="Apex 插件尚未初始化。")

        async def _deliver_card(html_content: str, *, width: int, fallback_text: str) -> bool:
            if ctx.source == "text":
                text_ctx = TextMessageContext(
                    area=ctx.area,
                    channel=ctx.channel,
                    sender_id=ctx.sender_id,
                    sender_name=ctx.sender_name,
                    text="",
                    message_id=ctx.message_id,
                    reply=ctx.reply,
                    reply_image=ctx.reply_image,
                )
                await self._send_card_to_text_ctx(
                    text_ctx,
                    html_content=html_content,
                    width=width,
                    fallback_text=fallback_text,
                )
                return True
            await self._send_card_announcement(
                html_content=html_content,
                width=width,
                fallback_text=fallback_text,
            )
            return True

        if action == "apex_map":
            try:
                rotation = await self._client.fetch_map_rotation()
            except Exception as exc:
                return BotActionResult(ok=False, message=f"获取 Apex 地图轮换失败：{exc}")

            fallback = (
                f"🗺️ Apex 地图：排位 {rotation.ranked.current_map_cn}（剩 {rotation.ranked.remaining_text}，"
                f"下张 {rotation.ranked.next_map_cn}） | 匹配 {rotation.battle_royale.current_map_cn}"
            )
            await _deliver_card(
                render_map_card_html(rotation, templates_dir=self._templates_dir),
                width=820,
                fallback_text=fallback,
            )
            summary = build_map_voice_summary(rotation)
            return BotActionResult(
                ok=True,
                message=fallback,
                spoken_summary=summary,
                card_sent=True,
                needs_followup_reply=True,
            )

        if action == "apex_predator":
            try:
                info = await self._client.fetch_predator()
            except Exception as exc:
                return BotActionResult(ok=False, message=f"获取 Apex 猎杀线失败：{exc}")

            summary = build_predator_voice_summary(info)
            await _deliver_card(
                render_predator_card_html(info, templates_dir=self._templates_dir),
                width=780,
                fallback_text=f"👑 {summary}",
            )
            return BotActionResult(
                ok=True,
                message=summary,
                spoken_summary=summary,
                card_sent=True,
                needs_followup_reply=True,
            )

        # action == "apex_stats"
        player_arg = str(params.get("player") or "").strip()
        platform = normalize_platform(
            str(params.get("platform") or "").strip() or None,
            default=self.apex_cfg.default_platform,
        )
        binding: ApexBinding | None = None
        if player_arg:
            binding = self._store.find_by_alias_or_name(player_arg)
        else:
            if ctx.sender_id:
                binding = self._store.get_by_oopz_uid(ctx.sender_id)
                if binding is not None and not binding.agora_pid:
                    pid = await self._runtime.resolve_user_pid(ctx.sender_id)
                    if pid:
                        self._store.update_agora_pid(ctx.sender_id, pid)
            if binding is None and ctx.speaker_uid:
                binding = await self._resolve_voice_binding(ctx.speaker_uid)

            if binding is None:
                return BotActionResult(
                    ok=False,
                    message="你还没有绑定 Apex 账号，请先在文字频道发送 `/apex bind 你的EA游戏名`（或 `/apex bind uid:数字UID`）完成绑定。",
                    spoken_summary="你还没有绑定 Apex 账号，先在文字频道发绑定指令绑定一下吧。",
                )

        try:
            if binding is not None:
                stats = await self._client.fetch_player(
                    player=binding.ea_name,
                    uid=binding.ea_uid,
                    platform=binding.platform,
                )
            elif player_arg.lower().startswith("uid:"):
                stats = await self._client.fetch_player(uid=player_arg[4:].strip(), platform=platform)
            elif player_arg.isdigit() and len(player_arg) >= 9:
                stats = await self._client.fetch_player(uid=player_arg, platform=platform)
            else:
                stats = await self._client.fetch_player(player=player_arg, platform=platform)
        except Exception as exc:
            return BotActionResult(ok=False, message=f"查询 Apex 战绩失败：{exc}")

        alias = binding.alias if binding is not None else ""
        fallback = format_player_fallback_text(stats)
        await _deliver_card(
            render_player_card_html(stats, alias=alias, templates_dir=self._templates_dir),
            width=1040,
            fallback_text=fallback,
        )
        summary = build_player_voice_summary(stats)
        return BotActionResult(
            ok=True,
            message=fallback,
            spoken_summary=summary,
            card_sent=True,
            needs_followup_reply=True,
        )

    async def _handle_stats_voice(self, ctx: VoiceTranscriptContext) -> None:
        if self._runtime is None:
            return

        binding = await self._resolve_voice_binding(ctx.speaker_uid)

        if binding is None:
            msg = "你还没有绑定 Apex 账号，先在文字频道发 `/apex bind 你的EA游戏名` 绑定一下吧！"
            await self._runtime.send_announcement(f"🎙️ {msg}")
            if self.apex_cfg.voice_tts_summary:
                await self._speak_summary("你还没有绑定 Apex 账号，先在文字频道绑定一下吧。")
            return

        try:
            stats = await self._client.fetch_player(
                player=binding.ea_name,
                uid=binding.ea_uid,
                platform=binding.platform,
            )
        except Exception as exc:
            await self._runtime.send_announcement(f"🎙️ 查询 Apex 战绩失败：{exc}")
            return

        await self._send_card_announcement(
            html_content=render_player_card_html(stats, alias=binding.alias, templates_dir=self._templates_dir),
            width=1040,
            fallback_text=f"🎙️ {format_player_fallback_text(stats)}",
        )
        if self.apex_cfg.voice_tts_summary:
            await self._speak_summary(build_player_voice_summary(stats))

    async def _handle_map_voice(self, ctx: VoiceTranscriptContext) -> None:
        if self._runtime is None:
            return
        try:
            rotation = await self._client.fetch_map_rotation()
        except Exception as exc:
            await self._runtime.send_announcement(f"🎙️ 获取 Apex 地图失败：{exc}")
            return

        fallback = (
            f"🎙️ Apex 地图：排位 {rotation.ranked.current_map_cn}（剩 {rotation.ranked.remaining_text}）"
            f" | 匹配 {rotation.battle_royale.current_map_cn}"
        )
        await self._send_card_announcement(
            html_content=render_map_card_html(rotation, templates_dir=self._templates_dir),
            width=820,
            fallback_text=fallback,
        )
        if self.apex_cfg.voice_tts_summary:
            await self._speak_summary(build_map_voice_summary(rotation))

    async def _handle_pred_voice(self, ctx: VoiceTranscriptContext) -> None:
        if self._runtime is None:
            return
        try:
            info = await self._client.fetch_predator()
        except Exception as exc:
            await self._runtime.send_announcement(f"🎙️ 获取 Apex 猎杀线失败：{exc}")
            return

        await self._send_card_announcement(
            html_content=render_predator_card_html(info, templates_dir=self._templates_dir),
            width=780,
            fallback_text=f"🎙️ {build_predator_voice_summary(info)}",
        )
        if self.apex_cfg.voice_tts_summary:
            await self._speak_summary(build_predator_voice_summary(info))

    # -------------------- Rendering & Delivery Helpers --------------------

    async def _render_card_png(self, html_content: str, *, width: int) -> Path:
        assert self._runtime is not None
        out_path = self._cards_dir / f"card_{secrets.token_hex(6)}.png"
        await self._runtime.render_html_to_png(html_content, out_path, width=width, selector="#card")
        self._prune_old_cards(keep=out_path)
        return out_path

    async def _send_card_to_text_ctx(
        self,
        ctx: TextMessageContext,
        *,
        html_content: str,
        width: int,
        fallback_text: str,
    ) -> None:
        try:
            png_path = await self._render_card_png(html_content, width=width)
            if ctx.reply_image is not None:
                ok = await ctx.reply_image(png_path, "")
                if ok:
                    return
            if self._runtime is not None:
                ok = await self._runtime.send_image(
                    png_path,
                    area=ctx.area,
                    channel=ctx.channel,
                    reference_message_id=ctx.message_id,
                )
                if ok:
                    return
        except Exception as exc:
            logger.warning("Apex card PNG render/send failed, falling back to text: %s", exc)

        if ctx.reply is not None:
            await ctx.reply(fallback_text)

    async def _send_card_announcement(
        self,
        *,
        html_content: str,
        width: int,
        fallback_text: str,
    ) -> None:
        if self._runtime is None:
            return
        try:
            png_path = await self._render_card_png(html_content, width=width)
            ok = await self._runtime.send_image(png_path)
            if ok:
                return
        except Exception as exc:
            logger.warning("Apex voice card render/send failed, falling back to text: %s", exc)
        await self._runtime.send_announcement(fallback_text)

    async def _speak_summary(self, text: str) -> None:
        if self._runtime is None or not self._runtime.is_in_voice:
            return
        try:
            await self._runtime.speak_text(
                text,
                volume=self.apex_cfg.tts_volume,
                duck_music=self.apex_cfg.tts_duck_music,
                duck_ratio=self.apex_cfg.tts_duck_ratio,
            )
        except Exception as exc:
            logger.debug("Apex TTS summary failed (non-fatal): %s", exc)

    def _extract_after_wake_word(self, cleaned: str) -> str | None:
        lower = cleaned.lower()
        for wake in self._wake_words:
            idx = lower.find(wake.lower())
            if idx != -1 and idx <= 4:
                return cleaned[idx + len(wake) :].strip()
        return None

    def _check_cooldown(self, key: str, *, seconds: float) -> bool:
        now = time.monotonic()
        if (now - self._cooldowns.get(key, 0.0)) < seconds:
            return False
        self._cooldowns[key] = now
        return True

    def _prune_old_cards(self, *, keep: Path, max_files: int = 16) -> None:
        try:
            files = sorted(
                (p for p in self._cards_dir.glob("card_*.png") if p.is_file() and p != keep),
                key=lambda p: p.stat().st_mtime,
            )
            while len(files) >= max_files:
                files.pop(0).unlink(missing_ok=True)
        except OSError:
            pass

    def _spawn(self, coro: Any, *, name: str) -> None:
        async def _guarded() -> None:
            try:
                await coro
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Isolated error in ApexPlugin task (%s)", name)

        task = asyncio.create_task(_guarded(), name=name)
        self._inflight_tasks.add(task)
        task.add_done_callback(self._inflight_tasks.discard)
