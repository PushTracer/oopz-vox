"""Isolated Deadlock (死锁) Plugin (priority=25): text + voice + AI action stats & meta cards."""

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
from oopz_mus.plugins.deadlock.client import DeadlockApiClient
from oopz_mus.plugins.deadlock.models import (
    DeadlockBinding,
    DeadlockMetaHero,
    DeadlockPlayerStats,
    parse_steam_account_id,
)
from oopz_mus.plugins.deadlock.renderer import (
    ensure_default_templates,
    is_displayable_alias,
    render_meta_card_html,
    render_player_card_html,
)
from oopz_mus.plugins.deadlock.store import DeadlockBindingStore

logger = logging.getLogger(__name__)

_SLASH_DL_RE = re.compile(r"^[/!！.．]\s*(?:dl|deadlock|死锁)\b\s*(.*)$", re.IGNORECASE | re.DOTALL)
_CN_BIND_RE = re.compile(r"^(?:绑定\s*(?:死锁|deadlock|dl)|(?:死锁|deadlock|dl)\s*绑定)\s+(.+)$", re.IGNORECASE)
_CN_UNBIND_RE = re.compile(r"^(?:解绑\s*(?:死锁|deadlock|dl)|(?:死锁|deadlock|dl)\s*解绑)$", re.IGNORECASE)
_CN_META_RE = re.compile(
    r"^(?:(?:死锁|deadlock|dl)\s*(?:英雄榜|胜率榜?|强势英雄|meta|版本强势|英雄胜率)|查\s*(?:死锁|deadlock)\s*(?:英雄榜|胜率))$",
    re.IGNORECASE,
)
_CN_STATS_RE = re.compile(
    r"^(?:查\s*(?:死锁|deadlock)(?:\s*战绩)?|(?:死锁|deadlock)\s*战绩|我的\s*(?:死锁|deadlock)(?:\s*战绩)?)\s*(.*)$",
    re.IGNORECASE,
)

_VOICE_GAME_HINTS = ("死锁", "思索", "死所", "死索", "deadlock", "代德洛克")
_VOICE_META_KEYWORDS = ("英雄榜", "胜率榜", "英雄胜率", "强势英雄", "什么英雄厉害", "什么英雄强", "版本强势")
_VOICE_STATS_KEYWORDS = ("战绩", "战记", "战机", "段位", "多少分", "什么段位", "胜率", "数据")


def format_player_fallback_text(stats: DeadlockPlayerStats) -> str:
    top_str = ""
    if stats.top_heroes:
        top_items = [
            f"{h.hero_name}({h.matches}场 {h.win_rate:.0f}%胜)"
            for h in stats.top_heroes[:3]
        ]
        top_str = "\n常用英雄：" + " | ".join(top_items)
    recent_str = f" | 近{len(stats.recent_matches)}场：{stats.recent_record_text}" if stats.recent_matches else ""
    return (
        f"🔮 Deadlock 死锁战绩 · {stats.steam_name} (ID: {stats.account_id})\n"
        f"段位：{stats.display_rank} | 总场次：{stats.total_matches} 场（胜率 {stats.win_rate:.1f}%）{recent_str}\n"
        f"场均 KDA：{stats.avg_kills:.1f}/{stats.avg_deaths:.1f}/{stats.avg_assists:.1f}（{stats.kda_ratio:.2f}）"
        f" | 分均魂数：{stats.avg_souls_per_min:.0f} | 分均伤害：{stats.avg_damage_per_min:.0f}{top_str}"
    )


def build_player_voice_summary(stats: DeadlockPlayerStats) -> str:
    hero_part = ""
    if stats.top_heroes:
        h0 = stats.top_heroes[0]
        hero_part = f"，最常用{h0.hero_name}，玩了{h0.matches}场胜率{h0.win_rate:.0f}%"
    return (
        f"查到了，{stats.steam_name}死锁目前是{stats.spoken_rank}，"
        f"总共{stats.total_matches}场，总胜率{stats.win_rate:.1f}%，"
        f"场均KDA{stats.kda_ratio:.2f}{hero_part}。"
    )


def format_meta_fallback_text(heroes: list[DeadlockMetaHero]) -> str:
    if not heroes:
        return "暂时没有获取到 Deadlock 全服英雄胜率数据。"
    lines = ["🔮 Deadlock 近 14 天全服英雄胜率榜（Top 8）："]
    for idx, h in enumerate(heroes[:8], start=1):
        lines.append(
            f"{idx}. {h.hero_name} — 胜率 {h.win_rate:.1f}% | 登场 {h.pick_rate:.1f}% | KDA {h.avg_kda:.2f} ({h.matches:,}场)"
        )
    return "\n".join(lines)


def build_meta_voice_summary(heroes: list[DeadlockMetaHero]) -> str:
    if not heroes:
        return "暂时没有获取到死锁全服英雄胜率数据。"
    top3 = "、".join(f"{h.hero_name}胜率{h.win_rate:.1f}%" for h in heroes[:3])
    return f"死锁最近14天胜率前三的英雄分别是：{top3}。"


class DeadlockPlugin(BotPlugin):
    """Self-contained Deadlock (死锁) stats & hero meta plugin (0 AI tokens for direct commands)."""

    name = "deadlock"
    priority = 25

    def __init__(
        self,
        config: AppConfig,
        *,
        client: DeadlockApiClient | None = None,
        store: DeadlockBindingStore | None = None,
    ) -> None:
        self.config = config
        self.dl_cfg = config.deadlock
        self.enabled = bool(config.deadlock.enabled)

        self._runtime: BotRuntime | None = None
        self._client = client or DeadlockApiClient(config.deadlock)
        self._store = store or DeadlockBindingStore(config.deadlock.bindings_file)
        self._cards_dir = Path(config.deadlock.cards_cache_dir)
        self._templates_dir = Path(config.deadlock.templates_dir)
        self._wake_words = sorted(
            [w.strip() for w in config.deadlock.voice_wake_words if w.strip()],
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
            "DeadlockPlugin ready (base_url=%s, bindings=%d, templates=%s, voice=%s)",
            self.dl_cfg.api_base_url,
            len(self._store.all_bindings()),
            self._templates_dir,
            self.dl_cfg.voice_enabled,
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
                "【Deadlock 死锁战绩】",
                "• /dl bind <Steam名|SteamID64|好友码> 或 绑定死锁 <ID>：绑定死锁账号（重名可用 `/dl search 名字` 查数字ID）",
                "• /dl unbind 或 解绑死锁：解除当前账号绑定",
                "• /dl [Steam名|@队友|SteamID] 或 死锁战绩：生成高清死锁战绩卡（段位、常用英雄、近8场明细）",
                "• /dl meta 或 死锁英雄榜：查看近14天全服英雄胜率榜卡片",
                "• /dl search <Steam名>：搜索同名 Steam 玩家及对应数字 Account ID",
                "• 语音直接触发：「小欧 查死锁战绩」 / 「小欧 死锁英雄榜」（也可用 AI 唤醒词直接说）",
            ]
        )

    # -------------------- Text Command Entry --------------------

    async def on_text_message(self, ctx: TextMessageContext) -> bool:
        raw = (ctx.text or "").strip()
        if not raw:
            return False

        m_slash = _SLASH_DL_RE.match(raw)
        if m_slash:
            rest = (m_slash.group(1) or "").strip()
            self._spawn(self._handle_dl_slash(ctx, rest), name=f"dl-txt-{ctx.sender_id[:8]}")
            return True

        if m_bind := _CN_BIND_RE.match(raw):
            self._spawn(
                self._handle_bind(ctx, m_bind.group(1).strip()),
                name=f"dl-bind-{ctx.sender_id[:8]}",
            )
            return True

        if _CN_UNBIND_RE.match(raw):
            await self._handle_unbind(ctx)
            return True

        if _CN_META_RE.match(raw):
            self._spawn(self._handle_meta_text(ctx), name="dl-meta-txt")
            return True

        if m_stats := _CN_STATS_RE.match(raw):
            arg = (m_stats.group(1) or "").strip()
            self._spawn(
                self._handle_stats_text(ctx, arg),
                name=f"dl-stats-{ctx.sender_id[:8]}",
            )
            return True

        return False

    # -------------------- Voice Transcript Entry --------------------

    async def on_voice_transcript(self, ctx: VoiceTranscriptContext) -> bool:
        if not self.dl_cfg.voice_enabled:
            return False

        cleaned = clean_asr_text(ctx.raw_transcript)
        if not cleaned:
            return False

        body = self._extract_after_wake_word(cleaned)
        compact_full = cleaned.replace(" ", "").lower()

        if body is not None:
            target = body.replace(" ", "").lower()
            has_game = any(g in target for g in _VOICE_GAME_HINTS)
            if not has_game:
                return False
        else:
            # Without wake word, require explicit Deadlock game name + stats/meta keyword
            if not any(g in compact_full for g in ("死锁", "deadlock")):
                return False
            target = compact_full

        if any(k in target for k in _VOICE_META_KEYWORDS):
            if not self._check_cooldown(f"voice:{ctx.speaker_uid}", seconds=3.0):
                return True
            logger.info("[DeadlockPlugin VOICE] uid=%s action=meta raw=%r", ctx.speaker_uid, cleaned)
            self._spawn(self._handle_meta_voice(ctx), name="dl-meta-voice")
            return True

        if any(k in target for k in _VOICE_STATS_KEYWORDS):
            if not self._check_cooldown(f"voice:{ctx.speaker_uid}", seconds=3.0):
                return True
            logger.info("[DeadlockPlugin VOICE] uid=%s action=stats raw=%r", ctx.speaker_uid, cleaned)
            self._spawn(self._handle_stats_voice(ctx), name=f"dl-stats-voice-{ctx.speaker_uid}")
            return True

        return False

    # -------------------- Text Command Implementations --------------------

    async def _handle_dl_slash(self, ctx: TextMessageContext, rest: str) -> None:
        if not rest or rest.lower() in {"me", "self", "我的"}:
            await self._handle_stats_text(ctx, "")
            return

        parts = rest.split(None, 1)
        sub = parts[0].lower()
        tail = parts[1].strip() if len(parts) > 1 else ""

        if sub in {"bind", "绑定"}:
            await self._handle_bind(ctx, tail)
            return
        if sub in {"unbind", "解绑"}:
            await self._handle_unbind(ctx)
            return
        if sub in {"meta", "hero", "heroes", "英雄", "英雄榜", "胜率", "胜率榜", "强势"}:
            await self._handle_meta_text(ctx)
            return
        if sub in {"search", "find", "搜", "搜索", "查号"}:
            await self._handle_search_text(ctx, tail)
            return
        if sub in {"help", "帮助"}:
            if ctx.reply:
                await ctx.reply(self.help_section())
            return

        await self._handle_stats_text(ctx, rest)

    async def _handle_search_text(self, ctx: TextMessageContext, query: str) -> None:
        if not query:
            if ctx.reply:
                await ctx.reply("请提供要搜索的 Steam 昵称，例如：`/dl search YourSteamName`")
            return
        try:
            candidates = await self._client.search_steam_players(query, limit=5)
        except Exception as exc:
            if ctx.reply:
                await ctx.reply(f"❌ 搜索 Steam 玩家失败：{exc}")
            return

        if not candidates:
            if ctx.reply:
                await ctx.reply(f"未在 Deadlock 玩家库中找到与「{query}」匹配的账号，建议使用 Steam 好友码或 SteamID64 直接绑定。")
            return

        lines = [f"🔍 Deadlock Steam 玩家搜索「{query}」（复制数字 ID 用 `/dl bind <ID>` 精准绑定）："]
        for idx, item in enumerate(candidates[:5], start=1):
            aid = item.get("account_id")
            name = item.get("personaname") or f"Player_{aid}"
            recent = item.get("matches_played_last_30d") or 0
            lines.append(f"{idx}. **{name}** — ID: `{aid}`（近30天 {recent} 场）")
        if ctx.reply:
            await ctx.reply("\n".join(lines))

    async def _handle_bind(self, ctx: TextMessageContext, arg: str) -> None:
        raw_target = (arg or "").strip()
        if not raw_target:
            if ctx.reply:
                await ctx.reply(
                    "请提供你的 Steam 好友码、SteamID64、Steam 个人页链接或昵称，例如：\n"
                    "`/dl bind 123456789`、`/dl bind 76561198000000000` 或 `/dl bind YourSteamName`"
                )
            return

        try:
            account_id, steam_name, _ = await self._client.resolve_account(raw_target)
            stats = await self._client.fetch_player_stats(
                account_id,
                steam_name_hint=steam_name,
                force=True,
            )
        except Exception as exc:
            if ctx.reply:
                await ctx.reply(f"❌ 死锁账号绑定校验失败：{exc}")
            return

        agora_pid = ""
        if self._runtime is not None:
            agora_pid = await self._runtime.resolve_user_pid(ctx.sender_id) or ""

        clean_alias = (
            ctx.sender_name
            if is_displayable_alias(ctx.sender_name, player_name=stats.steam_name, oopz_uid=ctx.sender_id)
            else ""
        )
        binding = DeadlockBinding(
            oopz_uid=ctx.sender_id,
            account_id=stats.account_id,
            steam_name=stats.steam_name,
            agora_pid=agora_pid,
            alias=clean_alias,
        )
        self._store.bind(binding)

        if ctx.reply:
            await ctx.reply(
                f"✅ 死锁账号绑定成功！\n"
                f"Steam 玩家：{stats.steam_name} (ID: `{stats.account_id}`) | 段位：{stats.display_rank} | "
                f"总场次：{stats.total_matches} 场（胜率 {stats.win_rate:.1f}%）\n"
                f"之后发 `死锁战绩`、`/dl` 或在语音频道喊「查死锁战绩」就能直接出高清战绩卡！"
            )

    async def _handle_unbind(self, ctx: TextMessageContext) -> None:
        removed = self._store.unbind(ctx.sender_id)
        if ctx.reply:
            if removed:
                await ctx.reply(f"🗑️ 已解除死锁账号 `{removed.steam_name}` (ID: `{removed.account_id}`) 的绑定。")
            else:
                await ctx.reply("你当前还没有绑定死锁账号。")

    async def _handle_stats_text(self, ctx: TextMessageContext, arg: str) -> None:
        binding: DeadlockBinding | None = None
        account_id: int | None = None
        name_hint = ""
        alias = ""

        bot_uid = self._runtime.bot_uid if self._runtime else ""
        non_bot_mentions = [u for u in ctx.mention_uids if u and u != bot_uid]

        if non_bot_mentions:
            target_uid = non_bot_mentions[0]
            binding = self._store.get_by_oopz_uid(target_uid)
            if binding is None:
                if ctx.reply:
                    await ctx.reply("❌ 你 @ 的队友还没有绑定死锁账号，请让他先发 `/dl bind <SteamID或昵称>`。")
                return
        elif not arg:
            binding = self._store.get_by_oopz_uid(ctx.sender_id)
            if binding is None:
                if ctx.reply:
                    await ctx.reply("你还没有绑定死锁账号，先发 `/dl bind <Steam好友码或昵称>` 绑定一次吧！")
                return
            if not binding.agora_pid and self._runtime:
                pid = await self._runtime.resolve_user_pid(ctx.sender_id)
                if pid:
                    self._store.update_agora_pid(ctx.sender_id, pid)
        else:
            cleaned_arg = re.sub(r"@\S+", "", arg).strip()
            if not cleaned_arg:
                binding = self._store.get_by_oopz_uid(ctx.sender_id)
            else:
                maybe_bound = self._store.find_by_alias_or_name(cleaned_arg)
                if maybe_bound is not None:
                    binding = maybe_bound
                else:
                    parsed_id = parse_steam_account_id(cleaned_arg)
                    if parsed_id is not None:
                        account_id = parsed_id
                    else:
                        try:
                            account_id, name_hint, _ = await self._client.resolve_account(cleaned_arg)
                        except Exception as exc:
                            if ctx.reply:
                                await ctx.reply(f"❌ 未找到死锁玩家「{cleaned_arg}」：{exc}")
                            return

        try:
            if binding is not None:
                account_id = binding.account_id
                name_hint = binding.steam_name
                if is_displayable_alias(binding.alias, player_name=binding.steam_name, oopz_uid=binding.oopz_uid):
                    alias = binding.alias
                elif binding.oopz_uid == ctx.sender_id and is_displayable_alias(
                    ctx.sender_name, player_name=binding.steam_name, oopz_uid=ctx.sender_id
                ):
                    alias = ctx.sender_name
            if account_id is None:
                if ctx.reply:
                    await ctx.reply("你还没有绑定死锁账号，先发 `/dl bind <Steam好友码或昵称>` 绑定一次吧！")
                return
            stats = await self._client.fetch_player_stats(account_id, steam_name_hint=name_hint)
        except Exception as exc:
            if ctx.reply:
                await ctx.reply(f"❌ 查询死锁战绩失败：{exc}")
            return

        await self._send_card_to_text_ctx(
            ctx,
            html_content=render_player_card_html(stats, alias=alias, templates_dir=self._templates_dir),
            width=1040,
            fallback_text=format_player_fallback_text(stats),
        )

    async def _handle_meta_text(self, ctx: TextMessageContext) -> None:
        try:
            heroes = await self._client.fetch_hero_meta(limit=12)
        except Exception as exc:
            if ctx.reply:
                await ctx.reply(f"❌ 获取死锁英雄胜率榜失败：{exc}")
            return

        await self._send_card_to_text_ctx(
            ctx,
            html_content=render_meta_card_html(heroes, templates_dir=self._templates_dir),
            width=920,
            fallback_text=format_meta_fallback_text(heroes),
        )

    # -------------------- Voice & AI Action Implementations --------------------

    async def _resolve_voice_binding(self, speaker_uid: str) -> DeadlockBinding | None:
        """Resolve an Agora numeric speaker UID to a persisted DeadlockBinding, backfilling missing PIDs."""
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
        if action not in {"deadlock_stats", "deadlock_meta"}:
            return None
        if self._runtime is None:
            return BotActionResult(ok=False, message="Deadlock 死锁插件尚未初始化。")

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

        if action == "deadlock_meta":
            try:
                limit = int(params.get("limit") or 12)
            except (TypeError, ValueError):
                limit = 12
            limit = max(5, min(20, limit))
            try:
                heroes = await self._client.fetch_hero_meta(limit=limit)
            except Exception as exc:
                return BotActionResult(ok=False, message=f"获取死锁英雄胜率榜失败：{exc}")

            fallback = format_meta_fallback_text(heroes)
            await _deliver_card(
                render_meta_card_html(heroes, templates_dir=self._templates_dir),
                width=920,
                fallback_text=fallback,
            )
            summary = build_meta_voice_summary(heroes)
            return BotActionResult(
                ok=True,
                message=fallback,
                spoken_summary=summary,
                card_sent=True,
                needs_followup_reply=True,
            )

        # action == "deadlock_stats"
        player_arg = str(params.get("player") or "").strip()
        binding: DeadlockBinding | None = None
        account_id: int | None = None
        name_hint = ""

        if player_arg:
            binding = self._store.find_by_alias_or_name(player_arg)
            if binding is None:
                parsed_id = parse_steam_account_id(player_arg)
                if parsed_id is not None:
                    account_id = parsed_id
                else:
                    try:
                        account_id, name_hint, _ = await self._client.resolve_account(player_arg)
                    except Exception as exc:
                        return BotActionResult(ok=False, message=f"未找到死锁玩家「{player_arg}」：{exc}")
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
                    message="你还没有绑定死锁账号，请先在文字频道发送 `/dl bind <Steam好友码或昵称>` 完成绑定。",
                    spoken_summary="你还没有绑定死锁账号，先在文字频道发绑定指令绑定一下吧。",
                )

        if binding is not None:
            account_id = binding.account_id
            name_hint = binding.steam_name
        assert account_id is not None

        try:
            stats = await self._client.fetch_player_stats(account_id, steam_name_hint=name_hint)
        except Exception as exc:
            return BotActionResult(ok=False, message=f"查询死锁战绩失败：{exc}")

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
            msg = "你还没有绑定死锁账号，先在文字频道发 `/dl bind 你的Steam好友码或昵称` 绑定一下吧！"
            await self._runtime.send_announcement(f"🎙️ {msg}")
            if self.dl_cfg.voice_tts_summary:
                await self._speak_summary("你还没有绑定死锁账号，先在文字频道绑定一下吧。")
            return

        try:
            stats = await self._client.fetch_player_stats(
                binding.account_id,
                steam_name_hint=binding.steam_name,
            )
        except Exception as exc:
            await self._runtime.send_announcement(f"🎙️ 查询死锁战绩失败：{exc}")
            return

        await self._send_card_announcement(
            html_content=render_player_card_html(stats, alias=binding.alias, templates_dir=self._templates_dir),
            width=1040,
            fallback_text=f"🎙️ {format_player_fallback_text(stats)}",
        )
        if self.dl_cfg.voice_tts_summary:
            await self._speak_summary(build_player_voice_summary(stats))

    async def _handle_meta_voice(self, ctx: VoiceTranscriptContext) -> None:
        if self._runtime is None:
            return
        try:
            heroes = await self._client.fetch_hero_meta(limit=12)
        except Exception as exc:
            await self._runtime.send_announcement(f"🎙️ 获取死锁英雄胜率榜失败：{exc}")
            return

        await self._send_card_announcement(
            html_content=render_meta_card_html(heroes, templates_dir=self._templates_dir),
            width=920,
            fallback_text=f"🎙️ {format_meta_fallback_text(heroes)}",
        )
        if self.dl_cfg.voice_tts_summary:
            await self._speak_summary(build_meta_voice_summary(heroes))

    # -------------------- Rendering & Delivery Helpers --------------------

    async def _render_card_png(self, html_content: str, *, width: int) -> Path:
        assert self._runtime is not None
        out_path = self._cards_dir / f"dl_card_{secrets.token_hex(6)}.png"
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
            logger.warning("Deadlock card PNG render/send failed, falling back to text: %s", exc)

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
            logger.warning("Deadlock voice card render/send failed, falling back to text: %s", exc)
        await self._runtime.send_announcement(fallback_text)

    async def _speak_summary(self, text: str) -> None:
        if self._runtime is None or not self._runtime.is_in_voice:
            return
        try:
            await self._runtime.speak_text(
                text,
                volume=self.dl_cfg.tts_volume,
                duck_music=self.dl_cfg.tts_duck_music,
                duck_ratio=self.dl_cfg.tts_duck_ratio,
            )
        except Exception as exc:
            logger.debug("Deadlock TTS summary failed (non-fatal): %s", exc)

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
                (p for p in self._cards_dir.glob("dl_card_*.png") if p.is_file() and p != keep),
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
                logger.exception("Isolated error in DeadlockPlugin task (%s)", name)

        task = asyncio.create_task(_guarded(), name=name)
        self._inflight_tasks.add(task)
        task.add_done_callback(self._inflight_tasks.discard)
