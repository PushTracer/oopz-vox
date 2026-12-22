"""Apex Legends equipped badge localization and metallic SVG medallion renderer."""

from __future__ import annotations

import base64
import html
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from oopz_mus.plugins.apex.models import ApexBadge

BUILTIN_BADGES_DIR = Path(__file__).resolve().parent / "assets" / "badges"

_RANK_BADGE_MAP: tuple[tuple[str, str, str, str, str], ...] = (
    ("diamond", "排位钻石", "RANKED DIAMOND", "#60a5fa", "#1d4ed8"),
    ("platinum", "排位铂金", "RANKED PLATINUM", "#38bdf8", "#0369a1"),
    ("gold", "排位黄金", "RANKED GOLD", "#facc15", "#b45309"),
    ("silver", "排位白银", "RANKED SILVER", "#cbd5e1", "#64748b"),
    ("bronze", "排位青铜", "RANKED BRONZE", "#cd7f32", "#7c4716"),
)


def _esc(text: str) -> str:
    return html.escape(str(text or ""))


@dataclass(slots=True)
class BadgeVisualSpec:
    """Normalized localization and vector-art styling parameters for a legend badge."""

    kind: str
    title_cn: str
    subtitle: str
    tier: int
    rarity: str
    primary_color: str
    secondary_color: str
    glow_color: str
    emblem_label: str
    asset_file: str = ""


def _tier_from_wrath_value(value: int) -> int:
    if value >= 4000 or value >= 5:
        return 4
    if value >= 3000 or value == 4:
        return 3
    if value >= 2500 or value == 3:
        return 2
    return 1


def _tier_from_assassin_value(value: int) -> int:
    if value >= 100 or value >= 5:
        return 4
    if value >= 50 or value == 4:
        return 3
    if value >= 15 or value == 3:
        return 2
    return 1


def _tier_from_teamwork_value(value: int) -> int:
    if value >= 10 or value == 5:
        return 4
    if value == 7 or value == 4:
        return 3
    if value == 5 or value == 3:
        return 2
    return 1


def describe_apex_badge(name: str, value: int = 0) -> BadgeVisualSpec:
    """Map an API badge name and tier/value to Chinese title, rarity, and vector motif."""
    raw = str(name or "").strip()
    low = raw.lower()
    val = int(value or 0)

    if "wake" in low:
        return BadgeVisualSpec(
            kind="wake",
            title_cn="骷髅海",
            subtitle="单局 20 杀",
            tier=4,
            rarity="mythic",
            primary_color="#ff3b30",
            secondary_color="#fbbf24",
            glow_color="rgba(239, 68, 68, 0.65)",
            emblem_label="20",
            asset_file="wake.png",
        )

    if "wrath" in low:
        tier = _tier_from_wrath_value(val)
        tiers = {
            4: ("4000 伤害", "双锤 · 4K", "mythic", "#ff5a1f", "#fde047", "rgba(249, 115, 22, 0.68)", "4K"),
            3: ("3000 伤害", "三千锤 · 3K", "legendary", "#f97316", "#facc15", "rgba(249, 115, 22, 0.56)", "3K"),
            2: ("2500 伤害", "两千五锤", "legendary", "#f59e0b", "#fef08a", "rgba(245, 158, 11, 0.52)", "2.5K"),
            1: ("2000 伤害", "两千锤 · 2K", "epic", "#38bdf8", "#e2e8f0", "rgba(56, 189, 248, 0.48)", "2K"),
        }
        title_cn, subtitle, rarity, pri, sec, glow, label = tiers[tier]
        return BadgeVisualSpec("wrath", title_cn, subtitle, tier, rarity, pri, sec, glow, label, asset_file=f"wrath_{tier}.png")

    if "assassin" in low:
        tier = _tier_from_assassin_value(val)
        tiers = {
            4: ("刺客 IV", "四把刀 · 满级", "mythic", "#ef4444", "#f8fafc", "rgba(220, 38, 38, 0.65)", "IV"),
            3: ("刺客 III", "三把刀", "legendary", "#f97316", "#f8fafc", "rgba(249, 115, 22, 0.54)", "III"),
            2: ("刺客 II", "两把刀", "epic", "#a855f7", "#e2e8f0", "rgba(168, 85, 247, 0.50)", "II"),
            1: ("刺客 I", "单刀", "epic", "#60a5fa", "#e2e8f0", "rgba(96, 165, 250, 0.46)", "I"),
        }
        title_cn, subtitle, rarity, pri, sec, glow, label = tiers[tier]
        return BadgeVisualSpec("assassin", title_cn, subtitle, tier, rarity, pri, sec, glow, label, asset_file=f"assassin_{tier}.png")

    if "predator" in low:
        pred_asset = "ranked_predator.png" if ("tiering" in low or "ranked" in low) else "apex_predator.png"
        return BadgeVisualSpec(
            kind="predator",
            title_cn="猎杀者",
            subtitle="APEX PREDATOR",
            tier=4,
            rarity="mythic",
            primary_color="#ef4444",
            secondary_color="#fde047",
            glow_color="rgba(239, 68, 68, 0.68)",
            emblem_label="PRED",
            asset_file=pred_asset,
        )

    if "master of all" in low:
        return BadgeVisualSpec(
            kind="generic",
            title_cn="全能大师",
            subtitle="8传奇各10胜",
            tier=4,
            rarity="legendary",
            primary_color="#f59e0b",
            secondary_color="#ef4444",
            glow_color="rgba(245, 158, 11, 0.58)",
            emblem_label="ALL",
            asset_file="master_of_all.png",
        )

    if "master" in low and "weapon master" not in low:
        return BadgeVisualSpec(
            kind="master",
            title_cn="排位大师",
            subtitle="RANKED MASTER",
            tier=4,
            rarity="legendary",
            primary_color="#c084fc",
            secondary_color="#facc15",
            glow_color="rgba(192, 132, 252, 0.62)",
            emblem_label="M",
            asset_file="ranked_master.png",
        )

    if "team work" in low or "teamwork" in low:
        tier = _tier_from_teamwork_value(val)
        tiers = {
            4: ("10·10·10", "满编团队合作", "mythic", "#22d3ee", "#fde047", "rgba(34, 211, 238, 0.60)", "10³"),
            3: ("7·7·7", "团队合作 III", "legendary", "#38bdf8", "#facc15", "rgba(56, 189, 248, 0.54)", "7³"),
            2: ("5·5·5", "团队合作 II", "epic", "#818cf8", "#e2e8f0", "rgba(129, 140, 248, 0.48)", "5³"),
            1: ("3·3·3", "团队合作 I", "epic", "#60a5fa", "#e2e8f0", "rgba(96, 165, 250, 0.45)", "3³"),
        }
        title_cn, subtitle, rarity, pri, sec, glow, label = tiers[tier]
        return BadgeVisualSpec("teamwork", title_cn, subtitle, tier, rarity, pri, sec, glow, label, asset_file=f"teamwork_{tier}.png")

    if "triple triple" in low:
        return BadgeVisualSpec(
            kind="triple_triple",
            title_cn="三连团灭",
            subtitle="单局灭3满编",
            tier=4,
            rarity="mythic",
            primary_color="#ef4444",
            secondary_color="#fde047",
            glow_color="rgba(239, 68, 68, 0.62)",
            emblem_label="3×3",
            asset_file="triple_triple.png",
        )

    if "rapid elimination" in low:
        return BadgeVisualSpec(
            kind="rapid_elim",
            title_cn="极速团灭",
            subtitle="20秒内4杀",
            tier=3,
            rarity="legendary",
            primary_color="#f97316",
            secondary_color="#fef08a",
            glow_color="rgba(249, 115, 22, 0.56)",
            emblem_label="4×",
            asset_file="rapid_elim.png",
        )

    if "double duty" in low:
        return BadgeVisualSpec(
            kind="double_duty",
            title_cn="双重职责",
            subtitle="冠军兼击杀王",
            tier=3,
            rarity="legendary",
            primary_color="#f59e0b",
            secondary_color="#fef08a",
            glow_color="rgba(245, 158, 11, 0.56)",
            emblem_label="DD",
            asset_file="double_duty.png",
        )

    if "headshot hotshot" in low:
        return BadgeVisualSpec(
            kind="headshot",
            title_cn="爆头专家",
            subtitle="5爆头吃鸡",
            tier=3,
            rarity="legendary",
            primary_color="#ef4444",
            secondary_color="#e2e8f0",
            glow_color="rgba(239, 68, 68, 0.54)",
            emblem_label="HS",
            asset_file="headshot_hotshot.png",
        )

    if "squad wipe" in low:
        return BadgeVisualSpec(
            kind="squad_wipe",
            title_cn="孤胆灭队",
            subtitle="单人灭满编",
            tier=2,
            rarity="epic",
            primary_color="#a855f7",
            secondary_color="#fde68a",
            glow_color="rgba(168, 85, 247, 0.50)",
            emblem_label="WIPE",
            asset_file="squad_wipe.png",
        )

    if "no witnesses" in low:
        return BadgeVisualSpec(
            kind="generic",
            title_cn="不留活口",
            subtitle="全队15杀",
            tier=3,
            rarity="legendary",
            primary_color="#f97316",
            secondary_color="#fde047",
            glow_color="rgba(249, 115, 22, 0.54)",
            emblem_label="15+",
            asset_file="no_witnesses.png",
        )

    if "hot streak" in low:
        return BadgeVisualSpec(
            kind="win_streak",
            title_cn="连胜势头",
            subtitle="两连吃鸡",
            tier=2,
            rarity="epic",
            primary_color="#38bdf8",
            secondary_color="#fde047",
            glow_color="rgba(56, 189, 248, 0.48)",
            emblem_label="2W",
            asset_file="hot_streak.png",
        )

    if "win streak" in low:
        streak_sub = f"{val} 连胜" if val >= 2 else "连胜纪录"
        streak_lbl = f"{val}W" if val >= 2 else "WIN"
        streak_tier = min(4, max(1, val))
        return BadgeVisualSpec(
            kind="win_streak",
            title_cn="连胜徽章",
            subtitle=streak_sub,
            tier=streak_tier,
            rarity="legendary",
            primary_color="#f59e0b",
            secondary_color="#fef08a",
            glow_color="rgba(245, 158, 11, 0.52)",
            emblem_label=streak_lbl,
            asset_file=f"win_streak_{streak_tier}.png",
        )

    if "flawless victory" in low:
        return BadgeVisualSpec(
            kind="generic",
            title_cn="完美胜利",
            subtitle="零倒地吃鸡",
            tier=2,
            rarity="epic",
            primary_color="#38bdf8",
            secondary_color="#e2e8f0",
            glow_color="rgba(56, 189, 248, 0.46)",
            emblem_label="FV",
            asset_file="flawless_victory_2.png" if val >= 3 else "flawless_victory_1.png",
        )

    if "long shot" in low:
        return BadgeVisualSpec(
            kind="headshot",
            title_cn="百步穿杨",
            subtitle="300米外击倒",
            tier=2,
            rarity="epic",
            primary_color="#38bdf8",
            secondary_color="#facc15",
            glow_color="rgba(56, 189, 248, 0.46)",
            emblem_label="300M",
            asset_file="long_shot.png",
        )

    if "deadeye" in low:
        return BadgeVisualSpec(
            kind="generic",
            title_cn="神射手",
            subtitle="连续爆头击杀",
            tier=2,
            rarity="epic",
            primary_color="#38bdf8",
            secondary_color="#fde047",
            glow_color="rgba(56, 189, 248, 0.48)",
            emblem_label="DEAD",
            asset_file="deadeye.png",
        )

    if "well-rounded" in low or "well rounded" in low:
        return BadgeVisualSpec(
            kind="generic",
            title_cn="全面发展",
            subtitle="8传奇各2万伤害",
            tier=3,
            rarity="epic",
            primary_color="#a855f7",
            secondary_color="#fde047",
            glow_color="rgba(168, 85, 247, 0.48)",
            emblem_label="8×2W",
            asset_file="well_rounded.png",
        )

    if "reinforcement recall" in low:
        return BadgeVisualSpec(
            kind="generic",
            title_cn="支援召回",
            subtitle="击杀刚落地敌人",
            tier=2,
            rarity="epic",
            primary_color="#f97316",
            secondary_color="#fde047",
            glow_color="rgba(249, 115, 22, 0.48)",
            emblem_label="RE",
            asset_file="reinforcement_recall.png",
        )

    for key, cn_title, sub_en, pri, sec in _RANK_BADGE_MAP:
        if key in low:
            return BadgeVisualSpec(
                kind="generic",
                title_cn=cn_title,
                subtitle=sub_en,
                tier=3,
                rarity="legendary" if key in {"diamond", "platinum"} else "epic",
                primary_color=pri,
                secondary_color=sec,
                glow_color=f"{pri}88",
                emblem_label=key[:4].upper(),
                asset_file=f"ranked_{key}.png",
            )

    clean_title = re.sub(r"^[A-Za-z0-9_ -]+'s\s+", "", raw).strip() or raw or "Badge"
    if len(clean_title) > 18:
        clean_title = clean_title[:17] + "…"
    sub = f"Lv.{val}" if val >= 10 else "荣誉徽章"
    return BadgeVisualSpec(
        kind="generic",
        title_cn=clean_title,
        subtitle=sub,
        tier=2,
        rarity="rare",
        primary_color="#94a3b8",
        secondary_color="#fbbf24",
        glow_color="rgba(148, 163, 184, 0.42)",
        emblem_label="APEX",
    )


def _motif_wake(spec: BadgeVisualSpec, sid: str) -> str:
    pri, sec = spec.primary_color, spec.secondary_color
    return (
        f'<path d="M40 13 C50 22 61 25 59 42 C57 52 50 58 40 58 '
        f'C30 58 23 52 21 42 C19 25 30 22 40 13 Z" fill="url(#metal-{sid})" opacity="0.28"/>'
        f'<path d="M22 25 L58 55 M58 25 L22 55" stroke="{sec}" stroke-width="2.4" stroke-linecap="round" opacity="0.55"/>'
        f'<path d="M28 36 C28 22 52 22 52 36 L50 47 L46 51 L45 57 L35 57 L34 51 L30 47 Z" '
        f'fill="#f1f5f9" stroke="{pri}" stroke-width="1.3"/>'
        f'<polygon points="31,37 38,39 33,43" fill="{pri}"/>'
        f'<polygon points="49,37 42,39 47,43" fill="{pri}"/>'
        f'<polygon points="40,42 38,47 42,47" fill="#0f172a"/>'
        f'<line x1="37" y1="52" x2="37" y2="57" stroke="#0f172a" stroke-width="1.4"/>'
        f'<line x1="40" y1="51" x2="40" y2="57" stroke="#0f172a" stroke-width="1.4"/>'
        f'<line x1="43" y1="52" x2="43" y2="57" stroke="#0f172a" stroke-width="1.4"/>'
    )


def _motif_wrath(spec: BadgeVisualSpec, sid: str) -> str:
    pri, sec = spec.primary_color, spec.secondary_color
    shock = (
        f'<circle cx="40" cy="40" r="18" fill="none" stroke="{sec}" stroke-width="1.2" opacity="0.45" stroke-dasharray="4 3"/>'
        f'<path d="M20 40 L26 40 M54 40 L60 40 M40 16 L40 22" stroke="{pri}" stroke-width="2" stroke-linecap="round"/>'
    )
    hammer_shape = (
        f'<rect x="38.2" y="27" width="3.6" height="31" rx="1.2" fill="{sec}"/>'
        f'<polygon points="27,22 53,22 56,28 53,33 27,33 24,28" '
        f'fill="url(#metal-{sid})" stroke="{pri}" stroke-width="1.3"/>'
        f'<rect x="35" y="22" width="10" height="11" fill="{pri}" opacity="0.85"/>'
    )
    if spec.tier >= 4:
        return (
            shock
            + f'<g transform="rotate(-34 40 41)">{hammer_shape}</g>'
            + f'<g transform="rotate(34 40 41)">{hammer_shape}</g>'
        )
    return shock + hammer_shape


def _motif_assassin(spec: BadgeVisualSpec, sid: str) -> str:
    pri, sec = spec.primary_color, spec.secondary_color
    angles_by_tier = {
        1: (0,),
        2: (-17, 17),
        3: (-24, 0, 24),
        4: (-31, -10.5, 10.5, 31),
    }
    angles = angles_by_tier.get(spec.tier, (-31, -10.5, 10.5, 31))
    blades: list[str] = []
    for ang in angles:
        blades.append(
            f'<g transform="rotate({ang} 40 53)">'
            f'<polygon points="40,17 43.2,43 40,45 36.8,43" fill="#f8fafc" stroke="#475569" stroke-width="0.6"/>'
            f'<polygon points="40,17 43.2,43 40,45" fill="#cbd5e1"/>'
            f'<rect x="34.5" y="44" width="11" height="2.6" rx="1" fill="{sec}"/>'
            f'<rect x="38.5" y="46.5" width="3" height="8" rx="1" fill="{pri}"/>'
            f'</g>'
        )
    center_gem = (
        f'<polygon points="40,44 47,51 40,58 33,51" fill="{pri}" stroke="{sec}" stroke-width="1.3"/>'
    )
    return "".join(blades) + center_gem


def _motif_predator(spec: BadgeVisualSpec, sid: str) -> str:
    pri, sec = spec.primary_color, spec.secondary_color
    return (
        f'<path d="M18 22 L28 32 L24 46 L16 36 Z M62 22 L52 32 L56 46 L64 36 Z" fill="{pri}" opacity="0.85"/>'
        f'<polygon points="40,17 53,27 50,48 40,58 30,48 27,27" fill="url(#metal-{sid})" stroke="{sec}" stroke-width="1.4"/>'
        f'<polygon points="31,34 38,37 33,40" fill="{sec}"/>'
        f'<polygon points="49,34 42,37 47,40" fill="{sec}"/>'
        f'<polygon points="35,48 40,56 45,48 40,44" fill="{pri}"/>'
    )


def _motif_master(spec: BadgeVisualSpec, sid: str) -> str:
    pri, sec = spec.primary_color, spec.secondary_color
    return (
        f'<path d="M18 32 L30 26 L26 48 Z M62 32 L50 26 L54 48 Z" fill="{sec}" opacity="0.85"/>'
        f'<polygon points="40,16 54,34 40,57 26,34" fill="url(#metal-{sid})" stroke="{sec}" stroke-width="1.6"/>'
        f'<polygon points="40,22 48,34 40,50 32,34" fill="{pri}" opacity="0.78"/>'
    )


def _motif_teamwork(spec: BadgeVisualSpec, sid: str) -> str:
    pri, sec = spec.primary_color, spec.secondary_color
    return (
        f'<polygon points="40,19 56,29 52,49 40,56 28,49 24,29" fill="none" stroke="{pri}" stroke-width="2.2"/>'
        f'<circle cx="29" cy="34" r="4" fill="{sec}"/>'
        f'<circle cx="40" cy="27" r="4.8" fill="{pri}" stroke="{sec}" stroke-width="1.2"/>'
        f'<circle cx="51" cy="34" r="4" fill="{sec}"/>'
        f'<path d="M27 47 L40 37 L53 47" fill="none" stroke="{sec}" stroke-width="2.4" stroke-linecap="round"/>'
    )


def _motif_triple_triple(spec: BadgeVisualSpec, sid: str) -> str:
    pri, sec = spec.primary_color, spec.secondary_color
    return (
        f'<circle cx="40" cy="38" r="19" fill="none" stroke="{sec}" stroke-width="1.5" stroke-dasharray="5 3"/>'
        f'<circle cx="29" cy="34" r="6" fill="#f8fafc" stroke="{pri}" stroke-width="1.4"/>'
        f'<circle cx="51" cy="34" r="6" fill="#f8fafc" stroke="{pri}" stroke-width="1.4"/>'
        f'<circle cx="40" cy="45" r="7" fill="#f8fafc" stroke="{sec}" stroke-width="1.6"/>'
        f'<path d="M37 45 L43 45" stroke="{pri}" stroke-width="2"/>'
    )


def _motif_rapid_elim(spec: BadgeVisualSpec, sid: str) -> str:
    pri, sec = spec.primary_color, spec.secondary_color
    return (
        f'<circle cx="40" cy="38" r="17" fill="none" stroke="{pri}" stroke-width="2" opacity="0.65"/>'
        f'<polygon points="44,16 28,40 38,40 34,58 53,33 42,33" fill="{sec}" stroke="{pri}" stroke-width="1.3"/>'
    )


def _motif_double_duty(spec: BadgeVisualSpec, sid: str) -> str:
    pri, sec = spec.primary_color, spec.secondary_color
    return (
        f'<line x1="25" y1="53" x2="55" y2="25" stroke="#cbd5e1" stroke-width="2.6" stroke-linecap="round"/>'
        f'<line x1="55" y1="53" x2="25" y2="25" stroke="#cbd5e1" stroke-width="2.6" stroke-linecap="round"/>'
        f'<polygon points="24,42 29,24 40,34 51,24 56,42" fill="{sec}" stroke="{pri}" stroke-width="1.4"/>'
    )


def _motif_headshot(spec: BadgeVisualSpec, sid: str) -> str:
    pri, sec = spec.primary_color, spec.secondary_color
    return (
        f'<circle cx="40" cy="38" r="16" fill="none" stroke="{sec}" stroke-width="2"/>'
        f'<circle cx="40" cy="38" r="6" fill="{pri}"/>'
        f'<path d="M40 16 L40 27 M40 49 L40 60 M18 38 L29 38 M51 38 L62 38" '
        f'stroke="{sec}" stroke-width="2.2" stroke-linecap="round"/>'
    )


def _motif_generic(spec: BadgeVisualSpec, sid: str) -> str:
    pri, sec = spec.primary_color, spec.secondary_color
    return (
        f'<polygon points="40,18 56,50 48,50 40,33 32,50 24,50" '
        f'fill="url(#metal-{sid})" stroke="{sec}" stroke-width="1.3"/>'
        f'<polygon points="40,38 46,48 40,56 34,48" fill="{pri}"/>'
    )


_MOTIF_BUILDERS = {
    "wake": _motif_wake,
    "wrath": _motif_wrath,
    "assassin": _motif_assassin,
    "predator": _motif_predator,
    "master": _motif_master,
    "teamwork": _motif_teamwork,
    "triple_triple": _motif_triple_triple,
    "rapid_elim": _motif_rapid_elim,
    "double_duty": _motif_double_duty,
    "headshot": _motif_headshot,
}


def render_badge_svg(spec: BadgeVisualSpec, *, uid_suffix: str) -> str:
    """Render a beveled metallic Apex hexagonal badge medallion as inline SVG."""
    sid = re.sub(r"[^a-zA-Z0-9_-]", "", uid_suffix) or "0"
    pri = spec.primary_color
    sec = spec.secondary_color
    motif_fn = _MOTIF_BUILDERS.get(spec.kind, _motif_generic)
    motif_svg = motif_fn(spec, sid)
    label = _esc(spec.emblem_label)

    return (
        f'<svg class="badge-svg" viewBox="0 0 80 88" width="64" height="70" '
        f'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        f'<defs>'
        f'<radialGradient id="glow-{sid}" cx="50%" cy="46%" r="52%">'
        f'<stop offset="0%" stop-color="{pri}" stop-opacity="0.65"/>'
        f'<stop offset="100%" stop-color="{pri}" stop-opacity="0"/>'
        f'</radialGradient>'
        f'<linearGradient id="rim-{sid}" x1="0%" y1="0%" x2="100%" y2="100%">'
        f'<stop offset="0%" stop-color="{sec}"/>'
        f'<stop offset="52%" stop-color="{pri}"/>'
        f'<stop offset="100%" stop-color="{sec}"/>'
        f'</linearGradient>'
        f'<linearGradient id="core-{sid}" x1="0%" y1="0%" x2="0%" y2="100%">'
        f'<stop offset="0%" stop-color="#1e2436"/>'
        f'<stop offset="100%" stop-color="#080a10"/>'
        f'</linearGradient>'
        f'<linearGradient id="metal-{sid}" x1="0%" y1="0%" x2="100%" y2="100%">'
        f'<stop offset="0%" stop-color="#ffffff"/>'
        f'<stop offset="50%" stop-color="{sec}"/>'
        f'<stop offset="100%" stop-color="{pri}"/>'
        f'</linearGradient>'
        f'</defs>'
        f'<circle cx="40" cy="44" r="36" fill="url(#glow-{sid})"/>'
        f'<polygon points="40,4 73,21 73,65 40,84 7,65 7,21" fill="url(#rim-{sid})"/>'
        f'<polygon points="40,9 68,24 68,62 40,79 12,62 12,24" fill="url(#core-{sid})"/>'
        f'<polygon points="40,12 65,26 65,60 40,76 15,60 15,26" '
        f'fill="none" stroke="{sec}" stroke-opacity="0.38" stroke-width="1"/>'
        f'<polygon points="40,9 68,24 46,45 12,24" fill="#ffffff" opacity="0.07"/>'
        f'{motif_svg}'
        f'<rect x="19" y="59" width="42" height="14" rx="4" fill="#090b10" '
        f'stroke="{sec}" stroke-width="1.1" stroke-opacity="0.88"/>'
        f'<text x="40" y="69.5" text-anchor="middle" fill="#ffffff" '
        f'font-family="Segoe UI, Arial, sans-serif" font-size="9.5" font-weight="900" '
        f'letter-spacing="0.8">{label}</text>'
        f'</svg>'
    )


@lru_cache(maxsize=64)
def load_badge_data_uri(asset_file: str) -> str:
    """Read a bundled official badge PNG as an inline base64 data URI."""
    if not asset_file:
        return ""
    path = BUILTIN_BADGES_DIR / asset_file
    if not path.is_file():
        return ""
    try:
        raw = path.read_bytes()
    except OSError:
        return ""
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def render_badges_showcase_html(badges: list[ApexBadge]) -> str:
    """Render up to 3 equipped Legend badges horizontally (official PNG when bundled, SVG fallback)."""
    items = [b for b in badges if b and b.name][:3]
    if not items:
        return ""

    pedestals: list[str] = []
    for idx, badge in enumerate(items):
        spec = describe_apex_badge(badge.name, badge.value)
        data_uri = load_badge_data_uri(spec.asset_file)
        if data_uri:
            emblem_inner = (
                f'<img class="badge-official-img" src="{data_uri}" alt="{_esc(spec.title_cn)}" '
                f'style="width:78px;height:78px;object-fit:contain;display:block;" />'
            )
        else:
            svg_html = render_badge_svg(spec, uid_suffix=str(idx))
            img_overlay = (
                f'<img class="badge-img-overlay" src="{_esc(badge.img_url)}" alt="" '
                f'onload="if(this.naturalWidth>16&&this.naturalHeight>16)this.style.opacity=\'1\'" '
                f'onerror="this.remove()" />'
                if badge.img_url
                else ""
            )
            emblem_inner = f"{svg_html}{img_overlay}"

        style_vars = (
            f"--badge-accent:{spec.primary_color};"
            f"--badge-sec:{spec.secondary_color};"
            f"--badge-glow:{spec.glow_color};"
        )
        pedestals.append(
            f'<div class="badge-pedestal rarity-{spec.rarity}" '
            f'style="{style_vars}display:flex;flex-direction:column;align-items:center;text-align:center;min-width:128px;">'
            f'<div class="badge-emblem-wrap" style="width:78px;height:78px;display:flex;align-items:center;justify-content:center;">{emblem_inner}</div>'
            f'<div class="badge-title" style="margin-top:6px;font-size:13px;font-weight:900;color:#ffffff;">{_esc(spec.title_cn)}</div>'
            f'<div class="badge-sub" style="margin-top:2px;font-size:10px;font-weight:800;color:{spec.secondary_color};">{_esc(spec.subtitle)}</div>'
            f"</div>"
        )

    return (
        '<div class="badge-showcase" '
        'style="display:flex;flex-direction:row;align-items:stretch;gap:12px;flex-wrap:nowrap;">'
        f'{"".join(pedestals)}'
        "</div>"
    )
