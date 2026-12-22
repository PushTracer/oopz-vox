"""Hot-reloading external HTML/CSS template renderer for Apex Legends esports cards.

Reads `.html` templates fresh from `templates_dir` (default: `data/templates/apex/`) on
every render, so editing CSS/HTML on the host takes effect immediately on the next query
without rebuilding Docker or restarting the bot.
"""

from __future__ import annotations

import html
import logging
import os
import re
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from oopz_mus.plugins.apex.badges import render_badges_showcase_html
from oopz_mus.plugins.apex.models import (
    ApexBadge,
    ApexMapRotation,
    ApexMapSlot,
    ApexPlayerStats,
    ApexPredatorInfo,
)

logger = logging.getLogger(__name__)

BUILTIN_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
DEFAULT_TEMPLATE_FILES = ("player_card.html", "map_card.html", "predator_card.html")

_BASE_FONT_STACK = (
    "'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'PingFang SC', "
    "'Microsoft YaHei', 'Segoe UI', system-ui, sans-serif"
)
_PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")
_RAW_ID_RE = re.compile(
    r"^(?:[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}|[0-9a-f]{8,32})$",
    re.IGNORECASE,
)
_CN_TZ = timezone(timedelta(hours=8))


def _esc(text: str) -> str:
    return html.escape(str(text or ""))


def _now_label() -> str:
    tz_name = os.environ.get("TZ", "").strip()
    if tz_name:
        try:
            from zoneinfo import ZoneInfo

            return datetime.now(ZoneInfo(tz_name)).strftime("%Y-%m-%d %H:%M")
        except Exception:
            pass
    return datetime.now(_CN_TZ).strftime("%Y-%m-%d %H:%M")


def is_displayable_alias(alias: str, *, player_name: str = "", oopz_uid: str = "") -> bool:
    """Return True if `alias` is a real human-readable nickname rather than a raw hex/UUID/duplicate."""
    text = str(alias or "").strip()
    if not text:
        return False
    if player_name and text.lower() == player_name.strip().lower():
        return False
    if oopz_uid:
        uid_low = oopz_uid.strip().lower()
        if uid_low == text.lower() or (len(text) >= 6 and uid_low.startswith(text.lower())):
            return False
    if _RAW_ID_RE.match(text) and any(ch.isdigit() for ch in text):
        return False
    return True


def ensure_default_templates(templates_dir: str | Path) -> Path:
    """Copy any missing default HTML templates into `templates_dir` without overwriting user edits."""
    target_dir = Path(templates_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    for filename in DEFAULT_TEMPLATE_FILES:
        src = BUILTIN_TEMPLATES_DIR / filename
        dst = target_dir / filename
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)
            logger.info("Initialized editable Apex card template: %s", dst)
    return target_dir


def _load_template(filename: str, templates_dir: str | Path | None) -> str:
    """Load template fresh from disk (hot-reload), falling back to built-in template."""
    if templates_dir is not None:
        external = Path(templates_dir) / filename
        if external.is_file():
            try:
                return external.read_text(encoding="utf-8")
            except OSError as exc:
                logger.warning("Failed to read external template %s, using built-in: %s", external, exc)

    builtin = BUILTIN_TEMPLATES_DIR / filename
    return builtin.read_text(encoding="utf-8")


def _substitute(template_str: str, context: dict[str, str]) -> str:
    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        return context.get(key, match.group(0))

    return _PLACEHOLDER_RE.sub(_replace, template_str)


def render_player_card_html(
    stats: ApexPlayerStats,
    *,
    alias: str = "",
    templates_dir: str | Path | None = None,
) -> str:
    """Render Apex Legends player stats card using hot-loaded `player_card.html`."""
    accent, glow = stats.rank_colors
    online_color = "#22c55e" if stats.is_in_game else ("#38bdf8" if stats.is_online else "#71717a")
    prestige_text = f" · 声望 {stats.level_prestige}" if stats.level_prestige > 0 else ""
    level_progress = max(0, min(100, int(stats.to_next_level_percent)))
    ladder_html = (
        f'<span class="ladder-pill">平台排名 #{stats.ladder_pos_platform:,}</span>'
        if stats.ladder_pos_platform > 0
        else ""
    )
    alias_html = (
        f'<span class="alias-tag">{_esc(alias.strip())}</span>'
        if is_displayable_alias(alias, player_name=stats.name)
        else ""
    )
    uid_pill_html = f'<span class="hud-pill">UID {_esc(stats.uid)}</span>' if stats.uid else ""
    rank_season_html = (
        f'<span class="hud-pill season">{_esc(stats.rank_season)}</span>' if stats.rank_season else ""
    )
    battlepass_chip_html = (
        f'<span class="lvl-chip">通行证 Lv.{stats.battlepass_level}</span>'
        if stats.battlepass_level > 0
        else ""
    )

    initial_char = _esc((stats.name[:1] or "A").upper())
    avatar_img_tag = (
        f'<img class="avatar-img" src="{_esc(stats.avatar_url)}" alt="" '
        f'onload="if(this.naturalWidth>16&&this.naturalHeight>16)this.style.opacity=\'1\'" '
        f'onerror="this.remove()" />'
        if stats.avatar_url
        else ""
    )
    avatar_html = (
        f'<div class="avatar-wrap">'
        f'<div class="avatar-monogram">{initial_char}</div>'
        f"{avatar_img_tag}"
        f"</div>"
    )

    rank_meta_pills: list[str] = []
    if stats.rank_top_percent > 0:
        rank_meta_pills.append(
            f'<span class="rank-meta-pill pct">全服 Top {stats.rank_top_percent:.1f}%</span>'
        )
    if ladder_html:
        rank_meta_pills.append(ladder_html)
    rank_meta_html = (
        f'<div class="rank-meta-row">{"".join(rank_meta_pills)}</div>' if rank_meta_pills else ""
    )

    bg_banner_css = (
        f'background-image: linear-gradient(112deg, rgba(6,8,13,0.97) 34%, rgba(8,10,16,0.84) 68%, rgba(26,10,14,0.68) 100%), url("{_esc(stats.selected_legend_banner)}");'
        if stats.selected_legend_banner
        else (
            "background: radial-gradient(circle at 86% 18%, rgba(218,41,42,0.28), transparent 52%), "
            "radial-gradient(circle at 14% 85%, rgba(56,189,248,0.10), transparent 45%), "
            "linear-gradient(135deg, #06080d 0%, #101420 100%);"
        )
    )

    rank_img_html = (
        f'<img class="rank-crest" src="{_esc(stats.rank_img)}" alt="rank" onerror="this.style.display=\'none\'" />'
        if stats.rank_img
        else f'<div class="rank-crest-fallback" style="border-color:{accent};color:{accent};">{_esc(stats.display_rank[:2])}</div>'
    )

    legend_icon_html = (
        f'<img class="legend-icon" src="{_esc(stats.selected_legend_icon)}" alt="legend" onerror="this.style.display=\'none\'" />'
        if stats.selected_legend_icon
        else ""
    )

    # Career KPI 4-column strip
    career_kills_badge = (
        f'<span class="tracker-top">{_esc(stats.career_kills_top_percent)}</span>'
        if stats.career_kills_top_percent
        else ""
    )
    career_kills_display = f"{stats.career_kills:,}" if stats.career_kills > 0 else "--"
    total_damage_display = f"{stats.total_damage:,}" if stats.total_damage > 0 else "--"
    total_wins_display = f"{stats.total_wins:,}" if stats.total_wins > 0 else "--"
    career_kpi_html = f"""
      <div class="kpi-card">
        <div class="kpi-label"><span>生涯总击杀</span>{career_kills_badge}</div>
        <div class="kpi-val">{career_kills_display}</div>
        <div class="kpi-sub">已收录追踪器累计</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label"><span>累计总伤害</span></div>
        <div class="kpi-val">{total_damage_display}</div>
        <div class="kpi-sub">全传奇合计伤害</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label"><span>累计胜场</span></div>
        <div class="kpi-val">{total_wins_display}</div>
        <div class="kpi-sub">大逃杀吃鸡场次</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label"><span>账号综合等级</span></div>
        <div class="kpi-val">Lv.{stats.effective_level}</div>
        <div class="kpi-sub">{(f"通行证 Lv.{stats.battlepass_level}" if stats.battlepass_level > 0 else (f"声望 {stats.level_prestige} · 当前 Lv.{stats.level}" if stats.level_prestige > 0 else f"升级进度 {level_progress}%"))}</div>
      </div>
    """

    # Cosmetics & badges
    cosmetic_items = [
        ("皮肤", stats.selected_skin),
        ("边框", stats.selected_frame),
        ("姿势", stats.selected_pose),
        ("开场白", stats.selected_intro),
    ]
    cosmetic_pills = [
        f'<span class="cosmetic-pill"><b>{label}</b>{_esc(val)}</span>'
        for label, val in cosmetic_items
        if val
    ]
    cosmetics_html = (
        f'<div class="cosmetics-strip">{"".join(cosmetic_pills)}</div>' if cosmetic_pills else ""
    )

    badges_list = list(stats.equipped_badges[:3])
    if not badges_list and stats.selected_badges:
        for raw_badge in stats.selected_badges[:3]:
            m_badge = re.match(r"^(.*?)\s*\((\d[\d,]*)\)$", raw_badge.strip())
            if m_badge:
                badges_list.append(
                    ApexBadge(
                        name=m_badge.group(1).strip(),
                        value=int(m_badge.group(2).replace(",", "")),
                    )
                )
            elif raw_badge.strip():
                badges_list.append(ApexBadge(name=raw_badge.strip()))
    badges_html = render_badges_showcase_html(badges_list)
    legend_watermark = _esc((stats.selected_legend or stats.display_legend or "APEX").upper())

    # Active legend trackers
    tracker_cards: list[str] = []
    for tr in stats.trackers:
        badge_parts: list[str] = []
        if tr.rank_top_percent:
            badge_parts.append(f'<span class="tracker-top">{_esc(tr.rank_top_percent)}</span>')
        if tr.rank_pos > 0:
            badge_parts.append(f'<span class="tracker-pos">#{tr.rank_pos:,}</span>')
        badges_inline = f'<span class="tracker-badges">{"".join(badge_parts)}</span>' if badge_parts else ""
        tracker_cards.append(
            f"""
            <div class="stat-box">
              <div class="stat-label"><span>{_esc(tr.name)}</span>{badges_inline}</div>
              <div class="stat-val">{_esc(tr.value)}</div>
            </div>
            """
        )

    if not tracker_cards:
        tracker_cards.append(
            f"""
            <div class="stat-box">
              <div class="stat-label"><span>账号总击杀</span></div>
              <div class="stat-val">{stats.total_kills:,}</div>
            </div>
            <div class="stat-box">
              <div class="stat-label"><span>账号总伤害</span></div>
              <div class="stat-val">{stats.total_damage:,}</div>
            </div>
            <div class="stat-box">
              <div class="stat-label"><span>{("通行证等级" if stats.battlepass_level > 0 else "累计胜场")}</span></div>
              <div class="stat-val">{(f"Lv.{stats.battlepass_level}" if stats.battlepass_level > 0 else f"{stats.total_wins:,}")}</div>
            </div>
            """
        )

    # Top legends 2x2 roster grid
    top_legends_section_html = ""
    if stats.top_legends:
        roster_cards: list[str] = []
        for leg in stats.top_legends[:4]:
            leg_initial = _esc((leg.name[:1] or "L").upper())
            leg_icon = (
                f'<img class="roster-icon" src="{_esc(leg.icon_url)}" alt="{_esc(leg.name)}" '
                f'onerror="this.outerHTML=\'<div class=roster-icon-fallback>{leg_initial}</div>\'" />'
                if leg.icon_url
                else f'<div class="roster-icon-fallback">{leg_initial}</div>'
            )
            stat_rows: list[str] = []
            for tr in leg.trackers[:3]:
                meta_tags: list[str] = []
                if tr.rank_top_percent:
                    meta_tags.append(f'<span class="tracker-top">{_esc(tr.rank_top_percent)}</span>')
                if tr.rank_pos > 0:
                    meta_tags.append(f'<span class="tracker-pos">#{tr.rank_pos:,}</span>')
                stat_rows.append(
                    f"""
                    <div class="roster-stat-row">
                      <span class="roster-stat-name">{_esc(tr.name)}</span>
                      <span class="roster-stat-right">
                        {"".join(meta_tags)}
                        <span class="roster-stat-val">{_esc(tr.value)}</span>
                      </span>
                    </div>
                    """
                )
            roster_cards.append(
                f"""
                <div class="roster-card">
                  {leg_icon}
                  <div class="roster-body">
                    <div class="roster-name-row">
                      <span class="roster-cn">{_esc(leg.display_name)}</span>
                      <span class="roster-en">{_esc(leg.name)}</span>
                    </div>
                    {"".join(stat_rows)}
                  </div>
                </div>
                """
            )
        top_legends_section_html = (
            '<div class="roster-section">'
            '<div class="section-title">常用传奇战绩 · TOP LEGENDS</div>'
            f'<div class="roster-grid">{"".join(roster_cards)}</div>'
            "</div>"
        )

    tpl = _load_template("player_card.html", templates_dir)
    return _substitute(
        tpl,
        {
            "font_stack": _BASE_FONT_STACK,
            "bg_banner_css": bg_banner_css,
            "accent_color": accent,
            "glow_color": glow,
            "online_color": online_color,
            "player_name": _esc(stats.name),
            "uid": _esc(stats.uid),
            "uid_pill_html": uid_pill_html,
            "alias_html": alias_html,
            "avatar_html": avatar_html,
            "platform": _esc(stats.platform),
            "state_text": _esc(stats.current_state_text),
            "level": str(stats.level),
            "effective_level": f"{stats.effective_level:,}",
            "prestige_text": _esc(prestige_text),
            "level_progress_pct": str(level_progress),
            "battlepass_level": str(stats.battlepass_level),
            "battlepass_chip_html": battlepass_chip_html,
            "rank_img_html": rank_img_html,
            "display_rank": _esc(stats.display_rank),
            "rank_score": f"{stats.rank_score:,}",
            "rank_season_html": rank_season_html,
            "rank_meta_html": rank_meta_html,
            "ladder_html": ladder_html,
            "career_kpi_html": career_kpi_html,
            "display_legend": _esc(stats.display_legend),
            "selected_legend": _esc(stats.selected_legend),
            "legend_icon_html": legend_icon_html,
            "legend_watermark": legend_watermark,
            "cosmetics_html": cosmetics_html,
            "badges_html": badges_html,
            "tracker_cards_html": "".join(tracker_cards),
            "top_legends_section_html": top_legends_section_html,
            "updated_at": _now_label(),
        },
    )


def render_map_card_html(
    rotation: ApexMapRotation,
    *,
    templates_dir: str | Path | None = None,
) -> str:
    """Render Apex Legends map rotation card using hot-loaded `map_card.html`."""
    slots: list[ApexMapSlot] = [rotation.ranked, rotation.battle_royale]
    if rotation.ltm is not None:
        slots.append(rotation.ltm)

    panels: list[str] = []
    colors = ["#ef4444", "#38bdf8", "#a855f7"]
    for idx, slot in enumerate(slots):
        accent = colors[idx % len(colors)]
        bg = (
            f'background-image: linear-gradient(95deg, rgba(13,15,22,0.94) 38%, rgba(13,15,22,0.58) 100%), url("{_esc(slot.asset_url)}");'
            if slot.asset_url
            else "background: linear-gradient(135deg, #141722, #1e2230);"
        )
        ev_badge = f'<span class="ev-badge">{_esc(slot.event_name)}</span>' if slot.event_name else ""
        panels.append(
            f"""
            <div class="map-panel" style="{bg} border-left: 4px solid {accent};">
              <div class="map-left">
                <div class="mode-tag" style="color:{accent};">{_esc(slot.mode_label)} {ev_badge}</div>
                <div class="map-cn">{_esc(slot.current_map_cn)}</div>
                <div class="map-en">{_esc(slot.current_map)}</div>
              </div>
              <div class="map-right">
                <div class="rem-label">剩余时间</div>
                <div class="rem-time">{_esc(slot.remaining_text)}</div>
                <div class="next-map">下一张：<b>{_esc(slot.next_map_cn)}</b></div>
              </div>
            </div>
            """
        )

    tpl = _load_template("map_card.html", templates_dir)
    return _substitute(
        tpl,
        {
            "font_stack": _BASE_FONT_STACK,
            "map_panels_html": "".join(panels),
            "updated_at": _now_label(),
        },
    )


def render_predator_card_html(
    info: ApexPredatorInfo,
    *,
    templates_dir: str | Path | None = None,
) -> str:
    """Render Apex Predator RP threshold card using hot-loaded `predator_card.html`."""
    rows: list[str] = []
    for p in info.platforms:
        rows.append(
            f"""
            <div class="pred-box">
              <div class="plat-name">{_esc(p.platform_label)}</div>
              <div class="pred-rp">{p.val:,}<span>RP</span></div>
              <div class="pred-meta">第 {p.found_rank} 名门槛 · 大师+猎杀共 {p.total_masters_and_preds:,} 人</div>
            </div>
            """
        )

    tpl = _load_template("predator_card.html", templates_dir)
    return _substitute(
        tpl,
        {
            "font_stack": _BASE_FONT_STACK,
            "predator_boxes_html": "".join(rows),
            "updated_at": _now_label(),
        },
    )
