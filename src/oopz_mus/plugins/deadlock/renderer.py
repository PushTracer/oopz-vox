"""HTML renderers for Deadlock cards with editable templates."""

from __future__ import annotations

import html
import logging
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from oopz_mus.plugins.deadlock.models import (
    DeadlockHeroStat,
    DeadlockMatchEntry,
    DeadlockMetaHero,
    DeadlockPlayerStats,
    format_duration_mmss,
)

logger = logging.getLogger(__name__)

BUILTIN_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
DEFAULT_TEMPLATE_FILES = ("player_card.html", "meta_card.html")
_TZ = timezone(timedelta(hours=8))
_PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")
_RAW_ID_RE = re.compile(r"(?:[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}|[0-9a-f]{8,32})", re.I)
_COLOR_RE = re.compile(r"#(?:[0-9a-f]{3}|[0-9a-f]{6})", re.I)


def ensure_default_templates(templates_dir: str | Path) -> Path:
    target_dir = Path(templates_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    for filename in DEFAULT_TEMPLATE_FILES:
        target = target_dir / filename
        if target.exists():
            continue
        source = (BUILTIN_TEMPLATES_DIR / filename).read_text(encoding="utf-8")
        try:
            with target.open("x", encoding="utf-8") as handle:
                handle.write(source)
        except FileExistsError:
            continue
        logger.info("Initialized editable Deadlock card template: %s", target)
    return target_dir


def is_displayable_alias(alias: str, *, player_name: str = "", oopz_uid: str = "") -> bool:
    text = alias.strip().casefold()
    uid = oopz_uid.strip().casefold()
    if not text or text == player_name.strip().casefold():
        return False
    if text == uid or (len(text) >= 6 and uid.startswith(text)):
        return False
    return not (_RAW_ID_RE.fullmatch(text) and any(char.isdigit() for char in text))


def _render(filename: str, templates_dir: str | Path | None, **context: str) -> str:
    template = None
    if templates_dir is not None:
        external = Path(templates_dir) / filename
        try:
            template = external.read_text(encoding="utf-8")
        except FileNotFoundError:
            pass
        except (OSError, UnicodeError) as exc:
            logger.warning("Failed to read external Deadlock template %s: %s", external, exc)
    if template is None:
        template = (BUILTIN_TEMPLATES_DIR / filename).read_text(encoding="utf-8")
    return _PLACEHOLDER_RE.sub(lambda match: context.get(match[1], match[0]), template)


def _esc(value: object) -> str:
    return html.escape(str(value))


def _emblem(url: str, fallback: str, css_class: str = "") -> str:
    image = ""
    url = url.strip()
    if url.lower().startswith(("https://", "http://")):
        image = f'<img src="{_esc(url)}" alt="" onerror="this.remove()">'
    return (
        f'<span class="emblem {css_class}" aria-hidden="true">{image}'
        f'<span class="emblem-fallback">{_esc(fallback)}</span></span>'
    )


def _number(value: int | float, spec: str) -> str:
    return _esc(format(value, spec))


def _percent(value: float) -> str:
    bounded = min(100.0, max(0.0, value)) if math.isfinite(value) else 0.0
    return _esc(f"{bounded:.1f}%")


def _win_meter(win_rate: float) -> str:
    width = _percent(win_rate)
    return f'<span class="meter" aria-hidden="true"><span style="width:{width}"></span></span>'


def _timestamp(timestamp: float = 0.0) -> str:
    value = datetime.fromtimestamp(timestamp, _TZ) if timestamp > 0 else datetime.now(_TZ)
    return value.strftime("%Y-%m-%d %H:%M") + " UTC+8"


def _hero_tile(hero: DeadlockHeroStat) -> str:
    return (
        '<article class="hero">'
        '<div class="hero-head">'
        f'{_emblem(hero.icon_url, hero.hero_name[:1] or "◆")}'
        f'<div class="hero-name"><h3>{_esc(hero.hero_name)}</h3>'
        f'<span>{_number(hero.matches, ",")} 场</span></div></div>'
        f'<div class="hero-win"><span>胜率</span><strong>{_percent(hero.win_rate)}</strong></div>'
        f'{_win_meter(hero.win_rate)}'
        '<dl class="hero-numbers">'
        f'<div><dt>场均 K/D/A</dt><dd>{_esc(hero.avg_kda_text)}</dd></div>'
        f'<div><dt>分均魂数</dt><dd>{_number(hero.networth_per_min, ",.0f")}</dd></div>'
        '</dl></article>'
    )


def _match_row(match: DeadlockMatchEntry) -> str:
    if match.won:
        outcome, css_class = "胜", "victory"
    elif match.outcome_code == 2:
        outcome, css_class = "负", "defeat"
    else:
        outcome, css_class = "未知", ""
    delta = match.ranked_delta
    change = "—" if delta is None else (f"{delta:+,}" if delta else "0")
    delta_class = "gain" if delta and delta > 0 else "drop" if delta and delta < 0 else ""
    return (
        f'<tr class="{css_class}"><td class="outcome">{_esc(outcome)}</td>'
        f'<td><div class="match-hero">{_emblem(match.hero_icon_url, match.hero_name[:1] or "◆")}'
        f'<span>{_esc(match.hero_name)}</span></div></td>'
        f'<td>{_number(match.kills, ",")} / {_number(match.deaths, ",")} / '
        f'{_number(match.assists, ",")}</td>'
        f'<td>{_number(match.net_worth, ",")}</td><td>{_esc(format_duration_mmss(match.duration_s))}</td>'
        f'<td class="{delta_class}">{_esc(change)}</td></tr>'
    )


def render_player_card_html(
    stats: DeadlockPlayerStats,
    *,
    alias: str = "",
    templates_dir: str | Path | None = None,
) -> str:
    alias_html = (
        f'<span class="alias">{_esc(alias.strip())}</span>'
        if is_displayable_alias(alias, player_name=stats.steam_name)
        else ""
    )
    accent = stats.rank_color.strip()
    if not _COLOR_RE.fullmatch(accent):
        accent = "#94a3b8"

    hero_tiles = "".join(_hero_tile(hero) for hero in stats.top_heroes[:4])
    recent_matches = stats.recent_matches[:8]
    match_rows = "".join(_match_row(match) for match in recent_matches)
    return _render(
        "player_card.html",
        templates_dir,
        player_name=_esc(stats.steam_name),
        account_id=_esc(stats.account_id),
        avatar_html=_emblem(stats.avatar_url, stats.steam_name[:1] or "◆", "avatar"),
        alias_html=alias_html,
        rank_name=_esc(stats.display_rank),
        rank_color=accent,
        rank_emblem_html=_emblem(stats.rank_image_url, "◆", "rank-emblem"),
        win_rate=_percent(stats.win_rate),
        total_matches=_number(stats.total_matches, ","),
        kda_ratio=_number(stats.kda_ratio, ".2f"),
        souls_per_min=_number(stats.avg_souls_per_min, ",.0f"),
        damage_per_min=_number(stats.avg_damage_per_min, ",.0f"),
        hero_tiles_html=hero_tiles or '<p class="empty">暂无英雄统计</p>',
        match_rows_html=match_rows or '<tr><td colspan="6" class="empty">暂无比赛记录</td></tr>',
        recent_record=_esc(stats.recent_record_text) if recent_matches else "—",
        updated_at=_esc(_timestamp(stats.fetched_at)),
    )


def _meta_row(index: int, hero: DeadlockMetaHero) -> str:
    return (
        f'<tr><td class="position">{_number(index, "02d")}</td>'
        f'<td><div class="meta-hero">{_emblem(hero.icon_url, hero.hero_name[:1] or "◆")}'
        f'<span>{_esc(hero.hero_name)}</span></div></td>'
        f'<td><div class="win-cell">{_win_meter(hero.win_rate)}'
        f'<strong>{_percent(hero.win_rate)}</strong></div></td>'
        f'<td>{_percent(hero.pick_rate)}</td><td>{_number(hero.avg_kda, ".2f")}</td>'
        f'<td>{_number(hero.matches, ",")}</td></tr>'
    )


def render_meta_card_html(
    heroes: list[DeadlockMetaHero],
    *,
    templates_dir: str | Path | None = None,
) -> str:
    rows = "".join(_meta_row(index, hero) for index, hero in enumerate(heroes, start=1))
    return _render(
        "meta_card.html",
        templates_dir,
        hero_rows_html=rows or '<tr><td colspan="6" class="empty">暂无英雄统计</td></tr>',
        updated_at=_esc(_timestamp()),
    )
