"""Asynchronous Deadlock API client and offline payload parsers."""

from __future__ import annotations

import asyncio
import math
import time
from collections import OrderedDict
from dataclasses import replace
from typing import Any

import aiohttp

from oopz_mus.config import DeadlockConfig
from oopz_mus.plugins.deadlock.models import (
    DeadlockHeroMeta,
    DeadlockHeroStat,
    DeadlockMatchEntry,
    DeadlockMetaHero,
    DeadlockPlayerStats,
    DeadlockRankMeta,
    parse_steam_account_id,
)

_DEFAULT_API_BASE = "https://api.deadlock-api.com"
_META_WINDOW_SECONDS = 14 * 24 * 60 * 60
_NORMAL_MATCH_PLAYERS = 12


def _json_rows(raw: Any) -> list[dict[str, Any]]:
    return [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        result = int(value)
    except (OverflowError, ValueError):
        return None
    if isinstance(value, float) and value != result:
        return None
    return result


def _count(value: Any) -> int:
    return max(0, _int_or_none(value) or 0)


def _rate(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, OverflowError, ValueError):
        return 0.0
    return number if math.isfinite(number) and number > 0 else 0.0


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _image_url(*values: Any) -> str:
    for value in values:
        url = _text(value)
        if url.lower().startswith(("https://", "http://")):
            return url
    return ""


def parse_heroes_assets(raw: Any) -> dict[int, DeadlockHeroMeta]:
    heroes: dict[int, DeadlockHeroMeta] = {}
    for row in _json_rows(raw):
        hero_id = _count(row.get("id"))
        if not hero_id:
            continue
        images = row["images"] if isinstance(row.get("images"), dict) else {}
        heroes[hero_id] = DeadlockHeroMeta(
            hero_id=hero_id,
            name=_text(row.get("name")) or f"英雄 #{hero_id}",
            class_name=_text(row.get("class_name")),
            icon_card_url=_image_url(images.get("icon_hero_card")),
            icon_small_url=_image_url(images.get("icon_image_small")),
        )
    return heroes


def parse_ranks_assets(raw: Any) -> dict[int, DeadlockRankMeta]:
    ranks: dict[int, DeadlockRankMeta] = {}
    for row in _json_rows(raw):
        tier = _int_or_none(row.get("tier"))
        if tier is None or tier < 0:
            continue
        images = row["images"] if isinstance(row.get("images"), dict) else {}
        ranks[tier] = DeadlockRankMeta(
            tier=tier,
            name=_text(row.get("name")) or ("未定级" if tier == 0 else f"段位 {tier}"),
            color=_text(row.get("color")) or "#94a3b8",
            image_url=_image_url(images.get("large"), images.get("medium"), images.get("small")),
        )
    return ranks


def _hero_identity(heroes: dict[int, DeadlockHeroMeta], hero_id: int) -> DeadlockHeroMeta:
    hero = heroes.get(hero_id)
    if hero is not None:
        return hero
    return DeadlockHeroMeta(hero_id, f"英雄 #{hero_id}" if hero_id else "未知英雄")


def _parse_hero_stat(row: dict[str, Any], hero: DeadlockHeroMeta) -> DeadlockHeroStat:
    return DeadlockHeroStat(
        hero_id=hero.hero_id,
        hero_name=hero.name,
        icon_url=hero.icon_card_url or hero.icon_small_url,
        matches=_count(row.get("matches_played")),
        wins=_count(row.get("wins")),
        kills=_count(row.get("kills")),
        deaths=_count(row.get("deaths")),
        assists=_count(row.get("assists")),
        networth_per_min=_rate(row.get("networth_per_min")),
        damage_per_min=_rate(row.get("damage_per_min")),
        accuracy=_rate(row.get("accuracy")),
        crit_shot_rate=_rate(row.get("crit_shot_rate")),
        time_played_s=_count(row.get("time_played")),
        last_played=_count(row.get("last_played")),
    )


def _parse_match(row: dict[str, Any], hero: DeadlockHeroMeta) -> DeadlockMatchEntry:
    outcome = _int_or_none(row.get("player_match_outcome")) or 0
    if outcome not in (1, 2, 3, 4, 5):
        result = _int_or_none(row.get("match_result"))
        team = _int_or_none(row.get("player_team"))
        if result in (0, 1) and team in (0, 1):
            outcome = 1 if result == team else 2

    return DeadlockMatchEntry(
        match_id=_count(row.get("match_id")),
        hero_id=hero.hero_id,
        hero_name=hero.name,
        hero_icon_url=hero.icon_small_url or hero.icon_card_url,
        won=outcome == 1,
        outcome_code=outcome,
        kills=_count(row.get("player_kills")),
        deaths=_count(row.get("player_deaths")),
        assists=_count(row.get("player_assists")),
        net_worth=_count(row.get("net_worth")),
        last_hits=_count(row.get("last_hits")),
        denies=_count(row.get("denies")),
        duration_s=_count(row.get("match_duration_s")),
        start_time=_count(row.get("start_time")),
        ranked_delta=_int_or_none(row.get("ranked_delta")),
        ranked_badge=_int_or_none(row.get("ranked_display_badge")),
    )


def _hero_stats_from_matches(
    history: list[tuple[DeadlockMatchEntry, dict[str, Any]]],
    heroes: dict[int, DeadlockHeroMeta],
) -> list[DeadlockHeroStat]:
    by_hero: dict[int, DeadlockHeroStat] = {}
    for match, row in history:
        stat = by_hero.get(match.hero_id)
        if stat is None:
            hero = _hero_identity(heroes, match.hero_id)
            stat = DeadlockHeroStat(hero.hero_id, hero.name, hero.icon_card_url or hero.icon_small_url)
            by_hero[match.hero_id] = stat

        stat.matches += 1
        stat.wins += match.won
        stat.kills += match.kills
        stat.deaths += match.deaths
        stat.assists += match.assists
        stat.time_played_s += match.duration_s
        stat.last_played = max(stat.last_played, match.start_time)
        damage = row.get("damage_per_min")
        if match.duration_s:
            stat.networth_per_min += match.net_worth * 60 / match.duration_s
            if damage is None:
                damage_total = row.get("player_damage", row.get("total_player_damage"))
                damage = _count(damage_total) * 60 / match.duration_s
        stat.damage_per_min += _rate(damage)
    for stat in by_hero.values():
        stat.networth_per_min /= stat.matches
        stat.damage_per_min /= stat.matches
    return list(by_hero.values())


def parse_player_stats_payload(
    account_id: int,
    *,
    profile_raw: dict[str, Any] | None,
    rank_raw: dict[str, Any] | None,
    hero_stats_raw: list[dict[str, Any]] | None,
    match_history_raw: list[dict[str, Any]] | None,
    heroes: dict[int, DeadlockHeroMeta],
    ranks: dict[int, DeadlockRankMeta],
    api_base_url: str = _DEFAULT_API_BASE,
    steam_name_hint: str = "",
) -> DeadlockPlayerStats:
    """Combine the profile, rank, per-hero stats, and match history for one account."""
    profile = profile_raw or {}
    raw_rank = rank_raw or {}
    badge = _count(raw_rank.get("badge"))
    tier, subrank = divmod(badge, 10)
    rank_field = _int_or_none(raw_rank.get("rank"))
    subrank_field = _int_or_none(raw_rank.get("subrank"))
    if rank_field is not None:
        tier = max(0, rank_field)
    if subrank_field is not None:
        subrank = max(0, subrank_field)
    if tier == 0:
        subrank = 0
    rank = ranks.get(tier) or DeadlockRankMeta(tier, "未定级" if tier == 0 else f"段位 {tier}")
    rank_image_url = rank.image_url
    if tier > 0 and subrank > 0:
        rank_image_url = f"{api_base_url.rstrip('/')}/v1/assets/ranks/{tier}/{subrank}/image"

    history = [
        (_parse_match(row, _hero_identity(heroes, _count(row.get("hero_id")))), row)
        for row in _json_rows(match_history_raw)
    ]
    history.sort(key=lambda pair: (pair[0].start_time, pair[0].match_id), reverse=True)
    hero_stats = [
        _parse_hero_stat(row, _hero_identity(heroes, _count(row.get("hero_id"))))
        for row in _json_rows(hero_stats_raw)
        if _count(row.get("matches_played")) > 0
    ]
    if not hero_stats:
        hero_stats = _hero_stats_from_matches(history, heroes)

    total_matches = sum(stat.matches for stat in hero_stats)
    denominator = total_matches or 1
    top_heroes = sorted(
        (stat for stat in hero_stats if stat.hero_id > 0),
        key=lambda stat: (-stat.matches, -stat.last_played, stat.hero_id),
    )
    return DeadlockPlayerStats(
        account_id=account_id,
        steam_name=_text(profile.get("personaname")) or steam_name_hint.strip() or f"Steam {account_id}",
        avatar_url=_image_url(profile.get("avatarfull"), profile.get("avatarmedium"), profile.get("avatar")),
        badge=badge or tier * 10 + subrank,
        rank_tier=tier,
        subrank=subrank,
        rank_name=rank.name,
        rank_color=rank.color,
        rank_image_url=rank_image_url,
        total_matches=total_matches,
        total_wins=sum(stat.wins for stat in hero_stats),
        avg_kills=sum(stat.kills for stat in hero_stats) / denominator,
        avg_deaths=sum(stat.deaths for stat in hero_stats) / denominator,
        avg_assists=sum(stat.assists for stat in hero_stats) / denominator,
        avg_souls_per_min=sum(stat.networth_per_min * stat.matches for stat in hero_stats) / denominator,
        avg_damage_per_min=sum(stat.damage_per_min * stat.matches for stat in hero_stats) / denominator,
        matches_last_30d=_count(profile.get("matches_played_last_30d")),
        top_heroes=top_heroes[:4],
        recent_matches=[match for match, _ in history[:8]],
    )


def parse_hero_meta_payload(
    raw: list[dict[str, Any]] | None,
    heroes: dict[int, DeadlockHeroMeta],
    *,
    limit: int = 12,
) -> list[DeadlockMetaHero]:
    rows = [
        row for row in _json_rows(raw)
        if _count(row.get("hero_id")) and _count(row.get("matches"))
    ]
    # Hero rows count player appearances. A standard match has twelve appearances.
    total_appearances = sum(_count(row.get("matches")) for row in rows)
    result = []
    for row in rows:
        hero = _hero_identity(heroes, _count(row.get("hero_id")))
        matches = _count(row.get("matches"))
        wins = _count(row.get("wins"))
        result.append(DeadlockMetaHero(
            hero_id=hero.hero_id,
            hero_name=hero.name,
            icon_url=hero.icon_small_url or hero.icon_card_url,
            matches=matches,
            wins=wins,
            losses=_count(row.get("losses")),
            win_rate=min(100.0, wins * 100 / matches),
            pick_rate=min(100.0, matches * _NORMAL_MATCH_PLAYERS * 100 / total_appearances),
            avg_kda=(_count(row.get("total_kills")) + _count(row.get("total_assists")))
            / max(1, _count(row.get("total_deaths"))),
        ))
    result.sort(key=lambda hero: (-hero.win_rate, -hero.matches, hero.hero_id))
    return result[:max(0, limit)]


class DeadlockApiClient:
    """Fetch Deadlock API data with independently cached assets and statistics."""

    def __init__(self, config: DeadlockConfig) -> None:
        self.config = config
        self._session: aiohttp.ClientSession | None = None
        self._cache: OrderedDict[tuple[object, ...], tuple[float, Any]] = OrderedDict()
        self._assets_lock = asyncio.Lock()
        self._meta_lock = asyncio.Lock()

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            headers = {"User-Agent": "oopz-mus-deadlock/1.0"}
            if self.config.api_key.strip():
                headers["X-API-Key"] = self.config.api_key.strip()
            self._session = aiohttp.ClientSession(
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=self.config.timeout_seconds),
            )
        return self._session

    async def close(self) -> None:
        session, self._session = self._session, None
        if session is not None and not session.closed:
            await session.close()

    def _get_cached(self, key: tuple[object, ...]) -> Any:
        if key not in self._cache:
            return None
        expires_at, value = self._cache[key]
        if expires_at <= time.monotonic():
            del self._cache[key]
            return None
        self._cache.move_to_end(key)
        return value

    def _set_cached(self, key: tuple[object, ...], value: Any, ttl: int) -> None:
        if ttl <= 0:
            return
        self._cache[key] = (time.monotonic() + ttl, value)
        self._cache.move_to_end(key)
        if len(self._cache) > 512:
            self._cache.popitem(last=False)

    async def _request_json(
        self,
        path: str,
        params: dict[str, str | int] | None = None,
        *,
        missing_ok: bool = False,
    ) -> Any:
        url = f"{self.config.api_base_url.rstrip('/')}{path}"
        try:
            async with self._get_session().get(
                url, params=params, proxy=self.config.proxy or None
            ) as response:
                if response.status == 404 and missing_ok:
                    return None
                if response.status in (429, 503):
                    reason = (
                        "Deadlock API 请求过于频繁"
                        if response.status == 429
                        else "Deadlock API 暂时繁忙"
                    )
                    retry_after = _int_or_none(response.headers.get("Retry-After"))
                    wait = f"{retry_after} 秒后" if retry_after and retry_after > 0 else "稍后"
                    raise RuntimeError(f"{reason}（HTTP {response.status}），请{wait}再试。")
                if response.status in (401, 403):
                    raise RuntimeError("Deadlock API 拒绝了请求，请检查 API Key 配置。")
                if response.status >= 400:
                    raise RuntimeError(f"Deadlock API 请求失败（HTTP {response.status}）。")
                try:
                    return await response.json(content_type=None)
                except ValueError as exc:
                    raise RuntimeError("Deadlock API 返回的数据无法解析。") from exc
        except asyncio.TimeoutError as exc:
            raise RuntimeError("Deadlock API 请求超时，请稍后再试。") from exc
        except aiohttp.ClientError as exc:
            raise RuntimeError("无法连接 Deadlock API，请稍后再试。") from exc

    async def _request_rows(
        self,
        path: str,
        params: dict[str, str | int] | None = None,
        *,
        missing_ok: bool = False,
    ) -> list[dict[str, Any]]:
        raw = await self._request_json(path, params, missing_ok=missing_ok)
        if raw is None and missing_ok:
            return []
        if not isinstance(raw, list):
            raise RuntimeError("Deadlock API 返回了异常的数据格式。")
        return _json_rows(raw)

    async def fetch_assets(
        self, force: bool = False
    ) -> tuple[dict[int, DeadlockHeroMeta], dict[int, DeadlockRankMeta]]:
        key = ("assets",)
        async with self._assets_lock:
            cached = None if force else self._get_cached(key)
            if cached is not None:
                return cached
            language = self.config.language.strip() or "schinese"
            hero_rows, rank_rows = await asyncio.gather(
                self._request_rows("/v1/assets/heroes", {"language": language, "only_active": "true"}),
                self._request_rows("/v1/assets/ranks", {"language": language}),
            )
            assets = parse_heroes_assets(hero_rows), parse_ranks_assets(rank_rows)
            self._set_cached(key, assets, self.config.assets_ttl_seconds)
            return assets

    async def search_steam_players(
        self, query: str, limit: int = 5
    ) -> list[dict[str, Any]]:
        query = query.strip()
        if not query or limit <= 0:
            return []
        key = ("search", query.casefold(), limit)
        cached = self._get_cached(key)
        if cached is not None:
            return cached
        rows = await self._request_rows(
            "/v1/players/steam-search", {"search_query": query, "limit": limit}
        )
        profiles = [
            row for row in rows if parse_steam_account_id(str(row.get("account_id") or ""))
        ][:limit]
        self._set_cached(key, profiles, self.config.cache_ttl_seconds)
        return profiles

    async def _fetch_profile(self, account_id: int, *, force: bool = False) -> dict[str, Any]:
        key = ("profile", account_id)
        cached = None if force else self._get_cached(key)
        if cached is not None:
            return cached
        rows = await self._request_rows(
            "/v1/players/steam", {"account_ids": account_id}, missing_ok=True
        )
        profile = next(
            (row for row in rows if parse_steam_account_id(str(row.get("account_id") or "")) == account_id),
            {},
        )
        self._set_cached(key, profile, self.config.cache_ttl_seconds)
        return profile

    async def resolve_account(self, query: str) -> tuple[int, str, str]:
        query = query.strip()
        if not query:
            raise ValueError("请输入 Steam 昵称、好友码或 SteamID。")

        account_id = parse_steam_account_id(query)
        if account_id is not None:
            profile = await self._fetch_profile(account_id)
        else:
            profiles = await self.search_steam_players(query)
            if not profiles:
                raise ValueError("未找到 Steam 玩家，请核对昵称或使用 Steam 好友码。")
            profile = next(
                (row for row in profiles if _text(row.get("personaname")).casefold() == query.casefold()),
                profiles[0],
            )
            account_id = parse_steam_account_id(str(profile.get("account_id") or ""))
            if account_id is None:
                raise ValueError("Deadlock API 返回的 Steam 账号 ID 无效。")
            self._set_cached(("profile", account_id), profile, self.config.cache_ttl_seconds)

        return (
            account_id,
            _text(profile.get("personaname")) or f"Steam {account_id}",
            _image_url(profile.get("avatarfull"), profile.get("avatarmedium"), profile.get("avatar")),
        )

    async def fetch_player_stats(
        self, account_id: int, steam_name_hint: str = "", force: bool = False
    ) -> DeadlockPlayerStats:
        if parse_steam_account_id(str(account_id)) != account_id:
            raise ValueError("Steam AccountID 无效。")
        key = ("player", account_id)
        stats = None if force else self._get_cached(key)
        if stats is None:
            profile, rank, hero_rows, history_rows, assets = await asyncio.gather(
                self._fetch_profile(account_id, force=force),
                self._request_json(f"/v1/players/{account_id}/rank", missing_ok=True),
                self._request_rows("/v1/players/hero-stats", {"account_ids": account_id}, missing_ok=True),
                self._request_rows(f"/v1/players/{account_id}/match-history", missing_ok=True),
                self.fetch_assets(),
            )
            if rank is not None and not isinstance(rank, dict):
                raise RuntimeError("Deadlock API 返回了异常的段位数据。")
            heroes, ranks = assets
            stats = parse_player_stats_payload(
                account_id,
                profile_raw=profile,
                rank_raw=rank,
                hero_stats_raw=hero_rows,
                match_history_raw=history_rows,
                heroes=heroes,
                ranks=ranks,
                api_base_url=self.config.api_base_url,
            )
            stats.fetched_at = time.time()
            self._set_cached(key, stats, self.config.cache_ttl_seconds)

        if stats.steam_name == f"Steam {account_id}" and steam_name_hint.strip():
            return replace(stats, steam_name=steam_name_hint.strip())
        return stats

    async def fetch_hero_meta(
        self, limit: int = 12, force: bool = False
    ) -> list[DeadlockMetaHero]:
        if limit <= 0:
            return []
        key = ("meta",)
        async with self._meta_lock:
            cached = None if force else self._get_cached(key)
            if cached is not None:
                return cached[:limit]
            # Round down to the hour to maximize Deadlock API edge cache hits.
            min_ts = ((int(time.time()) - _META_WINDOW_SECONDS) // 3600) * 3600
            rows, (heroes, _) = await asyncio.gather(
                self._request_rows(
                    "/v1/analytics/hero-stats",
                    {"min_unix_timestamp": min_ts},
                ),
                self.fetch_assets(),
            )
            result = parse_hero_meta_payload(rows, heroes, limit=len(rows))
            self._set_cached(key, result, self.config.cache_ttl_seconds)
            return result[:limit]
