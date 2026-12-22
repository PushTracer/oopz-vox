"""Async Apex Legends Status (api.mozambiquehe.re) client with TTL caching."""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from oopz_mus.config import ApexConfig
from oopz_mus.plugins.apex.models import (
    ApexBadge,
    ApexLegendSummary,
    ApexMapRotation,
    ApexMapSlot,
    ApexPlatformPredator,
    ApexPlayerStats,
    ApexPredatorInfo,
    ApexTrackerStat,
    normalize_platform,
    translate_tracker_name,
)

logger = logging.getLogger(__name__)

_SEASON_RE = re.compile(
    r"^(?:(?:br[_\s]+)?ranked[_\s]+)?(?:season|s)\s*(\d+)(?:[_\s]+(?:split|s)[_\s]*(\d+))?$",
    re.IGNORECASE,
)


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or val == "":
            return default
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _clean_cosmetic(val: Any) -> str:
    text = str(val or "").strip()
    if text.lower() in {"", "none", "default", "n/a", "null"}:
        return ""
    return text


def _clean_url(val: Any) -> str:
    text = str(val or "").strip()
    if text.lower().startswith(("http://", "https://")):
        return text
    return ""


def _format_ranked_season(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    m = _SEASON_RE.match(text)
    if m:
        season_num = m.group(1)
        split_num = m.group(2)
        if split_num:
            return f"S{season_num} Split {split_num}"
        return f"S{season_num}"
    return text.replace("_", " ").strip()


def _parse_tracker_list(
    raw_items: Any,
) -> tuple[list[ApexTrackerStat], int, int, int, int, str, int]:
    """Parse a list of ALS tracker objects.

    Returns:
        (trackers, kills, damage, wins, career_kills, career_kills_top_pct, first_numeric_val)
    """
    trackers: list[ApexTrackerStat] = []
    kills = 0
    damage = 0
    wins = 0
    career_kills = 0
    career_kills_top_pct = ""
    first_numeric_val = 0

    if not isinstance(raw_items, list):
        return trackers, kills, damage, wins, career_kills, career_kills_top_pct, first_numeric_val

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_name = str(item.get("name") or "")
        val = item.get("value")
        if val is None:
            continue

        num_val = _safe_int(val, default=-1)
        if num_val >= 0:
            val_str = f"{num_val:,}"
            if first_numeric_val == 0 and num_val > 0:
                first_numeric_val = num_val
        else:
            val_str = str(val)

        pct_text = ""
        rank_pos = 0
        rank_info = item.get("rank")
        if isinstance(rank_info, dict):
            if rank_info.get("topPercent") is not None:
                pct = _safe_float(rank_info.get("topPercent"), default=0.0)
                if 0 < pct <= 100:
                    pct_text = f"Top {pct:.1f}%"
            pos = _safe_int(rank_info.get("rankPos"), default=0)
            if pos > 0:
                rank_pos = pos

        name_low = raw_name.strip().lower()
        if num_val >= 0:
            if "career kills" in name_low:
                if num_val > career_kills:
                    career_kills = num_val
                    career_kills_top_pct = pct_text
            elif name_low in {"br kills", "kills"} or (
                "kills" in name_low
                and "career" not in name_low
                and "event" not in name_low
                and "leader" not in name_low
            ):
                kills = max(kills, num_val)

            if name_low in {"br damage", "damage"} or (
                "damage" in name_low and "season" not in name_low
            ):
                damage = max(damage, num_val)

            if name_low in {"br wins", "wins", "wins with full squad"}:
                wins = max(wins, num_val)

        trackers.append(
            ApexTrackerStat(
                name=translate_tracker_name(raw_name),
                value=val_str,
                rank_top_percent=pct_text,
                rank_pos=rank_pos,
            )
        )

    return trackers, kills, damage, wins, career_kills, career_kills_top_pct, first_numeric_val


def parse_bridge_player_stats(data: dict[str, Any], *, platform: str = "PC") -> ApexPlayerStats:
    """Parse ALS `/bridge` JSON payload into structured ApexPlayerStats."""
    g = data.get("global") if isinstance(data.get("global"), dict) else {}
    rt = data.get("realtime") if isinstance(data.get("realtime"), dict) else {}
    legends = data.get("legends") if isinstance(data.get("legends"), dict) else {}
    selected = legends.get("selected") if isinstance(legends.get("selected"), dict) else {}
    all_legends = legends.get("all") if isinstance(legends.get("all"), dict) else {}
    total = data.get("total") if isinstance(data.get("total"), dict) else {}
    rank = g.get("rank") if isinstance(g.get("rank"), dict) else {}
    bp = g.get("battlepass") if isinstance(g.get("battlepass"), dict) else {}

    is_online = bool(_safe_int(rt.get("isOnline")))
    is_in_game = bool(_safe_int(rt.get("isInGame")))
    if is_in_game:
        state_text = "游戏中"
    elif is_online:
        state_text = "大厅在线"
    else:
        state_text = "离线"

    rank_top_percent = _safe_float(rank.get("ALStopPercent"), default=0.0)
    if not (0 < rank_top_percent <= 100):
        rank_top_percent = 0.0
    rank_season = _format_ranked_season(rank.get("rankedSeason"))

    img_assets = selected.get("ImgAssets") if isinstance(selected.get("ImgAssets"), dict) else {}
    sel_trackers, sel_kills, sel_damage, sel_wins, sel_career_kills, sel_career_pct, _ = _parse_tracker_list(
        selected.get("data")
    )

    game_info = selected.get("gameInfo") if isinstance(selected.get("gameInfo"), dict) else {}
    selected_skin = _clean_cosmetic(game_info.get("skin") or selected.get("skin"))
    selected_frame = _clean_cosmetic(game_info.get("frame") or selected.get("frame"))
    selected_pose = _clean_cosmetic(game_info.get("pose") or selected.get("pose"))
    selected_intro = _clean_cosmetic(game_info.get("intro") or selected.get("intro"))

    raw_badges = game_info.get("badges")
    if not isinstance(raw_badges, list):
        raw_badges = selected.get("badges") if isinstance(selected.get("badges"), list) else []
    selected_badges: list[str] = []
    equipped_badges: list[ApexBadge] = []
    for b in raw_badges:
        if not isinstance(b, dict):
            continue
        b_name = _clean_cosmetic(b.get("name"))
        if not b_name:
            continue
        b_val = _safe_int(b.get("value"), default=0)
        b_cat = str(b.get("category") or "").strip()
        b_img = _clean_url(b.get("img") or b.get("icon") or b.get("image"))
        selected_badges.append(f"{b_name} ({b_val:,})" if b_val > 1 else b_name)
        equipped_badges.append(
            ApexBadge(
                name=b_name,
                value=b_val,
                category=b_cat,
                img_url=b_img,
            )
        )
        if len(equipped_badges) >= 3:
            break

    # Extract Global career trackers and per-legend summaries from legends.all
    global_career_kills = sel_career_kills
    global_career_pct = sel_career_pct
    if isinstance(all_legends.get("Global"), dict):
        _, _, _, _, g_ck, g_ck_pct, _ = _parse_tracker_list(all_legends["Global"].get("data"))
        if g_ck > global_career_kills:
            global_career_kills = g_ck
            global_career_pct = g_ck_pct

    sum_kills = 0
    sum_damage = 0
    sum_wins = 0
    legend_summaries: list[ApexLegendSummary] = []
    for leg_name, leg_obj in all_legends.items():
        if leg_name == "Global" or not isinstance(leg_obj, dict):
            continue
        leg_data = leg_obj.get("data")
        if not isinstance(leg_data, list) or not leg_data:
            continue
        l_trackers, l_kills, l_damage, l_wins, _, _, l_first_num = _parse_tracker_list(leg_data)
        if not l_trackers:
            continue
        sum_kills += l_kills
        sum_damage += l_damage
        sum_wins += l_wins
        l_assets = leg_obj.get("ImgAssets") if isinstance(leg_obj.get("ImgAssets"), dict) else {}
        primary_score = l_kills * 1_000_000 + l_wins * 10_000 + l_damage // 100 + l_first_num
        legend_summaries.append(
            ApexLegendSummary(
                name=str(leg_name),
                icon_url=_clean_url(l_assets.get("icon")),
                banner_url=_clean_url(l_assets.get("banner")),
                trackers=l_trackers[:3],
                primary_score=primary_score,
            )
        )

    legend_summaries.sort(key=lambda item: item.primary_score, reverse=True)

    kills_from_total = _safe_int((total.get("kills") or {}).get("value") if isinstance(total.get("kills"), dict) else 0)
    damage_from_total = _safe_int((total.get("damage") or {}).get("value") if isinstance(total.get("damage"), dict) else 0)
    wins_from_total = _safe_int((total.get("wins") or {}).get("value") if isinstance(total.get("wins"), dict) else 0)

    total_kills = max(kills_from_total, sum_kills, sel_kills)
    career_kills = max(global_career_kills, total_kills)
    total_damage = max(damage_from_total, sum_damage, sel_damage)
    total_wins = max(wins_from_total, sum_wins, sel_wins)

    return ApexPlayerStats(
        name=str(g.get("name") or "Unknown"),
        uid=str(g.get("uid") or ""),
        platform=normalize_platform(str(g.get("platform") or platform)),
        level=_safe_int(g.get("level")),
        level_prestige=_safe_int(g.get("levelPrestige")),
        to_next_level_percent=max(0, min(100, _safe_int(g.get("toNextLevelPercent")))),
        rank_name=str(rank.get("rankName") or "Unranked"),
        rank_div=_safe_int(rank.get("rankDiv")),
        rank_score=_safe_int(rank.get("rankScore")),
        rank_img=_clean_url(rank.get("rankImg")),
        rank_top_percent=rank_top_percent,
        rank_season=rank_season,
        ladder_pos_platform=_safe_int(rank.get("ladderPosPlatform"), default=-1),
        battlepass_level=max(0, _safe_int(bp.get("level"), default=0)),
        is_online=is_online,
        is_in_game=is_in_game,
        current_state_text=state_text,
        selected_legend=str(selected.get("LegendName") or ""),
        selected_legend_banner=_clean_url(img_assets.get("banner")),
        selected_legend_icon=_clean_url(img_assets.get("icon")),
        selected_skin=selected_skin,
        selected_frame=selected_frame,
        selected_pose=selected_pose,
        selected_intro=selected_intro,
        selected_badges=selected_badges,
        equipped_badges=equipped_badges,
        trackers=sel_trackers[:3],
        career_kills=career_kills,
        career_kills_top_percent=global_career_pct,
        total_kills=total_kills,
        total_damage=total_damage,
        total_wins=total_wins,
        top_legends=legend_summaries[:4],
        avatar_url=_clean_url(g.get("avatar")),
    )


def parse_map_rotation(data: dict[str, Any]) -> ApexMapRotation:
    """Parse ALS `/maprotation?version=2` JSON payload."""
    def _parse_slot(section: Any, label: str) -> ApexMapSlot:
        sec = section if isinstance(section, dict) else {}
        cur = sec.get("current") if isinstance(sec.get("current"), dict) else {}
        nxt = sec.get("next") if isinstance(sec.get("next"), dict) else {}
        try:
            rem = int(cur.get("remainingSecs") or 0)
        except (TypeError, ValueError):
            rem = 0
        return ApexMapSlot(
            mode_label=label,
            current_map=str(cur.get("map") or "Unknown"),
            next_map=str(nxt.get("map") or "Unknown"),
            remaining_seconds=rem,
            asset_url=str(cur.get("asset") or ""),
            event_name=str(cur.get("eventName") or ""),
        )

    ranked = _parse_slot(data.get("ranked"), "排位赛 · RANKED")
    pubs = _parse_slot(data.get("battle_royale"), "匹配赛 · PUBS")
    ltm = _parse_slot(data.get("ltm"), "混合模式 · MIXTAPE") if isinstance(data.get("ltm"), dict) else None
    return ApexMapRotation(ranked=ranked, battle_royale=pubs, ltm=ltm)


def parse_predator_info(data: dict[str, Any]) -> ApexPredatorInfo:
    """Parse ALS `/predator` JSON payload."""
    rp = data.get("RP") if isinstance(data.get("RP"), dict) else {}
    mapping = [
        ("PC", "PC (Steam / EA)"),
        ("PS4", "PlayStation"),
        ("X1", "Xbox"),
        ("SWITCH", "Switch"),
    ]
    platforms: list[ApexPlatformPredator] = []
    for key, label in mapping:
        entry = rp.get(key)
        if not isinstance(entry, dict):
            continue
        try:
            val = int(entry.get("val") or 0)
            total = int(entry.get("totalMastersAndPreds") or 0)
            found = int(entry.get("foundRank") or 750)
        except (TypeError, ValueError):
            continue
        platforms.append(
            ApexPlatformPredator(
                platform=key,
                platform_label=label,
                val=val,
                total_masters_and_preds=total,
                found_rank=found,
            )
        )
    return ApexPredatorInfo(platforms=platforms)


class ApexApiClient:
    """Async client for Apex Legends Status (`api.mozambiquehe.re`)."""

    def __init__(self, config: ApexConfig) -> None:
        self.config = config
        self._session: Any = None
        self._cache: dict[str, tuple[float, Any]] = {}

    async def _get_session(self) -> Any:
        import aiohttp

        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            self._session = aiohttp.ClientSession(
                timeout=timeout,
                headers={"User-Agent": "oopz-mus-apex/1.0"},
            )
        return self._session

    def _get_cached(self, key: str) -> Any | None:
        item = self._cache.get(key)
        if item is None:
            return None
        expires_at, val = item
        if time.monotonic() >= expires_at:
            self._cache.pop(key, None)
            return None
        return val

    def _set_cached(self, key: str, val: Any, ttl: int | None = None) -> None:
        effective_ttl = self.config.cache_ttl_seconds if ttl is None else ttl
        self._cache[key] = (time.monotonic() + max(5, effective_ttl), val)

    async def _request_json(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        if not self.config.api_key:
            raise RuntimeError("APEX_API_KEY 未配置，请在 .env 中填入你的 Apex Legends Status API Key。")

        url = f"{self.config.api_base_url.rstrip('/')}/{path.lstrip('/')}"
        headers = {"Authorization": self.config.api_key}
        proxy = self.config.proxy or None

        session = await self._get_session()
        async with session.get(url, params=params, headers=headers, proxy=proxy) as resp:
            if resp.status == 429:
                raise RuntimeError("Apex API 请求过于频繁，请稍等几秒再试。")
            if resp.status in {401, 403}:
                raise RuntimeError("Apex API Key 无效或未授权，请检查 .env 中的 APEX_API_KEY。")

            raw_text = await resp.text()
            try:
                data = await resp.json(content_type=None)
            except Exception:
                data = None

            if resp.status == 404:
                err_detail = ""
                if isinstance(data, dict) and data.get("Error"):
                    err_detail = str(data["Error"])
                elif raw_text.strip():
                    err_detail = raw_text.strip()[:160]
                logger.warning("Apex API 404 on %s params=%s body=%s", path, params, err_detail)
                raise ValueError(
                    f"未找到该 Apex 玩家（{err_detail or 'HTTP 404'}）。"
                    "可尝试：1) 确认 EA 隐私设置允许被搜索；2) 先在 apexlegendsstatus.com 查一次；"
                    "3) 或使用 `/apex bind uid:你的数字UID` 绑定。"
                )

            if not isinstance(data, dict):
                raise RuntimeError(f"Apex API 返回异常 (HTTP {resp.status}): {raw_text[:160]}")
            if data.get("Error"):
                err_msg = str(data["Error"])
                if "not found" in err_msg.lower() or "player" in err_msg.lower():
                    raise ValueError(f"未找到玩家：{err_msg}（请确认使用 EA 账号名或 `uid:数字UID`）")
                raise RuntimeError(f"Apex API 报错：{err_msg}")
            if resp.status >= 400:
                raise RuntimeError(f"Apex API HTTP {resp.status}: {raw_text[:160]}")
            return data

    async def fetch_player(
        self,
        *,
        player: str = "",
        uid: str = "",
        platform: str = "PC",
        force: bool = False,
    ) -> ApexPlayerStats:
        plat = normalize_platform(platform, default=self.config.default_platform)
        cache_key = f"player:{plat}:{uid or player.lower()}"
        if not force:
            cached = self._get_cached(cache_key)
            if cached is not None:
                return cached

        params: dict[str, Any] = {"platform": plat, "version": 5}
        if uid:
            params["uid"] = uid
        elif player:
            params["player"] = player
        else:
            raise ValueError("请提供 EA 游戏名或 UID")

        data = await self._request_json("bridge", params)
        stats = parse_bridge_player_stats(data, platform=plat)
        self._set_cached(cache_key, stats)
        return stats

    async def fetch_map_rotation(self, *, force: bool = False) -> ApexMapRotation:
        cache_key = "maprotation:v2"
        if not force:
            cached = self._get_cached(cache_key)
            if cached is not None:
                return cached

        data = await self._request_json("maprotation", {"version": 2})
        rotation = parse_map_rotation(data)
        self._set_cached(cache_key, rotation, ttl=min(self.config.cache_ttl_seconds, 45))
        return rotation

    async def fetch_predator(self, *, force: bool = False) -> ApexPredatorInfo:
        cache_key = "predator"
        if not force:
            cached = self._get_cached(cache_key)
            if cached is not None:
                return cached

        data = await self._request_json("predator", {})
        info = parse_predator_info(data)
        self._set_cached(cache_key, info, ttl=max(self.config.cache_ttl_seconds, 120))
        return info

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None
