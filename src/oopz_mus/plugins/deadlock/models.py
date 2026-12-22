"""Domain models and display helpers for Deadlock."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

STEAM64_OFFSET = 76561197960265728
_MAX_ACCOUNT_ID = 4294967295
_PROFILE_RE = re.compile(
    r"(?:https?://)?(?:www\.)?steamcommunity\.com/profiles/([0-9]+)/?(?:[?#][^\s]*)?",
    re.IGNORECASE,
)
_STEAM_ID_RE = re.compile(
    r"(?:\[U:1:([0-9]+)\]|U:1:([0-9]+)|(?:(?:id|steam):\s*)?([0-9]+))",
    re.IGNORECASE,
)
_ROMAN_DIVISIONS = ("I", "II", "III", "IV", "V", "VI")
_SPOKEN_DIVISIONS = ("一", "二", "三", "四", "五", "六")


def parse_steam_account_id(raw: str) -> int | None:
    """Normalize a Steam user identifier to a positive 32-bit account ID."""
    text = raw.strip()
    profile = _PROFILE_RE.fullmatch(text)
    steam_id = None if profile else _STEAM_ID_RE.fullmatch(text)
    if profile:
        digits = profile[1]
    elif steam_id:
        digits = steam_id[1] or steam_id[2] or steam_id[3]
    else:
        return None

    digits = digits.lstrip("0")
    if not 1 <= len(digits) <= 17:
        return None
    account_id = int(digits)
    if profile or (steam_id and steam_id[3] and account_id >= STEAM64_OFFSET):
        account_id -= STEAM64_OFFSET
    return account_id if 1 <= account_id <= _MAX_ACCOUNT_ID else None


def format_duration_mmss(seconds: int) -> str:
    minutes, seconds = divmod(max(0, seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"


def format_badge_label(tier: int, subrank: int, rank_name: str = "") -> str:
    if tier <= 0:
        return "未定级"
    name = rank_name.strip() or f"段位 {tier}"
    if subrank <= 0:
        return name
    division = _ROMAN_DIVISIONS[subrank - 1] if subrank <= len(_ROMAN_DIVISIONS) else str(subrank)
    return f"{name} {division}"


def _win_rate(wins: int, matches: int) -> float:
    return min(100.0, max(0.0, wins * 100 / matches)) if matches > 0 else 0.0


@dataclass(slots=True)
class DeadlockBinding:
    oopz_uid: str
    account_id: int
    steam_name: str
    agora_pid: str = ""
    alias: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "oopz_uid": self.oopz_uid,
            "account_id": self.account_id,
            "steam_name": self.steam_name,
            "agora_pid": self.agora_pid,
            "alias": self.alias,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeadlockBinding:
        return cls(
            oopz_uid=str(data.get("oopz_uid") or "").strip(),
            account_id=parse_steam_account_id(str(data.get("account_id") or "")) or 0,
            steam_name=str(data.get("steam_name") or ""),
            agora_pid=str(data.get("agora_pid") or "").strip(),
            alias=str(data.get("alias") or ""),
        )


@dataclass(slots=True)
class DeadlockRankMeta:
    tier: int
    name: str
    color: str = "#94a3b8"
    image_url: str = ""


@dataclass(slots=True)
class DeadlockHeroMeta:
    hero_id: int
    name: str
    class_name: str = ""
    icon_card_url: str = ""
    icon_small_url: str = ""


@dataclass(slots=True)
class DeadlockHeroStat:
    hero_id: int
    hero_name: str
    icon_url: str = ""
    matches: int = 0
    wins: int = 0
    kills: int = 0
    deaths: int = 0
    assists: int = 0
    networth_per_min: float = 0.0
    damage_per_min: float = 0.0
    accuracy: float = 0.0
    crit_shot_rate: float = 0.0
    time_played_s: int = 0
    last_played: int = 0

    @property
    def win_rate(self) -> float:
        return _win_rate(self.wins, self.matches)

    @property
    def kda_ratio(self) -> float:
        return (self.kills + self.assists) / max(1, self.deaths)

    @property
    def avg_kills(self) -> float:
        return self.kills / self.matches if self.matches > 0 else 0.0

    @property
    def avg_deaths(self) -> float:
        return self.deaths / self.matches if self.matches > 0 else 0.0

    @property
    def avg_assists(self) -> float:
        return self.assists / self.matches if self.matches > 0 else 0.0

    @property
    def avg_kda_text(self) -> str:
        return f"{self.avg_kills:.1f} / {self.avg_deaths:.1f} / {self.avg_assists:.1f}"


@dataclass(slots=True)
class DeadlockMatchEntry:
    match_id: int
    hero_id: int
    hero_name: str
    hero_icon_url: str = ""
    won: bool = False
    outcome_code: int = 0
    kills: int = 0
    deaths: int = 0
    assists: int = 0
    net_worth: int = 0
    last_hits: int = 0
    denies: int = 0
    duration_s: int = 0
    start_time: int = 0
    ranked_delta: int | None = None
    ranked_badge: int | None = None


@dataclass(slots=True)
class DeadlockPlayerStats:
    account_id: int
    steam_name: str
    avatar_url: str = ""
    badge: int = 0
    rank_tier: int = 0
    subrank: int = 0
    rank_name: str = "未定级"
    rank_color: str = "#94a3b8"
    rank_image_url: str = ""
    total_matches: int = 0
    total_wins: int = 0
    avg_kills: float = 0.0
    avg_deaths: float = 0.0
    avg_assists: float = 0.0
    avg_souls_per_min: float = 0.0
    avg_damage_per_min: float = 0.0
    matches_last_30d: int = 0
    top_heroes: list[DeadlockHeroStat] = field(default_factory=list)
    recent_matches: list[DeadlockMatchEntry] = field(default_factory=list)
    fetched_at: float = 0.0

    @property
    def display_rank(self) -> str:
        return format_badge_label(self.rank_tier, self.subrank, self.rank_name)

    @property
    def spoken_rank(self) -> str:
        name = format_badge_label(self.rank_tier, 0, self.rank_name)
        if self.rank_tier <= 0 or self.subrank <= 0:
            return name
        division = (
            _SPOKEN_DIVISIONS[self.subrank - 1]
            if self.subrank <= len(_SPOKEN_DIVISIONS)
            else str(self.subrank)
        )
        return f"{name}{division}"

    @property
    def win_rate(self) -> float:
        return _win_rate(self.total_wins, self.total_matches)

    @property
    def kda_ratio(self) -> float:
        if self.total_matches <= 0:
            return 0.0
        # The denominator floor is one death across all matches.
        return (self.avg_kills + self.avg_assists) / max(self.avg_deaths, 1 / self.total_matches)

    @property
    def recent_record_text(self) -> str:
        matches = self.recent_matches[:8]
        wins = sum(match.won for match in matches)
        losses = sum(not match.won and match.outcome_code == 2 for match in matches)
        return f"{wins}胜 {losses}负"


@dataclass(slots=True)
class DeadlockMetaHero:
    hero_id: int
    hero_name: str
    icon_url: str = ""
    matches: int = 0
    wins: int = 0
    losses: int = 0
    win_rate: float = 0.0
    pick_rate: float = 0.0
    avg_kda: float = 0.0
