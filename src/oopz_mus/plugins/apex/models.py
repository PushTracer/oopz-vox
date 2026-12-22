"""Domain models and Chinese localization helpers for Apex Legends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

RANK_CN: dict[str, str] = {
    "Unranked": "未定级",
    "Rookie": "菜鸟",
    "Bronze": "青铜",
    "Silver": "白银",
    "Gold": "黄金",
    "Platinum": "铂金",
    "Diamond": "钻石",
    "Master": "大师",
    "Apex Predator": "猎杀者",
}

RANK_THEME: dict[str, tuple[str, str]] = {
    # (primary_accent, secondary_glow)
    "Unranked": ("#9ca3af", "#4b5563"),
    "Rookie": ("#a3a3a3", "#525252"),
    "Bronze": ("#cd7f32", "#7c4716"),
    "Silver": ("#cbd5e1", "#64748b"),
    "Gold": ("#facc15", "#b45309"),
    "Platinum": ("#38bdf8", "#0369a1"),
    "Diamond": ("#60a5fa", "#1d4ed8"),
    "Master": ("#c084fc", "#7e22ce"),
    "Apex Predator": ("#ef4444", "#991b1b"),
}

MAP_CN: dict[str, str] = {
    "World's Edge": "世界尽头",
    "Worlds Edge": "世界尽头",
    "Olympus": "奥林匹斯",
    "Storm Point": "风暴点",
    "Broken Moon": "残月",
    "Kings Canyon": "诸王峡谷",
    "E-District": "电子区",
    "Habitat": "栖息地",
    "Skull Town": "骷髅镇",
    "Phase Runner": "相位穿梭器",
    "Overflow": "溢出",
    "Party Crasher": "派对破坏者",
    "Drop-Off": "空投区",
    "Encore": "返场",
    "Barometer": "气压计",
    "Caustic Treatment": "侵蚀处理厂",
    "Hammond Labs": "哈蒙德实验室",
    "Production Yard": "生产场",
    "Zeus Station": "宙斯站",
    "Core": "核心",
    "Fragment": "碎片",
    "Siphon": "虹吸管",
    "Estates": "庄园",
    "Wattson's Pylon": "沃特森电塔",
    "Monument": "纪念碑",
}

LEGEND_CN: dict[str, str] = {
    "Wraith": "恶灵",
    "Pathfinder": "探路者",
    "Octane": "动力小子",
    "Bloodhound": "寻血猎犬",
    "Lifeline": "命脉",
    "Gibraltar": "直布罗陀",
    "Bangalore": "班加罗尔",
    "Caustic": "侵蚀",
    "Mirage": "幻象",
    "Wattson": "沃特森",
    "Crypto": "密客",
    "Revenant": "亡灵",
    "Loba": "罗芭",
    "Rampart": "兰伯特",
    "Horizon": "地平线",
    "Fuse": "暴雷",
    "Valkyrie": "瓦尔基里",
    "Seer": "希尔",
    "Ash": "艾许",
    "Mad Maggie": "疯玛吉",
    "Newcastle": "纽卡斯尔",
    "Vantage": "万蒂奇",
    "Catalyst": "卡特莉丝",
    "Ballistic": "弹道",
    "Conduit": "导线管",
    "Alter": "变幻",
    "Sparrow": "麻雀",
    "Axle": "阿克塞尔",
}

TRACKER_NAME_CN: dict[str, str] = {
    "kills": "击杀数",
    "br kills": "大逃杀击杀",
    "career kills": "生涯总击杀",
    "special event kills": "活动击杀",
    "kills as kill leader": "击杀王击杀",
    "damage": "总伤害",
    "br damage": "大逃杀伤害",
    "wins": "胜场",
    "br wins": "大逃杀胜场",
    "wins with full squad": "满编吃鸡",
    "headshots": "爆头数",
    "games played": "场次",
    "revives": "拉起队友",
    "finishers": "处决数",
    "top 3": "前三次数",
    "top 5": "前五次数",
    "season": "赛季",
}

PLATFORM_ALIASES: dict[str, str] = {
    "pc": "PC",
    "origin": "PC",
    "ea": "PC",
    "steam": "PC",
    "ps": "PS4",
    "ps4": "PS4",
    "ps5": "PS4",
    "psn": "PS4",
    "xbox": "X1",
    "x1": "X1",
    "xb1": "X1",
    "switch": "SWITCH",
    "ns": "SWITCH",
}


def normalize_platform(value: str | None, *, default: str = "PC") -> str:
    if not value:
        return default
    return PLATFORM_ALIASES.get(value.strip().lower(), value.strip().upper())


def translate_rank(rank_name: str, rank_div: int = 0) -> str:
    cn = RANK_CN.get(rank_name, rank_name or "未定级")
    if rank_name in {"Master", "Apex Predator", "Unranked"} or rank_div <= 0:
        return cn
    roman = {1: "I", 2: "II", 3: "III", 4: "IV"}.get(rank_div, str(rank_div))
    return f"{cn} {roman}"


def translate_rank_spoken(rank_name: str, rank_div: int = 0) -> str:
    cn = RANK_CN.get(rank_name, rank_name or "未定级")
    if rank_name in {"Master", "Apex Predator", "Unranked"} or rank_div <= 0:
        return cn
    spoken_div = {1: "一", 2: "二", 3: "三", 4: "四"}.get(rank_div, str(rank_div))
    return f"{cn}{spoken_div}"


def translate_map(map_name: str) -> str:
    return MAP_CN.get(map_name, map_name or "未知地图")


def translate_legend(legend_name: str) -> str:
    return LEGEND_CN.get(legend_name, legend_name or "未知传奇")


def translate_tracker_name(name: str) -> str:
    key = (name or "").strip().lower()
    if key in TRACKER_NAME_CN:
        return TRACKER_NAME_CN[key]
    for k, cn in TRACKER_NAME_CN.items():
        if key.endswith(k):
            return cn
    return name or "数据"


def format_remaining_cn(seconds: int) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}小时{minutes}分"
    if minutes > 0:
        return f"{minutes}分{secs}秒"
    return f"{secs}秒"


@dataclass(slots=True)
class ApexBinding:
    oopz_uid: str
    ea_name: str
    platform: str = "PC"
    ea_uid: str = ""
    agora_pid: str = ""
    alias: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "oopz_uid": self.oopz_uid,
            "ea_name": self.ea_name,
            "platform": self.platform,
            "ea_uid": self.ea_uid,
            "agora_pid": self.agora_pid,
            "alias": self.alias,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ApexBinding":
        return cls(
            oopz_uid=str(data.get("oopz_uid") or ""),
            ea_name=str(data.get("ea_name") or ""),
            platform=normalize_platform(str(data.get("platform") or "PC")),
            ea_uid=str(data.get("ea_uid") or ""),
            agora_pid=str(data.get("agora_pid") or ""),
            alias=str(data.get("alias") or ""),
        )


@dataclass(slots=True)
class ApexTrackerStat:
    name: str
    value: str
    rank_top_percent: str = ""
    rank_pos: int = 0


@dataclass(slots=True)
class ApexBadge:
    name: str
    value: int = 0
    category: str = ""
    img_url: str = ""


@dataclass(slots=True)
class ApexLegendSummary:
    name: str
    icon_url: str = ""
    banner_url: str = ""
    trackers: list[ApexTrackerStat] = field(default_factory=list)
    primary_score: int = 0

    @property
    def display_name(self) -> str:
        return translate_legend(self.name)


@dataclass(slots=True)
class ApexPlayerStats:
    name: str
    uid: str
    platform: str
    level: int
    level_prestige: int = 0
    to_next_level_percent: int = 0
    rank_name: str = "Unranked"
    rank_div: int = 0
    rank_score: int = 0
    rank_img: str = ""
    rank_top_percent: float = 0.0
    rank_season: str = ""
    ladder_pos_platform: int = -1
    battlepass_level: int = 0
    is_online: bool = False
    is_in_game: bool = False
    current_state_text: str = "离线"
    selected_legend: str = ""
    selected_legend_banner: str = ""
    selected_legend_icon: str = ""
    selected_skin: str = ""
    selected_frame: str = ""
    selected_pose: str = ""
    selected_intro: str = ""
    selected_badges: list[str] = field(default_factory=list)
    equipped_badges: list[ApexBadge] = field(default_factory=list)
    trackers: list[ApexTrackerStat] = field(default_factory=list)
    career_kills: int = 0
    career_kills_top_percent: str = ""
    total_kills: int = 0
    total_damage: int = 0
    total_wins: int = 0
    top_legends: list[ApexLegendSummary] = field(default_factory=list)
    avatar_url: str = ""

    @property
    def effective_level(self) -> int:
        return self.level_prestige * 500 + self.level

    @property
    def display_rank(self) -> str:
        return translate_rank(self.rank_name, self.rank_div)

    @property
    def spoken_rank(self) -> str:
        return translate_rank_spoken(self.rank_name, self.rank_div)

    @property
    def display_legend(self) -> str:
        return translate_legend(self.selected_legend)

    @property
    def rank_colors(self) -> tuple[str, str]:
        return RANK_THEME.get(self.rank_name, ("#ef4444", "#991b1b"))


@dataclass(slots=True)
class ApexMapSlot:
    mode_label: str
    current_map: str
    next_map: str
    remaining_seconds: int
    asset_url: str = ""
    event_name: str = ""

    @property
    def current_map_cn(self) -> str:
        return translate_map(self.current_map)

    @property
    def next_map_cn(self) -> str:
        return translate_map(self.next_map)

    @property
    def remaining_text(self) -> str:
        return format_remaining_cn(self.remaining_seconds)


@dataclass(slots=True)
class ApexMapRotation:
    ranked: ApexMapSlot
    battle_royale: ApexMapSlot
    ltm: ApexMapSlot | None = None


@dataclass(slots=True)
class ApexPlatformPredator:
    platform: str
    platform_label: str
    val: int
    total_masters_and_preds: int
    found_rank: int = 750


@dataclass(slots=True)
class ApexPredatorInfo:
    platforms: list[ApexPlatformPredator] = field(default_factory=list)
