"""Core domain models for Oopz Music Bot."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class QueueMode(str, Enum):
    """Playback queue progression mode."""

    SEQUENTIAL = "sequential"
    LOOP_ONE = "loop_one"
    LOOP_ALL = "loop_all"
    SHUFFLE = "shuffle"

    @classmethod
    def parse(cls, value: str) -> "QueueMode | None":
        norm = value.strip().lower()
        mapping = {
            "sequential": cls.SEQUENTIAL,
            "seq": cls.SEQUENTIAL,
            "order": cls.SEQUENTIAL,
            "normal": cls.SEQUENTIAL,
            "顺序": cls.SEQUENTIAL,
            "顺序播放": cls.SEQUENTIAL,
            "loop_one": cls.LOOP_ONE,
            "single": cls.LOOP_ONE,
            "one": cls.LOOP_ONE,
            "单曲": cls.LOOP_ONE,
            "单曲循环": cls.LOOP_ONE,
            "loop_all": cls.LOOP_ALL,
            "all": cls.LOOP_ALL,
            "loop": cls.LOOP_ALL,
            "list": cls.LOOP_ALL,
            "列表": cls.LOOP_ALL,
            "列表循环": cls.LOOP_ALL,
            "循环": cls.LOOP_ALL,
            "shuffle": cls.SHUFFLE,
            "random": cls.SHUFFLE,
            "随机": cls.SHUFFLE,
            "随机播放": cls.SHUFFLE,
        }
        return mapping.get(norm)

    @property
    def label(self) -> str:
        labels = {
            QueueMode.SEQUENTIAL: "顺序播放",
            QueueMode.LOOP_ONE: "单曲循环",
            QueueMode.LOOP_ALL: "列表循环",
            QueueMode.SHUFFLE: "随机播放",
        }
        return labels[self]


class CommandAction(str, Enum):
    """Unified command actions produced by both text and voice parsers."""

    PLAY = "play"
    PLAY_NEXT = "play_next"
    PLAYLIST = "playlist"
    SEARCH = "search"
    SELECT = "select"
    SKIP = "skip"
    PAUSE = "pause"
    RESUME = "resume"
    STOP = "stop"
    SEEK = "seek"
    SEEK_RELATIVE = "seek_relative"
    QUEUE = "queue"
    REMOVE = "remove"
    CLEAR = "clear"
    NOW_PLAYING = "now_playing"
    VOLUME_SET = "volume_set"
    VOLUME_UP = "volume_up"
    VOLUME_DOWN = "volume_down"
    MODE = "mode"
    JOIN = "join"
    LEAVE = "leave"
    VOICE_TOGGLE = "voice_toggle"
    HELP = "help"


@dataclass(slots=True)
class ParsedCommand:
    """Normalized command from text chat or voice ASR."""

    action: CommandAction
    query: str = ""
    int_arg: int | None = None
    bool_arg: bool | None = None
    mode_arg: QueueMode | None = None
    source: str = "text"  # "text" | "voice"
    raw_text: str = ""


@dataclass(slots=True)
class Track:
    """A playable audio track resolved from a music source."""

    source: str  # e.g. "bilibili"
    track_id: str  # e.g. "BV1xx411c7mD" or "BV1xx411c7mD_p2"
    title: str
    artist: str = ""
    duration: int = 0  # seconds
    webpage_url: str = ""
    cover_url: str = ""
    requester_id: str = ""
    requester_name: str = ""
    request_source: str = "text"  # "text" | "voice"
    local_path: Path | None = None
    mime_type: str = "audio/mp4"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def display_title(self) -> str:
        if self.artist and self.artist.lower() not in self.title.lower():
            return f"{self.title} - {self.artist}"
        return self.title

    @property
    def duration_text(self) -> str:
        if self.duration <= 0:
            return "--:--"
        minutes, seconds = divmod(int(self.duration), 60)
        hours, minutes = divmod(minutes, 60)
        if hours > 0:
            return f"{hours}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"


@dataclass(slots=True)
class SearchSession:
    """Pending search result list waiting for numeric selection (1..N)."""

    tracks: list[Track]
    created_at: float
    area: str
    channel: str
    user_id: str


@dataclass(slots=True)
class PlaybackSnapshot:
    """Snapshot of the current music player state."""

    state: str  # "idle" | "playing" | "paused" | "loading"
    current: Track | None
    upcoming: list[Track]
    mode: QueueMode
    volume: int
    current_time: float = 0.0
    voice_listening: bool = False
    area_id: str = ""
    voice_channel_id: str = ""
