"""Abstract music source interface (extensible to Netease, QQ, local files, etc.)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from oopz_mus.models import Track


class MusicSource(ABC):
    """Base interface for all music search and audio resolution backends."""

    name: str = "base"

    @abstractmethod
    async def search(self, query: str, *, limit: int = 5) -> list[Track]:
        """Search tracks by keyword or direct URL/ID."""

    @abstractmethod
    async def resolve_first(self, query: str) -> Track | None:
        """Resolve a query/URL into the best matching Track."""

    async def resolve_playlist(
        self,
        query: str,
        *,
        max_items: int | None = None,
        include_season: bool = True,
    ) -> tuple[str, list[Track]]:
        """Resolve a playlist / multi-part / collection URL into (title, tracks)."""
        first = await self.resolve_first(query)
        if first is None:
            return "", []
        return first.title, [first]

    @abstractmethod
    async def ensure_downloaded(self, track: Track) -> Track:
        """Download or locate cached audio file and populate track.local_path & mime_type."""

    async def close(self) -> None:
        """Release any open HTTP sessions or resources."""
