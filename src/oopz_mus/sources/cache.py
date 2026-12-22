"""Disk LRU audio cache manager."""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9._-]+")


class AudioCache:
    """Manages cached audio files on disk with size-based LRU eviction."""

    def __init__(self, cache_dir: str | Path, *, max_size_mb: int = 500) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_size_bytes = max(1, int(max_size_mb)) * 1024 * 1024
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def sanitize_key(key: str) -> str:
        cleaned = _SAFE_KEY_RE.sub("_", key.strip())
        return cleaned.strip("._") or "track"

    def find(self, key: str) -> Path | None:
        """Return existing cached audio file for key and refresh its mtime (LRU touch)."""
        safe = self.sanitize_key(key)
        for candidate in sorted(self.cache_dir.glob(f"{safe}.*")):
            if candidate.is_file() and candidate.suffix not in {".part", ".ytdl", ".tmp"}:
                if candidate.stat().st_size > 0:
                    self._touch(candidate)
                    return candidate
        return None

    def output_template(self, key: str) -> str:
        """Return a yt-dlp output template path inside cache_dir."""
        safe = self.sanitize_key(key)
        return str(self.cache_dir / f"{safe}.%(ext)s")

    def evict_if_needed(self, *, keep: Path | None = None) -> int:
        """Evict least-recently-used files until total cache size <= max_size_bytes."""
        files: list[tuple[float, int, Path]] = []
        total = 0
        for p in self.cache_dir.iterdir():
            if not p.is_file():
                continue
            if p.suffix in {".part", ".ytdl", ".tmp"}:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            total += st.st_size
            files.append((st.st_mtime, st.st_size, p))

        if total <= self.max_size_bytes:
            return 0

        # Oldest mtime first
        files.sort(key=lambda item: item[0])
        removed = 0
        keep_resolved = keep.resolve() if keep else None

        for _, size, path in files:
            if total <= self.max_size_bytes:
                break
            if keep_resolved and path.resolve() == keep_resolved:
                continue
            try:
                path.unlink()
                total -= size
                removed += 1
            except OSError:
                logger.debug("Failed to evict cached file %s", path, exc_info=True)

        if removed:
            logger.info("Evicted %d cached audio file(s) to stay under %d MB", removed, self.max_size_bytes // (1024 * 1024))
        return removed

    @staticmethod
    def _touch(path: Path) -> None:
        try:
            now = time.time()
            os.utime(path, (now, now))
        except OSError:
            pass
