"""Playback queue with sequential, loop-one, loop-all, and shuffle modes."""

from __future__ import annotations

import random

from oopz_mus.models import QueueMode, Track


class MusicQueue:
    """In-memory music queue state machine."""

    def __init__(
        self,
        *,
        max_size: int = 100,
        mode: QueueMode = QueueMode.SEQUENTIAL,
        rng: random.Random | None = None,
    ) -> None:
        self.max_size = max(1, int(max_size))
        self.mode = mode
        self._rng = rng or random.Random()
        self.current: Track | None = None
        self._upcoming: list[Track] = []

    @property
    def upcoming(self) -> list[Track]:
        return list(self._upcoming)

    def __len__(self) -> int:
        return len(self._upcoming)

    def enqueue(self, track: Track, *, play_next: bool = False) -> int:
        """Add track to upcoming queue and return its 1-based position.

        Raises ValueError if the queue has reached max_size.
        """
        if len(self._upcoming) >= self.max_size:
            raise ValueError(f"播放队列已满（上限 {self.max_size} 首）")
        if play_next:
            self._upcoming.insert(0, track)
            return 1
        self._upcoming.append(track)
        return len(self._upcoming)

    def advance(self, *, manual_skip: bool = False) -> Track | None:
        """Move to the next track according to the active QueueMode."""
        prev = self.current

        if self.mode == QueueMode.LOOP_ONE and not manual_skip and prev is not None:
            return prev

        if self.mode == QueueMode.LOOP_ALL and prev is not None:
            if len(self._upcoming) < self.max_size:
                self._upcoming.append(prev)

        if not self._upcoming:
            self.current = None
            return None

        if self.mode == QueueMode.SHUFFLE:
            idx = self._rng.randrange(len(self._upcoming))
            self.current = self._upcoming.pop(idx)
        else:
            self.current = self._upcoming.pop(0)
        return self.current

    def remove(self, index_1_based: int) -> Track | None:
        """Remove and return the 1-based item from upcoming queue, or None if out of range."""
        idx = index_1_based - 1
        if idx < 0 or idx >= len(self._upcoming):
            return None
        return self._upcoming.pop(idx)

    def clear_upcoming(self) -> int:
        count = len(self._upcoming)
        self._upcoming.clear()
        return count

    def reset(self) -> None:
        self.current = None
        self._upcoming.clear()
