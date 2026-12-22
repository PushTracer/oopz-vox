"""Unit tests for MusicQueue."""

from __future__ import annotations

import random
import unittest

from oopz_mus.models import QueueMode, Track
from oopz_mus.player.queue import MusicQueue


def _t(idx: int) -> Track:
    return Track(source="bilibili", track_id=f"BV000000000{idx}", title=f"Song {idx}")


class TestMusicQueue(unittest.TestCase):
    def test_sequential_and_play_next(self) -> None:
        q = MusicQueue(max_size=10, mode=QueueMode.SEQUENTIAL)
        self.assertEqual(q.enqueue(_t(1)), 1)
        self.assertEqual(q.enqueue(_t(2)), 2)
        self.assertEqual(q.enqueue(_t(3), play_next=True), 1)

        self.assertEqual(q.advance().title, "Song 3")
        self.assertEqual(q.advance().title, "Song 1")
        self.assertEqual(q.advance().title, "Song 2")
        self.assertIsNone(q.advance())

    def test_loop_one_auto_vs_manual_skip(self) -> None:
        q = MusicQueue(mode=QueueMode.LOOP_ONE)
        q.enqueue(_t(1))
        q.enqueue(_t(2))
        self.assertEqual(q.advance().title, "Song 1")
        # Natural end replays current
        self.assertEqual(q.advance(manual_skip=False).title, "Song 1")
        # Manual skip moves forward
        self.assertEqual(q.advance(manual_skip=True).title, "Song 2")

    def test_loop_all(self) -> None:
        q = MusicQueue(mode=QueueMode.LOOP_ALL)
        q.enqueue(_t(1))
        q.enqueue(_t(2))
        self.assertEqual(q.advance().title, "Song 1")
        self.assertEqual(q.advance().title, "Song 2")
        self.assertEqual(q.advance().title, "Song 1")

    def test_shuffle_deterministic_rng(self) -> None:
        q = MusicQueue(mode=QueueMode.SHUFFLE, rng=random.Random(42))
        for i in range(1, 6):
            q.enqueue(_t(i))
        seen = []
        while True:
            nxt = q.advance()
            if nxt is None:
                break
            seen.append(nxt.title)
        self.assertEqual(sorted(seen), [f"Song {i}" for i in range(1, 6)])

    def test_remove_clear_and_max_size(self) -> None:
        q = MusicQueue(max_size=2)
        q.enqueue(_t(1))
        q.enqueue(_t(2))
        with self.assertRaises(ValueError):
            q.enqueue(_t(3))

        removed = q.remove(1)
        assert removed is not None
        self.assertEqual(removed.title, "Song 1")
        self.assertIsNone(q.remove(5))
        self.assertEqual(q.clear_upcoming(), 1)
        self.assertEqual(len(q), 0)


if __name__ == "__main__":
    unittest.main()
