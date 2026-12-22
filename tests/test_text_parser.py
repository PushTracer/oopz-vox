"""Unit tests for text chat command parser."""

from __future__ import annotations

import unittest

from oopz_mus.models import CommandAction, QueueMode
from oopz_mus.parser.text_parser import parse_text_command


class TestTextParser(unittest.TestCase):
    def test_slash_play_and_aliases(self) -> None:
        cmd = parse_text_command("/play 周杰伦 晴天")
        assert cmd is not None
        self.assertEqual(cmd.action, CommandAction.PLAY)
        self.assertEqual(cmd.query, "周杰伦 晴天")

        cmd2 = parse_text_command("!p BV1xx411c7mD")
        assert cmd2 is not None
        self.assertEqual(cmd2.action, CommandAction.PLAY)
        self.assertEqual(cmd2.query, "BV1xx411c7mD")

        cmd3 = parse_text_command("点歌 稻香")
        assert cmd3 is not None
        self.assertEqual(cmd3.action, CommandAction.PLAY)
        self.assertEqual(cmd3.query, "稻香")

    def test_play_next_and_search(self) -> None:
        cmd = parse_text_command("/playnext 孤勇者")
        assert cmd is not None
        self.assertEqual(cmd.action, CommandAction.PLAY_NEXT)
        self.assertEqual(cmd.query, "孤勇者")

        cmd2 = parse_text_command("插播 夜曲")
        assert cmd2 is not None
        self.assertEqual(cmd2.action, CommandAction.PLAY_NEXT)
        self.assertEqual(cmd2.query, "夜曲")

        cmd3 = parse_text_command("/search 青花瓷")
        assert cmd3 is not None
        self.assertEqual(cmd3.action, CommandAction.SEARCH)
        self.assertEqual(cmd3.query, "青花瓷")

    def test_playlist_and_seek_commands(self) -> None:
        pl = parse_text_command("/playlist https://space.bilibili.com/123/favlist?fid=456789")
        assert pl is not None
        self.assertEqual(pl.action, CommandAction.PLAYLIST)
        self.assertIn("456789", pl.query)

        pl_cn = parse_text_command("播放歌单 BV1yKE9zXEZS")
        assert pl_cn is not None
        self.assertEqual(pl_cn.action, CommandAction.PLAYLIST)
        self.assertEqual(pl_cn.query, "BV1yKE9zXEZS")

        sk1 = parse_text_command("/seek 15:30")
        assert sk1 is not None
        self.assertEqual(sk1.action, CommandAction.SEEK)
        self.assertEqual(sk1.int_arg, 930)

        sk2 = parse_text_command("空降 1:02:05")
        assert sk2 is not None
        self.assertEqual(sk2.action, CommandAction.SEEK)
        self.assertEqual(sk2.int_arg, 3725)

        sk_rel = parse_text_command("/seek +30")
        assert sk_rel is not None
        self.assertEqual(sk_rel.action, CommandAction.SEEK_RELATIVE)
        self.assertEqual(sk_rel.int_arg, 30)

        sk_back = parse_text_command("后退 20")
        assert sk_back is not None
        self.assertEqual(sk_back.action, CommandAction.SEEK_RELATIVE)
        self.assertEqual(sk_back.int_arg, -20)

    def test_numeric_selection_only_when_active_search(self) -> None:
        self.assertIsNone(parse_text_command("3", has_active_search=False))
        cmd = parse_text_command("3", has_active_search=True)
        assert cmd is not None
        self.assertEqual(cmd.action, CommandAction.SELECT)
        self.assertEqual(cmd.int_arg, 3)

        cmd2 = parse_text_command("选2", has_active_search=True)
        assert cmd2 is not None
        self.assertEqual(cmd2.action, CommandAction.SELECT)
        self.assertEqual(cmd2.int_arg, 2)

    def test_playback_controls(self) -> None:
        for text, expected in [
            ("/skip", CommandAction.SKIP),
            ("切歌", CommandAction.SKIP),
            ("下一首", CommandAction.SKIP),
            ("/pause", CommandAction.PAUSE),
            ("暂停", CommandAction.PAUSE),
            ("/resume", CommandAction.RESUME),
            ("继续", CommandAction.RESUME),
            ("/stop", CommandAction.STOP),
            ("停止", CommandAction.STOP),
            ("/list", CommandAction.QUEUE),
            ("歌单", CommandAction.QUEUE),
            ("/np", CommandAction.NOW_PLAYING),
            ("清空", CommandAction.CLEAR),
            ("/join", CommandAction.JOIN),
            ("退房", CommandAction.LEAVE),
            ("/help", CommandAction.HELP),
        ]:
            cmd = parse_text_command(text)
            assert cmd is not None, f"Failed for {text!r}"
            self.assertEqual(cmd.action, expected)

    def test_volume_and_mode_and_voice_toggle(self) -> None:
        v = parse_text_command("/vol 80")
        assert v is not None
        self.assertEqual(v.action, CommandAction.VOLUME_SET)
        self.assertEqual(v.int_arg, 80)

        v_clamp = parse_text_command("音量 150")
        assert v_clamp is not None
        self.assertEqual(v_clamp.int_arg, 100)

        v_up = parse_text_command("大声点")
        assert v_up is not None
        self.assertEqual(v_up.action, CommandAction.VOLUME_UP)

        m = parse_text_command("/mode 单曲循环")
        assert m is not None
        self.assertEqual(m.action, CommandAction.MODE)
        self.assertEqual(m.mode_arg, QueueMode.LOOP_ONE)

        vt_on = parse_text_command("/voice on")
        assert vt_on is not None
        self.assertEqual(vt_on.action, CommandAction.VOICE_TOGGLE)
        self.assertIs(vt_on.bool_arg, True)

        vt_off = parse_text_command("语音点歌 关")
        assert vt_off is not None
        self.assertEqual(vt_off.action, CommandAction.VOICE_TOGGLE)
        self.assertIs(vt_off.bool_arg, False)

    def test_non_commands_ignored(self) -> None:
        self.assertIsNone(parse_text_command("大家好，今天玩什么"))
        self.assertIsNone(parse_text_command("   "))
        self.assertIsNone(parse_text_command("/unknown_cmd 123"))


if __name__ == "__main__":
    unittest.main()
