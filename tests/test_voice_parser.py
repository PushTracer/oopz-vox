"""Unit tests for voice ASR command parser."""

from __future__ import annotations

import unittest

from oopz_mus.models import CommandAction, QueueMode
from oopz_mus.parser.voice_parser import (
    VoiceCommandParser,
    clean_asr_text,
    parse_chinese_number,
)


class TestVoiceParser(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = VoiceCommandParser(
            wake_words=("小欧", "小偶", "小o", "机器人"),
            require_wake_word=True,
            allow_direct_request_prefix=True,
        )

    def test_clean_sensevoice_tags(self) -> None:
        raw = "<|zh|><|NEUTRAL|><|Speech|><|withitn|>小欧，播放晴天！"
        self.assertEqual(clean_asr_text(raw), "小欧 播放晴天")

    def test_chinese_numerals(self) -> None:
        self.assertEqual(parse_chinese_number("50"), 50)
        self.assertEqual(parse_chinese_number("五十"), 50)
        self.assertEqual(parse_chinese_number("三十五"), 35)
        self.assertEqual(parse_chinese_number("十"), 10)
        self.assertEqual(parse_chinese_number("十五"), 15)
        self.assertEqual(parse_chinese_number("一百"), 100)
        self.assertEqual(parse_chinese_number("零"), 0)

    def test_wake_word_play_and_homophone(self) -> None:
        cmd = self.parser.parse("<|zh|><|NEUTRAL|>小欧，帮我播放周杰伦的晴天吧")
        assert cmd is not None
        self.assertEqual(cmd.action, CommandAction.PLAY)
        self.assertEqual(cmd.query, "周杰伦的晴天")

        cmd2 = self.parser.parse("小偶放一首 Mojito 谢谢")
        assert cmd2 is not None
        self.assertEqual(cmd2.action, CommandAction.PLAY)
        self.assertEqual(cmd2.query, "Mojito")

    def test_direct_request_prefix_without_wake_word(self) -> None:
        cmd = self.parser.parse("点歌 稻香")
        assert cmd is not None
        self.assertEqual(cmd.action, CommandAction.PLAY)
        self.assertEqual(cmd.query, "稻香")

        strict = VoiceCommandParser(
            wake_words=("小欧",),
            require_wake_word=True,
            allow_direct_request_prefix=False,
        )
        self.assertIsNone(strict.parse("点歌 稻香"))

    def test_play_next_vs_skip(self) -> None:
        pn = self.parser.parse("小欧 下一首放孤勇者")
        assert pn is not None
        self.assertEqual(pn.action, CommandAction.PLAY_NEXT)
        self.assertEqual(pn.query, "孤勇者")

        sk = self.parser.parse("小欧 下一首")
        assert sk is not None
        self.assertEqual(sk.action, CommandAction.SKIP)

    def test_voice_controls(self) -> None:
        cases = [
            ("小欧 切歌", CommandAction.SKIP, None, None),
            ("小欧 暂停一下", CommandAction.PAUSE, None, None),
            ("小欧 继续播放", CommandAction.RESUME, None, None),
            ("小欧 停止播放", CommandAction.STOP, None, None),
            ("小欧 大声一点", CommandAction.VOLUME_UP, None, None),
            ("小欧 小声点", CommandAction.VOLUME_DOWN, None, None),
            ("小欧 音量调到五十", CommandAction.VOLUME_SET, 50, None),
            ("小欧 音量80", CommandAction.VOLUME_SET, 80, None),
            ("小欧 单曲循环", CommandAction.MODE, None, QueueMode.LOOP_ONE),
            ("小欧 随机播放", CommandAction.MODE, None, QueueMode.SHUFFLE),
            ("小欧 快进三十秒", CommandAction.SEEK_RELATIVE, 30, None),
            ("小欧 后退十秒", CommandAction.SEEK_RELATIVE, -10, None),
            ("小欧 跳到两分三十秒", CommandAction.SEEK, 150, None),
            ("小欧 退房", CommandAction.LEAVE, None, None),
        ]
        for text, action, int_arg, mode_arg in cases:
            cmd = self.parser.parse(text)
            assert cmd is not None, f"Expected command for {text!r}"
            self.assertEqual(cmd.action, action, f"Wrong action for {text!r}")
            if int_arg is not None:
                self.assertEqual(cmd.int_arg, int_arg)
            if mode_arg is not None:
                self.assertEqual(cmd.mode_arg, mode_arg)

    def test_casual_gaming_chat_ignored(self) -> None:
        for chatter in [
            "对面中单不见了 快撤退",
            "等一下我先买个装备",
            "这首歌挺好听的",
            "切歌吧",  # No wake word
            "暂停一下我去拿外卖",  # No wake word
        ]:
            self.assertIsNone(self.parser.parse(chatter), f"False positive on {chatter!r}")


if __name__ == "__main__":
    unittest.main()
