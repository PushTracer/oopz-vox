"""Unit tests for Bilibili helpers and AudioCache LRU eviction."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from oopz_mus.sources.bilibili import (
    clean_bilibili_title,
    compute_wbi_mixin_key,
    extract_direct_bilibili_ref,
    extract_favorite_id,
    guess_audio_mime,
    has_explicit_page_param,
    parse_bilibili_duration,
    parse_favlist_medias,
    parse_view_data_to_playlist,
    sign_wbi_params,
)
from oopz_mus.sources.cache import AudioCache


class TestBilibiliHelpers(unittest.TestCase):
    def test_clean_title(self) -> None:
        raw = '周杰伦 <em class="keyword">晴天</em> &amp; Live'
        self.assertEqual(clean_bilibili_title(raw), "周杰伦 晴天 & Live")

    def test_parse_duration(self) -> None:
        self.assertEqual(parse_bilibili_duration("4:32"), 272)
        self.assertEqual(parse_bilibili_duration("1:02:05"), 3725)
        self.assertEqual(parse_bilibili_duration(180), 180)
        self.assertEqual(parse_bilibili_duration("invalid"), 0)

    def test_extract_direct_ref(self) -> None:
        url, ref, p = extract_direct_bilibili_ref("https://www.bilibili.com/video/BV1xx411c7mD?p=3")
        self.assertEqual(ref, "BV1xx411c7mD")
        self.assertEqual(p, 3)
        self.assertIn("BV1xx411c7mD", url or "")

        url2, ref2, p2 = extract_direct_bilibili_ref("BV1xx411c7mD")
        self.assertEqual(url2, "https://www.bilibili.com/video/BV1xx411c7mD")
        self.assertEqual(ref2, "BV1xx411c7mD")
        self.assertEqual(p2, 1)

        url3, ref3, _ = extract_direct_bilibili_ref("周杰伦 晴天")
        self.assertIsNone(url3)
        self.assertIsNone(ref3)

    def test_wbi_signing(self) -> None:
        img = "7cd084941338484aae1ad9425b84077c"
        sub = "4932caff0ff746eab6f01bf08b70ac45"
        mixin = compute_wbi_mixin_key(img, sub)
        self.assertEqual(len(mixin), 32)
        signed = sign_wbi_params({"keyword": "晴天!", "page": 1}, mixin, wts=1700000000)
        self.assertEqual(signed["keyword"], "晴天")
        self.assertEqual(signed["wts"], "1700000000")
        self.assertEqual(len(signed["w_rid"]), 32)

    def test_guess_audio_mime(self) -> None:
        self.assertEqual(guess_audio_mime(Path("song.m4a")), "audio/mp4")
        self.assertEqual(guess_audio_mime(Path("song.mp3")), "audio/mpeg")
        self.assertEqual(guess_audio_mime(Path("song.opus")), "audio/ogg")

    def test_favorite_id_and_page_param_extraction(self) -> None:
        self.assertEqual(
            extract_favorite_id("https://space.bilibili.com/100/favlist?fid=987654321&ftype=create"),
            "987654321",
        )
        self.assertEqual(
            extract_favorite_id("https://www.bilibili.com/medialist/detail/ml123456"),
            "123456",
        )
        self.assertEqual(extract_favorite_id("ml555666"), "555666")
        self.assertIsNone(extract_favorite_id("https://www.bilibili.com/video/BV1yKE9zXEZS/"))

        self.assertTrue(has_explicit_page_param("https://www.bilibili.com/video/BV1xx411c7mD?p=2"))
        self.assertFalse(has_explicit_page_param("https://www.bilibili.com/video/BV1yKE9zXEZS/?vd_source=abc"))

    def test_parse_multipart_and_season_and_favlist(self) -> None:
        # 1. Multi-P video
        multipart_data = {
            "bvid": "BV1multi0001",
            "title": "Taylor Swift 合集",
            "owner": {"name": "雨天电台"},
            "pic": "//i0.hdslb.com/cover.jpg",
            "pages": [
                {"page": 1, "part": "Lover", "duration": 220},
                {"page": 2, "part": "Cardigan", "duration": 240},
                {"page": 3, "part": "August", "duration": 260},
            ],
        }
        title, tracks = parse_view_data_to_playlist(multipart_data, max_items=10)
        self.assertEqual(title, "Taylor Swift 合集")
        self.assertEqual(len(tracks), 3)
        self.assertEqual(tracks[0].track_id, "BV1multi0001")
        self.assertEqual(tracks[1].track_id, "BV1multi0001_p2")
        self.assertIn("?p=2", tracks[1].webpage_url)
        self.assertTrue(tracks[0].cover_url.startswith("https://"))

        # 2. UGC Season (合集)
        season_data = {
            "bvid": "BV1ep0000001",
            "title": "第一首",
            "owner": {"name": "UP"},
            "pages": [{"page": 1, "part": "P1", "duration": 200}],
            "ugc_season": {
                "title": "深夜学习歌单",
                "sections": [
                    {
                        "episodes": [
                            {"bvid": "BV1ep0000001", "title": "Song A", "arc": {"duration": 210}},
                            {"bvid": "BV1ep0000002", "title": "Song B", "arc": {"duration": 190}},
                        ]
                    }
                ],
            },
        }
        s_title, s_tracks = parse_view_data_to_playlist(season_data, include_season=True)
        self.assertEqual(s_title, "深夜学习歌单")
        self.assertEqual([t.track_id for t in s_tracks], ["BV1ep0000001", "BV1ep0000002"])

        # When include_season=False, returns single video only
        _, single_only = parse_view_data_to_playlist(season_data, include_season=False)
        self.assertEqual(len(single_only), 1)

        # 3. Favlist medias (filters deleted videos)
        medias = [
            {"bvid": "BV1ok0000001", "title": "晴天", "upper": {"name": "Jay"}, "duration": 269, "attr": 0},
            {"bvid": "BV1del000001", "title": "已失效视频", "upper": {"name": ""}, "duration": 0, "attr": 9},
            {"bvid": "BV1ok0000002", "title": "稻香", "upper": {"name": "Jay"}, "duration": 223, "attr": 0},
        ]
        fav_tracks = parse_favlist_medias(medias)
        self.assertEqual([t.track_id for t in fav_tracks], ["BV1ok0000001", "BV1ok0000002"])


class TestAudioCache(unittest.TestCase):
    def test_find_and_lru_eviction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = AudioCache(tmp, max_size_mb=1)
            f1 = Path(tmp) / "bilibili_BV1.m4a"
            f2 = Path(tmp) / "bilibili_BV2.m4a"
            f1.write_bytes(b"a" * (700 * 1024))
            f2.write_bytes(b"b" * (700 * 1024))
            os.utime(f1, (1000, 1000))
            os.utime(f2, (2000, 2000))

            self.assertEqual(cache.find("bilibili_BV1"), f1)
            # Touching f1 made it newer than f2, so f2 should be evicted
            removed = cache.evict_if_needed()
            self.assertEqual(removed, 1)
            self.assertTrue(f1.exists())
            self.assertFalse(f2.exists())


if __name__ == "__main__":
    unittest.main()
