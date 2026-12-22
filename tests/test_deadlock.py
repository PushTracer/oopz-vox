"""Unit & async tests for Deadlock (死锁) plugin, parsers, binding store, renderer, and AI actions."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from typing import Any

from oopz_mus.config import AppConfig
from oopz_mus.core.plugin import BotActionContext, TextMessageContext, VoiceTranscriptContext
from oopz_mus.plugins.deadlock.client import (
    parse_hero_meta_payload,
    parse_heroes_assets,
    parse_player_stats_payload,
    parse_ranks_assets,
)
from oopz_mus.plugins.deadlock.models import (
    STEAM64_OFFSET,
    DeadlockBinding,
    DeadlockHeroStat,
    DeadlockMatchEntry,
    DeadlockMetaHero,
    DeadlockPlayerStats,
    format_badge_label,
    format_duration_mmss,
    parse_steam_account_id,
)
from oopz_mus.plugins.deadlock.plugin import DeadlockPlugin
from oopz_mus.plugins.deadlock.renderer import (
    ensure_default_templates,
    render_meta_card_html,
    render_player_card_html,
)
from oopz_mus.plugins.deadlock.store import DeadlockBindingStore


_SAMPLE_HEROES_RAW = [
    {
        "id": 1,
        "class_name": "hero_inferno",
        "name": "炽焱",
        "images": {
            "icon_hero_card": "https://assets-bucket.deadlock-api.com/assets-api-res/images/heroes/inferno_card.png",
            "icon_image_small": "https://assets-bucket.deadlock-api.com/assets-api-res/images/heroes/inferno_sm.png",
        },
    },
    {
        "id": 2,
        "class_name": "hero_gigawatt",
        "name": "柒",
        "images": {
            "icon_hero_card": "https://assets-bucket.deadlock-api.com/assets-api-res/images/heroes/gigawatt_card.png",
            "icon_image_small": "https://assets-bucket.deadlock-api.com/assets-api-res/images/heroes/gigawatt_sm.png",
        },
    },
]

_SAMPLE_RANKS_RAW = [
    {"tier": 0, "name": "无名", "color": "#333333", "images": {"large": "https://example.com/r0.png"}},
    {"tier": 9, "name": "幻影", "color": "#8b5cf6", "images": {"large": "https://example.com/r9.png"}},
]

_SAMPLE_PROFILE_RAW = {
    "account_id": 123456789,
    "personaname": "DemoDL",
    "avatarfull": "https://example.com/avatar.jpg",
    "matches_played_last_30d": 28,
}

_SAMPLE_RANK_RAW = {"badge": 93, "rank": 9, "subrank": 3}

_SAMPLE_HERO_STATS_RAW = [
    {
        "account_id": 123456789,
        "hero_id": 1,
        "matches_played": 20,
        "wins": 13,
        "kills": 180,
        "deaths": 80,
        "assists": 220,
        "networth_per_min": 1150.5,
        "damage_per_min": 1420.0,
        "accuracy": 0.42,
        "crit_shot_rate": 0.14,
        "time_played": 42000,
        "last_played": 1764800000,
    },
    {
        "account_id": 123456789,
        "hero_id": 2,
        "matches_played": 10,
        "wins": 5,
        "kills": 60,
        "deaths": 50,
        "assists": 120,
        "networth_per_min": 1020.0,
        "damage_per_min": 1200.0,
        "accuracy": 0.35,
        "crit_shot_rate": 0.10,
        "time_played": 20000,
        "last_played": 1764700000,
    },
]

_SAMPLE_MATCH_HISTORY_RAW = [
    {
        "account_id": 123456789,
        "match_id": 90001,
        "hero_id": 1,
        "hero_level": 24,
        "start_time": 1764800000,
        "game_mode": 1,
        "match_mode": 1,
        "player_team": 0,
        "player_kills": 11,
        "player_deaths": 3,
        "player_assists": 14,
        "denies": 9,
        "net_worth": 42500,
        "last_hits": 160,
        "match_duration_s": 2105,
        "match_result": 0,
        "player_match_outcome": 1,
        "ranked_delta": 26,
        "ranked_display_badge": 93,
    },
    {
        "account_id": 123456789,
        "match_id": 90000,
        "hero_id": 2,
        "hero_level": 20,
        "start_time": 1764790000,
        "game_mode": 1,
        "match_mode": 1,
        "player_team": 1,
        "player_kills": 4,
        "player_deaths": 7,
        "player_assists": 9,
        "denies": 3,
        "net_worth": 31000,
        "last_hits": 112,
        "match_duration_s": 1850,
        "match_result": 0,
        "player_match_outcome": 2,
        "ranked_delta": -21,
        "ranked_display_badge": 92,
    },
]


class _FakeDeadlockClient:
    def __init__(self, stats: DeadlockPlayerStats, meta: list[DeadlockMetaHero]) -> None:
        self._stats = stats
        self._meta = meta
        self.closed = False

    async def close(self) -> None:
        self.closed = True

    async def search_steam_players(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        return [
            {
                "account_id": self._stats.account_id,
                "personaname": self._stats.steam_name,
                "matches_played_last_30d": self._stats.matches_last_30d,
            }
        ]

    async def resolve_account(self, query: str) -> tuple[int, str, str]:
        return self._stats.account_id, self._stats.steam_name, self._stats.avatar_url

    async def fetch_player_stats(
        self,
        account_id: int,
        *,
        steam_name_hint: str = "",
        force: bool = False,
    ) -> DeadlockPlayerStats:
        return self._stats

    async def fetch_hero_meta(self, *, limit: int = 12, force: bool = False) -> list[DeadlockMetaHero]:
        return self._meta[:limit]


class _FakeRuntime:
    def __init__(self) -> None:
        self.bot_uid = "bot_uid"
        self.is_in_voice = True
        self.sent_images: list[Path] = []
        self.announcements: list[str] = []
        self.spoken_texts: list[str] = []

    async def resolve_user_pid(self, oopz_uid: str) -> str | None:
        return "100001001" if oopz_uid == "oopz_u1" else None

    async def resolve_speaker_oopz_uid(self, agora_uid: str) -> str | None:
        return "oopz_u1" if agora_uid == "100001001" else None

    async def render_html_to_png(
        self,
        html_content: str,
        output_path: Path,
        *,
        width: int = 1040,
        selector: str = "#card",
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        return output_path

    async def send_image(
        self,
        image_path: Path,
        *,
        caption: str = "",
        area: str = "",
        channel: str = "",
        reference_message_id: str = "",
    ) -> bool:
        self.sent_images.append(image_path)
        return True

    async def send_announcement(self, text: str) -> None:
        self.announcements.append(text)

    async def speak_text(
        self,
        text: str,
        *,
        volume: int = 85,
        duck_music: bool = True,
        duck_ratio: float = 0.25,
    ) -> bool:
        self.spoken_texts.append(text)
        return True


class TestDeadlockModelsAndRenderer(unittest.TestCase):
    def test_steam_id_parsing_and_formatting(self) -> None:
        self.assertEqual(parse_steam_account_id("123456789"), 123456789)
        self.assertEqual(parse_steam_account_id("[U:1:123456789]"), 123456789)
        self.assertEqual(parse_steam_account_id(str(STEAM64_OFFSET + 123456789)), 123456789)
        self.assertEqual(
            parse_steam_account_id(f"https://steamcommunity.com/profiles/{STEAM64_OFFSET + 123456789}/"),
            123456789,
        )
        self.assertEqual(parse_steam_account_id("steam:123456789"), 123456789)
        self.assertIsNone(parse_steam_account_id("DemoDL"))
        self.assertIsNone(parse_steam_account_id("0"))

        self.assertEqual(format_duration_mmss(2105), "35:05")
        self.assertEqual(format_badge_label(9, 3, "幻影"), "幻影 III")
        self.assertEqual(format_badge_label(0, 0, ""), "未定级")

    def test_payload_parsers_and_html_hot_reload(self) -> None:
        heroes = parse_heroes_assets(_SAMPLE_HEROES_RAW)
        ranks = parse_ranks_assets(_SAMPLE_RANKS_RAW)
        self.assertEqual(heroes[1].name, "炽焱")
        self.assertEqual(ranks[9].name, "幻影")

        stats = parse_player_stats_payload(
            123456789,
            profile_raw=_SAMPLE_PROFILE_RAW,
            rank_raw=_SAMPLE_RANK_RAW,
            hero_stats_raw=_SAMPLE_HERO_STATS_RAW,
            match_history_raw=_SAMPLE_MATCH_HISTORY_RAW,
            heroes=heroes,
            ranks=ranks,
        )
        self.assertEqual(stats.steam_name, "DemoDL")
        self.assertEqual(stats.display_rank, "幻影 III")
        self.assertEqual(stats.total_matches, 30)
        self.assertEqual(stats.total_wins, 18)
        self.assertAlmostEqual(stats.win_rate, 60.0)
        self.assertEqual(stats.top_heroes[0].hero_name, "炽焱")
        self.assertEqual(len(stats.recent_matches), 2)
        self.assertTrue(stats.recent_matches[0].won)
        self.assertFalse(stats.recent_matches[1].won)
        self.assertIn("/v1/assets/ranks/9/3/image", stats.rank_image_url)

        meta = parse_hero_meta_payload(
            [
                {
                    "hero_id": 1,
                    "wins": 5600,
                    "losses": 4400,
                    "matches": 10000,
                    "total_kills": 80000,
                    "total_deaths": 40000,
                    "total_assists": 100000,
                },
                {
                    "hero_id": 2,
                    "wins": 4900,
                    "losses": 5100,
                    "matches": 10000,
                    "total_kills": 70000,
                    "total_deaths": 50000,
                    "total_assists": 90000,
                },
            ],
            heroes,
            limit=10,
        )
        self.assertEqual(len(meta), 2)
        self.assertEqual(meta[0].hero_name, "炽焱")
        self.assertAlmostEqual(meta[0].win_rate, 56.0)

        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = ensure_default_templates(tmp)
            self.assertTrue((tpl_dir / "player_card.html").is_file())
            self.assertTrue((tpl_dir / "meta_card.html").is_file())

            html_player = render_player_card_html(stats, alias="队长", templates_dir=tpl_dir)
            self.assertIn('id="card"', html_player)
            self.assertIn("DemoDL", html_player)
            self.assertIn("幻影 III", html_player)
            self.assertIn("炽焱", html_player)

            html_meta = render_meta_card_html(meta, templates_dir=tpl_dir)
            self.assertIn('id="card"', html_meta)
            self.assertIn("炽焱", html_meta)

            # Hot-reload verification
            (tpl_dir / "meta_card.html").write_text('<div id="card">CUSTOM_DL {{hero_rows_html}}</div>', encoding="utf-8")
            html_custom = render_meta_card_html(meta, templates_dir=tpl_dir)
            self.assertIn("CUSTOM_DL", html_custom)
            self.assertIn("炽焱", html_custom)

    def test_binding_store_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "deadlock_bindings.json"
            s1 = DeadlockBindingStore(path)
            s1.bind(DeadlockBinding(oopz_uid="u1", account_id=123456789, steam_name="DemoDL", agora_pid="100001001", alias="队长"))

            s2 = DeadlockBindingStore(path)
            self.assertEqual(s2.get_by_oopz_uid("u1").account_id, 123456789)  # type: ignore[union-attr]
            self.assertEqual(s2.get_by_agora_pid("100001001").steam_name, "DemoDL")  # type: ignore[union-attr]
            self.assertEqual(s2.find_by_alias_or_name("队长").account_id, 123456789)  # type: ignore[union-attr]
            self.assertEqual(s2.find_by_alias_or_name("123456789").steam_name, "DemoDL")  # type: ignore[union-attr]


class TestDeadlockPluginAsync(unittest.IsolatedAsyncioTestCase):
    async def test_bind_text_voice_and_ai_action_flows(self) -> None:
        heroes = parse_heroes_assets(_SAMPLE_HEROES_RAW)
        ranks = parse_ranks_assets(_SAMPLE_RANKS_RAW)
        sample_stats = parse_player_stats_payload(
            123456789,
            profile_raw=_SAMPLE_PROFILE_RAW,
            rank_raw=_SAMPLE_RANK_RAW,
            hero_stats_raw=_SAMPLE_HERO_STATS_RAW,
            match_history_raw=_SAMPLE_MATCH_HISTORY_RAW,
            heroes=heroes,
            ranks=ranks,
        )
        sample_meta = [
            DeadlockMetaHero(
                hero_id=1,
                hero_name="炽焱",
                icon_url="",
                matches=10000,
                wins=5600,
                losses=4400,
                win_rate=56.0,
                pick_rate=18.5,
                avg_kda=4.5,
            )
        ]

        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig.from_dict(
                {
                    "deadlock": {
                        "enabled": True,
                        "bindings_file": str(Path(tmp) / "deadlock_bindings.json"),
                        "cards_cache_dir": str(Path(tmp) / "cards"),
                        "templates_dir": str(Path(tmp) / "templates"),
                    }
                }
            )
            client = _FakeDeadlockClient(sample_stats, sample_meta)
            runtime = _FakeRuntime()
            plugin = DeadlockPlugin(cfg, client=client)  # type: ignore[arg-type]
            await plugin.start(runtime)  # type: ignore[arg-type]
            try:
                replies: list[str] = []
                replied_imgs: list[Path] = []

                async def reply(msg: str) -> None:
                    replies.append(msg)

                async def reply_img(p: Path, _cap: str) -> bool:
                    replied_imgs.append(p)
                    return True

                # 1. Text bind
                ok_bind = await plugin.on_text_message(
                    TextMessageContext(
                        area="a1",
                        channel="c1",
                        sender_id="oopz_u1",
                        sender_name="阿强",
                        text="/dl bind 123456789",
                        reply=reply,
                        reply_image=reply_img,
                    )
                )
                self.assertTrue(ok_bind)
                await asyncio.sleep(0.05)
                self.assertTrue(any("绑定成功" in r for r in replies))

                # 2. Text query own stats
                ok_stats = await plugin.on_text_message(
                    TextMessageContext(
                        area="a1",
                        channel="c1",
                        sender_id="oopz_u1",
                        sender_name="阿强",
                        text="死锁战绩",
                        reply=reply,
                        reply_image=reply_img,
                    )
                )
                self.assertTrue(ok_stats)
                await asyncio.sleep(0.05)
                self.assertEqual(len(replied_imgs), 1)

                # 3. Text meta query
                ok_meta = await plugin.on_text_message(
                    TextMessageContext(
                        area="a1",
                        channel="c1",
                        sender_id="oopz_u1",
                        sender_name="阿强",
                        text="/dl meta",
                        reply=reply,
                        reply_image=reply_img,
                    )
                )
                self.assertTrue(ok_meta)
                await asyncio.sleep(0.05)
                self.assertEqual(len(replied_imgs), 2)

                # 4. Voice stats query (with empty agora_pid backfill)
                plugin._store._by_uid["oopz_u1"].agora_pid = ""
                ok_voice = await plugin.on_voice_transcript(
                    VoiceTranscriptContext(
                        speaker_uid="100001001",
                        raw_transcript="小欧 查死锁战绩",
                        area="a1",
                        voice_channel="vc1",
                    )
                )
                self.assertTrue(ok_voice)
                await asyncio.sleep(0.05)
                self.assertEqual(len(runtime.sent_images), 1)
                self.assertIn("幻影", runtime.spoken_texts[-1])
                self.assertEqual(plugin._store.get_by_oopz_uid("oopz_u1").agora_pid, "100001001")  # type: ignore[union-attr]

                # 5. AI Action Bridge: deadlock_stats & deadlock_meta
                res_stats = await plugin.execute_action(
                    "deadlock_stats",
                    {},
                    BotActionContext(source="voice", area="a1", speaker_uid="100001001"),
                )
                self.assertIsNotNone(res_stats)
                assert res_stats is not None
                self.assertTrue(res_stats.ok)
                self.assertTrue(res_stats.card_sent)
                self.assertTrue(res_stats.needs_followup_reply)
                self.assertIn("幻影", res_stats.spoken_summary)

                res_meta = await plugin.execute_action(
                    "deadlock_meta",
                    {"limit": 5},
                    BotActionContext(source="voice", area="a1", speaker_uid="100001001"),
                )
                self.assertIsNotNone(res_meta)
                assert res_meta is not None
                self.assertTrue(res_meta.ok)
                self.assertTrue(res_meta.card_sent)
                self.assertIn("炽焱", res_meta.spoken_summary)
            finally:
                await plugin.stop()


if __name__ == "__main__":
    unittest.main()
