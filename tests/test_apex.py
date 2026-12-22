"""Unit & async tests for ApexPlugin (binding, ALS parsing, HTML card rendering, voice & text)."""

from __future__ import annotations

import asyncio
import copy
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest import mock

from oopz_mus.config import AppConfig
from oopz_mus.core.plugin import TextMessageContext, VoiceTranscriptContext
from oopz_mus.plugins.apex.badges import describe_apex_badge
from oopz_mus.plugins.apex.client import (
    ApexApiClient,
    _format_ranked_season,
    parse_bridge_player_stats,
    parse_map_rotation,
    parse_predator_info,
)
from oopz_mus.plugins.apex.models import (
    ApexBinding,
    ApexMapRotation,
    ApexMapSlot,
    ApexPlatformPredator,
    ApexPlayerStats,
    ApexPredatorInfo,
    ApexTrackerStat,
)
from oopz_mus.plugins.apex.plugin import (
    ApexPlugin,
    build_map_voice_summary,
    build_player_voice_summary,
)
from oopz_mus.plugins.apex.renderer import (
    _now_label,
    ensure_default_templates,
    is_displayable_alias,
    render_map_card_html,
    render_player_card_html,
    render_predator_card_html,
)
from oopz_mus.plugins.apex.store import ApexBindingStore


SAMPLE_BRIDGE = {
    "global": {
        "name": "ImperialHal",
        "uid": "10086001",
        "platform": "PC",
        "level": 500,
        "levelPrestige": 3,
        "toNextLevelPercent": 68,
        "rank": {
            "rankScore": 18540,
            "rankName": "Diamond",
            "rankDiv": 2,
            "ALStopPercent": 19.7,
            "rankedSeason": "season26_split_1",
            "ladderPosPlatform": -1,
            "rankImg": "https://api.mozambiquehe.re/assets/ranks/diamond2.png",
        },
        "battlepass": {"level": 110},
    },
    "realtime": {"isOnline": 1, "isInGame": 1},
    "legends": {
        "selected": {
            "LegendName": "Wraith",
            "data": [
                {"name": "BR Kills", "value": 12345, "rank": {"topPercent": 0.4, "rankPos": 320}},
                {"name": "BR Damage", "value": 4567890},
            ],
            "gameInfo": {
                "skin": "Reaper's Path",
                "frame": "Hyper Gate",
                "pose": "Our Powers Combined",
                "intro": "I'm coming for you, friend",
                "badges": [
                    {"name": "Apex Predator", "value": 1},
                    {"name": "Double Duty", "value": 1},
                ],
            },
            "ImgAssets": {
                "icon": "https://api.mozambiquehe.re/assets/icons/wraith.png",
                "banner": "https://api.mozambiquehe.re/assets/banners/wraith.jpg",
            },
        },
        "all": {
            "Global": {
                "data": [
                    {"name": "Career Kills", "value": 24142, "rank": {"topPercent": 15.3, "rankPos": 54946}},
                ]
            },
            "Octane": {
                "data": [
                    {"name": "BR Kills", "value": 150, "rank": {"topPercent": 87.9}},
                ],
                "ImgAssets": {"icon": "https://api.mozambiquehe.re/assets/icons/octane.png"},
            },
            "Wraith": {
                "data": [
                    {"name": "BR Kills", "value": 166, "rank": {"topPercent": 84.3}},
                    {"name": "BR Damage", "value": 52291, "rank": {"topPercent": 77.8}},
                    {"name": "BR Wins", "value": 7, "rank": {"topPercent": 75.6}},
                ],
                "ImgAssets": {"icon": "https://api.mozambiquehe.re/assets/icons/wraith.png"},
            },
            "Horizon": {
                "data": [
                    {"name": "BR Kills", "value": 1075, "rank": {"topPercent": 21.3}},
                    {"name": "BR Damage", "value": 336822, "rank": {"topPercent": 20.3}},
                    {"name": "BR Wins", "value": 48, "rank": {"topPercent": 17.6}},
                ],
                "ImgAssets": {"icon": "https://api.mozambiquehe.re/assets/icons/horizon.png"},
            },
            "Pathfinder": {
                "data": [
                    {"name": "BR Kills", "value": 549, "rank": {"topPercent": 42.8}},
                    {"name": "Jackson's Bow Out", "value": 4188, "rank": {"topPercent": 4.7, "rankPos": 54946}},
                ],
                "ImgAssets": {"icon": "https://api.mozambiquehe.re/assets/icons/pathfinder.png"},
            },
        },
    },
    "total": {"kills": {"value": 20000}, "damage": {"value": 6000000}},
}

SAMPLE_MAP = {
    "ranked": {
        "current": {"map": "World's Edge", "remainingSecs": 5000, "asset": "https://example.com/we.png"},
        "next": {"map": "Olympus"},
    },
    "battle_royale": {
        "current": {"map": "Broken Moon", "remainingSecs": 1800, "asset": "https://example.com/bm.png"},
        "next": {"map": "Storm Point"},
    },
    "ltm": {
        "current": {"map": "Skull Town", "remainingSecs": 420, "eventName": "Control"},
        "next": {"map": "Overflow"},
    },
}

SAMPLE_PRED = {
    "RP": {
        "PC": {"val": 26500, "totalMastersAndPreds": 4200, "foundRank": 750},
        "PS4": {"val": 24100, "totalMastersAndPreds": 3100, "foundRank": 750},
    }
}


class _FakeApexClient(ApexApiClient):
    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg)
        self.player_queries: list[tuple[str, str, str]] = []

    async def fetch_player(
        self,
        *,
        player: str = "",
        uid: str = "",
        platform: str = "PC",
        force: bool = False,
    ) -> ApexPlayerStats:
        self.player_queries.append((player, uid, platform))
        return parse_bridge_player_stats(SAMPLE_BRIDGE, platform=platform)

    async def fetch_map_rotation(self, *, force: bool = False) -> ApexMapRotation:
        return parse_map_rotation(SAMPLE_MAP)

    async def fetch_predator(self, *, force: bool = False) -> ApexPredatorInfo:
        return parse_predator_info(SAMPLE_PRED)

    async def close(self) -> None:
        return None


class _FakeRuntime:
    def __init__(self) -> None:
        self.bot_uid = "bot_000"
        self.is_in_voice = True
        self.rendered: list[Path] = []
        self.sent_images: list[Path] = []
        self.spoken_texts: list[str] = []
        self.announcements: list[str] = []
        self.pid_map = {"oopz_u1": "100001001"}

    async def resolve_user_pid(self, oopz_uid: str) -> str | None:
        return self.pid_map.get(oopz_uid)

    async def resolve_speaker_oopz_uid(self, agora_uid: str) -> str | None:
        for uid, pid in self.pid_map.items():
            if pid == agora_uid:
                return uid
        return None

    async def render_html_to_png(
        self,
        html_content: str,
        output_path: Path,
        *,
        width: int = 880,
        selector: str = "#card",
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        self.rendered.append(output_path)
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


class TestApexModelsAndRenderer(unittest.TestCase):
    def test_parsers_and_html_renderers(self) -> None:
        stats = parse_bridge_player_stats(SAMPLE_BRIDGE)
        self.assertEqual(stats.name, "ImperialHal")
        self.assertEqual(stats.display_rank, "钻石 II")
        self.assertEqual(stats.spoken_rank, "钻石二")
        self.assertEqual(stats.display_legend, "恶灵")
        self.assertEqual(stats.current_state_text, "游戏中")
        self.assertEqual(len(stats.trackers), 2)
        self.assertEqual(stats.trackers[0].name, "大逃杀击杀")
        self.assertAlmostEqual(stats.rank_top_percent, 19.7)
        self.assertEqual(stats.rank_season, "S26 Split 1")
        self.assertEqual(stats.to_next_level_percent, 68)
        self.assertEqual(stats.selected_skin, "Reaper's Path")
        self.assertEqual(stats.career_kills, 24142)
        self.assertEqual(stats.total_wins, 55)
        self.assertEqual(
            [leg.name for leg in stats.top_legends],
            ["Horizon", "Pathfinder", "Wraith", "Octane"],
        )

        html_player = render_player_card_html(stats, alias="队长")
        self.assertIn('id="card"', html_player)
        self.assertIn("ImperialHal", html_player)
        self.assertNotIn("10086001", html_player)
        self.assertNotIn("0 AI Token", html_player)
        self.assertIn("width: 68%;", html_player)
        self.assertIn("Reaper&#x27;s Path", html_player)
        self.assertIn("钻石 II", html_player)
        self.assertIn("18,540", html_player)
        self.assertIn("Top 19.7%", html_player)
        self.assertIn("#54,946", html_player)
        self.assertIn("常用传奇战绩", html_player)
        self.assertIn("地平线", html_player)
        self.assertIn("恶灵", html_player)

        rot = parse_map_rotation(SAMPLE_MAP)
        self.assertEqual(rot.ranked.current_map_cn, "世界尽头")
        self.assertEqual(rot.ranked.next_map_cn, "奥林匹斯")
        self.assertEqual(rot.battle_royale.current_map_cn, "残月")
        html_map = render_map_card_html(rot)
        self.assertIn("世界尽头", html_map)
        self.assertIn("奥林匹斯", html_map)
        self.assertNotIn("0 AI Token", html_map)

        pred = parse_predator_info(SAMPLE_PRED)
        self.assertEqual(len(pred.platforms), 2)
        html_pred = render_predator_card_html(pred)
        self.assertIn("26,500", html_pred)
        self.assertNotIn("0 AI Token", html_pred)

        self.assertIn("钻石二", build_player_voice_summary(stats))
        self.assertIn("世界尽头", build_map_voice_summary(rot))

    def test_binding_store_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bindings.json"
            store = ApexBindingStore(path)
            store.bind(
                ApexBinding(
                    oopz_uid="u1",
                    ea_name="Hal",
                    platform="PC",
                    ea_uid="10086",
                    agora_pid="999888",
                    alias="小王",
                )
            )

            reloaded = ApexBindingStore(path)
            self.assertEqual(reloaded.get_by_oopz_uid("u1").ea_name, "Hal")
            self.assertEqual(reloaded.get_by_agora_pid("999888").oopz_uid, "u1")
            self.assertEqual(reloaded.find_by_alias_or_name("小王").ea_uid, "10086")
            reloaded.unbind("u1")
            self.assertIsNone(ApexBindingStore(path).get_by_oopz_uid("u1"))

    def test_external_html_template_hot_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = ensure_default_templates(Path(tmp) / "tpls")
            player_tpl = tpl_dir / "player_card.html"
            self.assertTrue(player_tpl.is_file())
            self.assertTrue((tpl_dir / "map_card.html").is_file())
            self.assertTrue((tpl_dir / "predator_card.html").is_file())

            stats = parse_bridge_player_stats(SAMPLE_BRIDGE)
            before = render_player_card_html(stats, templates_dir=tpl_dir)
            self.assertIn("APEX LEGENDS · 战绩档案", before)

            # Live-edit external HTML file on disk -> takes effect immediately without restart
            player_tpl.write_text(
                '<div id="card">CUSTOM_THEME {{player_name}} {{display_rank}}</div>',
                encoding="utf-8",
            )
            after = render_player_card_html(stats, templates_dir=tpl_dir)
            self.assertEqual(after, '<div id="card">CUSTOM_THEME ImperialHal 钻石 II</div>')

            # Calling ensure_default_templates again must NOT overwrite user customizations
            ensure_default_templates(tpl_dir)
            self.assertIn("CUSTOM_THEME", player_tpl.read_text(encoding="utf-8"))

    def test_polish_details_season_alias_avatar_bp_tz(self) -> None:
        # 1. Ranked season formatting
        self.assertEqual(_format_ranked_season("br_ranked_s31_s1"), "S31 Split 1")
        self.assertEqual(_format_ranked_season("season26_split_1"), "S26 Split 1")
        self.assertEqual(_format_ranked_season("br_ranked_s31"), "S31")

        # 2. Raw hex / UID / duplicate alias filtering
        self.assertFalse(is_displayable_alias("a1b2c3d4"))
        self.assertFalse(is_displayable_alias("1008612345678"))
        self.assertFalse(is_displayable_alias("imperialhal", player_name="ImperialHal"))
        self.assertFalse(is_displayable_alias("user_1234", oopz_uid="user_12345678"))
        self.assertTrue(is_displayable_alias("队长", player_name="ImperialHal"))

        # 3. Invalid avatar & Battlepass <= 0 handling
        payload_no_avatar = copy.deepcopy(SAMPLE_BRIDGE)
        payload_no_avatar["global"]["avatar"] = "Not available"
        payload_no_avatar["global"]["battlepass"] = {"level": -1}
        stats_no_avatar = parse_bridge_player_stats(payload_no_avatar)
        self.assertEqual(stats_no_avatar.avatar_url, "")
        self.assertEqual(stats_no_avatar.battlepass_level, 0)

        html_clean = render_player_card_html(stats_no_avatar, alias="a1b2c3d4")
        self.assertNotIn("a1b2c3d4", html_clean)
        self.assertNotIn("通行证 Lv.0", html_clean)
        self.assertNotIn("通行证 Lv.-1", html_clean)
        self.assertIn("声望 3 · 当前 Lv.500", html_clean)
        self.assertIn("avatar-wrap", html_clean)
        self.assertIn("avatar-monogram", html_clean)
        self.assertNotIn('<img class="avatar-img"', html_clean)
        self.assertIn("repeat(auto-fit, minmax(220px, 1fr))", html_clean)

        # 4. Valid HTTPS avatar keeps monogram underneath and reveals on naturalWidth load
        payload_with_avatar = copy.deepcopy(SAMPLE_BRIDGE)
        payload_with_avatar["global"]["avatar"] = "https://example.com/avatar.jpg"
        stats_with_avatar = parse_bridge_player_stats(payload_with_avatar)
        self.assertEqual(stats_with_avatar.avatar_url, "https://example.com/avatar.jpg")
        html_with_avatar = render_player_card_html(stats_with_avatar)
        self.assertIn("avatar-wrap", html_with_avatar)
        self.assertIn("avatar-monogram", html_with_avatar)
        self.assertIn('class="avatar-img"', html_with_avatar)
        self.assertIn("naturalWidth>16", html_with_avatar)

        # 5. UTC+8 fallback timestamp when TZ is unset
        cn_tz = timezone(timedelta(hours=8))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TZ", None)
            before = datetime.now(cn_tz).strftime("%Y-%m-%d %H:%M")
            actual = _now_label()
            after = datetime.now(cn_tz).strftime("%Y-%m-%d %H:%M")
            self.assertIn(actual, {before, after})

    def test_equipped_badges_medallions_and_tiers(self) -> None:
        # 1. Localization & tier specs for iconic badges
        wake = describe_apex_badge("Pathfinder's Wake", 2)
        self.assertEqual(wake.title_cn, "骷髅海")
        self.assertEqual(wake.subtitle, "单局 20 杀")
        self.assertEqual(wake.rarity, "mythic")
        self.assertEqual(wake.asset_file, "wake.png")

        wrath4k = describe_apex_badge("Pathfinder's Wrath", 5)
        self.assertEqual(wrath4k.title_cn, "4000 伤害")
        self.assertEqual(wrath4k.subtitle, "双锤 · 4K")
        self.assertEqual(wrath4k.rarity, "mythic")
        self.assertEqual(wrath4k.asset_file, "wrath_4.png")

        wrath3k = describe_apex_badge("Pathfinder's Wrath", 4)
        self.assertEqual(wrath3k.title_cn, "3000 伤害")

        assassin4 = describe_apex_badge("Assassin", 5)
        self.assertEqual(assassin4.title_cn, "刺客 IV")
        self.assertEqual(assassin4.subtitle, "四把刀 · 满级")
        self.assertEqual(assassin4.tier, 4)
        self.assertEqual(assassin4.rarity, "mythic")
        self.assertEqual(assassin4.asset_file, "assassin_4.png")

        assassin2 = describe_apex_badge("Assassin", 3)
        self.assertEqual(assassin2.title_cn, "刺客 II")
        self.assertEqual(assassin2.tier, 2)

        pred = describe_apex_badge("Apex Predator", 1)
        self.assertEqual(pred.title_cn, "猎杀者")
        self.assertEqual(pred.rarity, "mythic")

        tw = describe_apex_badge("Team Work", 5)
        self.assertEqual(tw.title_cn, "10·10·10")

        dd = describe_apex_badge("Double Duty", 1)
        self.assertEqual(dd.title_cn, "双重职责")

        generic = describe_apex_badge("Custom Event Star", 15)
        self.assertEqual(generic.title_cn, "Custom Event Star")
        self.assertEqual(generic.subtitle, "Lv.15")
        self.assertEqual(generic.asset_file, "")

        # 2. Full bridge parse + official bundled PNG rendering with horizontal flex layout
        payload = copy.deepcopy(SAMPLE_BRIDGE)
        payload["legends"]["selected"]["LegendName"] = "Pathfinder"
        payload["legends"]["selected"]["gameInfo"]["badges"] = [
            {"name": "Assassin", "value": 5, "category": "Legend Badges"},
            {"name": "Pathfinder's Wrath", "value": 5, "category": "Legend Badges"},
            {"name": "Pathfinder's Wake", "value": 2, "category": "Legend Badges"},
        ]
        stats = parse_bridge_player_stats(payload)
        self.assertEqual(len(stats.equipped_badges), 3)

        html = render_player_card_html(stats)
        self.assertIn("badge-showcase", html)
        self.assertIn("badge-pedestal", html)
        self.assertIn("badge-official-img", html)
        self.assertIn("data:image/png;base64,", html)
        self.assertIn("flex-direction:row", html)
        self.assertIn("骷髅海", html)
        self.assertIn("4000 伤害", html)
        self.assertIn("双锤 · 4K", html)
        self.assertIn("刺客 IV", html)
        self.assertIn("四把刀 · 满级", html)
        self.assertNotIn("10086001", html)
        self.assertNotIn("0 AI Token", html)

        # 3. Unmapped custom badge gracefully falls back to inline SVG with unique gradient IDs
        payload_custom = copy.deepcopy(SAMPLE_BRIDGE)
        payload_custom["legends"]["selected"]["gameInfo"]["badges"] = [
            {"name": "Custom Event Star", "value": 15, "category": "Event"},
        ]
        stats_custom = parse_bridge_player_stats(payload_custom)
        html_custom = render_player_card_html(stats_custom)
        self.assertIn("<svg", html_custom)
        self.assertIn("rim-0", html_custom)
        self.assertIn("Custom Event Star", html_custom)


class TestApexPluginAsync(unittest.IsolatedAsyncioTestCase):
    async def test_bind_text_query_and_voice_query_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig.from_dict(
                {
                    "apex": {
                        "enabled": True,
                        "api_key": "dummy_key",
                        "bindings_file": str(Path(tmp) / "apex_bindings.json"),
                        "cards_cache_dir": str(Path(tmp) / "cards"),
                        "templates_dir": str(Path(tmp) / "templates"),
                        "voice_tts_summary": True,
                    }
                }
            )
            fake_client = _FakeApexClient(cfg.apex)
            store = ApexBindingStore(cfg.apex.bindings_file)
            runtime = _FakeRuntime()

            plugin = ApexPlugin(cfg, client=fake_client, store=store)
            await plugin.start(runtime)  # type: ignore[arg-type]

            replies: list[str] = []
            replied_imgs: list[Path] = []

            async def reply(msg: str) -> None:
                replies.append(msg)

            async def reply_img(p: Path, caption: str = "") -> bool:
                replied_imgs.append(p)
                return True

            # 1. Bind via text command
            ok = await plugin.on_text_message(
                TextMessageContext(
                    area="a1",
                    channel="c1",
                    sender_id="oopz_u1",
                    sender_name="阿强",
                    text="/apex bind ImperialHal PC",
                    reply=reply,
                    reply_image=reply_img,
                )
            )
            self.assertTrue(ok)
            await asyncio.sleep(0.05)
            self.assertTrue(any("绑定成功" in r for r in replies))
            self.assertEqual(store.get_by_agora_pid("100001001").ea_name, "ImperialHal")

            # 2. Query own stats via Chinese shortcut -> renders & replies with PNG
            ok2 = await plugin.on_text_message(
                TextMessageContext(
                    area="a1",
                    channel="c1",
                    sender_id="oopz_u1",
                    sender_name="阿强",
                    text="查战绩",
                    reply=reply,
                    reply_image=reply_img,
                )
            )
            self.assertTrue(ok2)
            await asyncio.sleep(0.05)
            self.assertEqual(len(replied_imgs), 1)
            self.assertTrue(replied_imgs[0].is_file())

            # 3. Query stats via voice -> resolves agora_pid, sends PNG card + speaks 0-token TTS
            v_ok = await plugin.on_voice_transcript(
                VoiceTranscriptContext(
                    speaker_uid="100001001",
                    raw_transcript="<|zh|><|NEUTRAL|>小欧，查一下我的战绩",
                    area="a1",
                    voice_channel="vc1",
                )
            )
            self.assertTrue(v_ok)
            await asyncio.sleep(0.05)
            self.assertEqual(len(runtime.sent_images), 1)
            self.assertEqual(len(runtime.spoken_texts), 1)
            self.assertIn("钻石二", runtime.spoken_texts[0])

            # 4. Query map via voice -> sends map PNG + speaks summary
            plugin._cooldowns.clear()
            m_ok = await plugin.on_voice_transcript(
                VoiceTranscriptContext(
                    speaker_uid="100001001",
                    raw_transcript="小欧 Apex现在什么图",
                    area="a1",
                    voice_channel="vc1",
                )
            )
            self.assertTrue(m_ok)
            await asyncio.sleep(0.05)
            self.assertEqual(len(runtime.sent_images), 2)
            self.assertIn("世界尽头", runtime.spoken_texts[-1])

            # 5. ASR homophone "查战记" + empty agora_pid backfill fallback via resolve_user_pid
            plugin._store._by_uid["oopz_u1"].agora_pid = ""  # simulate legacy binding missing agora_pid
            runtime_no_scan = _FakeRuntime()
            async def _no_scan(_agora_uid: str) -> str | None:
                return None
            runtime_no_scan.resolve_speaker_oopz_uid = _no_scan  # type: ignore[method-assign]
            plugin._runtime = runtime_no_scan  # type: ignore[assignment]
            plugin._cooldowns.clear()
            h_ok = await plugin.on_voice_transcript(
                VoiceTranscriptContext(
                    speaker_uid="100001001",
                    raw_transcript="小欧 查战记",
                    area="a1",
                    voice_channel="vc1",
                )
            )
            self.assertTrue(h_ok)
            await asyncio.sleep(0.05)
            self.assertEqual(len(runtime_no_scan.sent_images), 1)
            self.assertEqual(plugin._store.get_by_oopz_uid("oopz_u1").agora_pid, "100001001")

            # 6. AI Action bridge execution: apex_stats & apex_map
            from oopz_mus.core.plugin import BotActionContext

            act_stats = await plugin.execute_action(
                "apex_stats",
                {},
                BotActionContext(source="voice", area="a1", speaker_uid="100001001"),
            )
            self.assertIsNotNone(act_stats)
            assert act_stats is not None
            self.assertTrue(act_stats.ok)
            self.assertTrue(act_stats.card_sent)
            self.assertTrue(act_stats.needs_followup_reply)
            self.assertIn("钻石二", act_stats.spoken_summary)

            await plugin.stop()

    async def test_bot_kernel_resolves_pid_with_real_oopz_sdk_person_methods(self) -> None:
        from types import SimpleNamespace
        from oopz_mus.bot.app import OopzMusicBot

        bot_app = OopzMusicBot(AppConfig.from_dict({}))
        bot_app._voice_area_id = "area_1"
        bot_app._voice_channel_id = "vc_1"

        class _RealSdkPersonService:
            """Mirrors real oopz-sdk Person API (NO get_person_detail method)."""

            async def get_person_info(self, uid: str) -> Any:
                return SimpleNamespace(uid=uid, pid="100001001", name="DemoPlayer")

            async def get_person_infos_batch(self, uids: list[str]) -> list[Any]:
                return [SimpleNamespace(uid=u, pid="100001001", name="DemoPlayer") for u in uids]

        class _RealSdkChannelsService:
            async def get_voice_channel_members(self, *, area: str) -> Any:
                return SimpleNamespace(
                    channel_members={"vc_1": [SimpleNamespace(uid="oopz_demo_uid_0001")]}
                )

        bot_app.bot = SimpleNamespace(
            config=SimpleNamespace(person_uid="bot_uid"),
            person=_RealSdkPersonService(),
            channels=_RealSdkChannelsService(),
        )

        # Resolve Agora PID -> Oopz UID via batch voice member lookup
        resolved_uid = await bot_app.resolve_speaker_oopz_uid("100001001")
        self.assertEqual(resolved_uid, "oopz_demo_uid_0001")

        # Resolve Oopz UID -> Agora PID & display name
        bot_app._uid_to_pid.clear()
        bot_app._pid_to_uid.clear()
        resolved_pid = await bot_app.resolve_user_pid("oopz_demo_uid_0001")
        self.assertEqual(resolved_pid, "100001001")
        resolved_name = await bot_app._resolve_user_name("oopz_demo_uid_0001")
        self.assertEqual(resolved_name, "DemoPlayer")


if __name__ == "__main__":
    unittest.main()
