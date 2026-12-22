"""Bilibili music search (with WBI signing) and yt-dlp audio downloader."""

from __future__ import annotations

import asyncio
import hashlib
import html
import logging
import mimetypes
import re
import time
import urllib.parse
from pathlib import Path
from typing import Any

from oopz_mus.config import BilibiliConfig
from oopz_mus.models import Track
from oopz_mus.sources.base import MusicSource
from oopz_mus.sources.cache import AudioCache

logger = logging.getLogger(__name__)

_DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/130.0.0.0 Safari/537.36"
)

_BVID_RE = re.compile(r"\b(BV[0-9A-Za-z]{10})\b")
_AVID_RE = re.compile(r"(?:bilibili\.com/video/|^)av(\d+)\b", re.IGNORECASE)
_BILI_URL_RE = re.compile(r"https?://(?:www\.|m\.|space\.)?(?:bilibili\.com|b23\.tv)/\S+", re.IGNORECASE)
_FAV_FID_RE = re.compile(
    r"(?:favlist\?[^#\s]*\bfid=(\d+)|/(?:medialist/detail|list)/ml(\d+)|\bml(\d+)\b|\bfid[:=](\d+)\b)",
    re.IGNORECASE,
)
_PAGE_QUERY_RE = re.compile(r"[?&]p=(\d+)")
_HTML_TAG_RE = re.compile(r"<[^>]+>")

# Official Bilibili WBI mixin permutation table
_WBI_MIXIN_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
]


def clean_bilibili_title(raw: str) -> str:
    """Remove Bilibili search highlight HTML tags and unescape entities."""
    no_tags = _HTML_TAG_RE.sub("", raw or "")
    return html.unescape(no_tags).strip()


def parse_bilibili_duration(value: Any) -> int:
    """Parse Bilibili duration string ('4:32', '1:02:15') or integer seconds."""
    if isinstance(value, (int, float)):
        return max(0, int(value))
    text = str(value or "").strip()
    if not text:
        return 0
    if text.isdigit():
        return int(text)
    parts = text.split(":")
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return 0
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    if len(nums) == 3:
        return nums[0] * 3600 + nums[1] * 60 + nums[2]
    return 0


def compute_wbi_mixin_key(img_key: str, sub_key: str) -> str:
    """Derive the 32-char WBI mixin key from img_key and sub_key."""
    raw = img_key + sub_key
    return "".join(raw[i] for i in _WBI_MIXIN_TAB if i < len(raw))[:32]


def sign_wbi_params(params: dict[str, Any], mixin_key: str, *, wts: int | None = None) -> dict[str, str]:
    """Sign Bilibili WBI query parameters with wts & w_rid."""
    signed: dict[str, str] = {}
    for k, v in params.items():
        # Bilibili WBI strips !'()* from values before signing
        cleaned = re.sub(r"[!'()*]", "", str(v))
        signed[str(k)] = cleaned
    signed["wts"] = str(int(time.time()) if wts is None else int(wts))

    sorted_items = sorted(signed.items(), key=lambda kv: kv[0])
    query_str = urllib.parse.urlencode(sorted_items)
    w_rid = hashlib.md5((query_str + mixin_key).encode("utf-8")).hexdigest()
    signed["w_rid"] = w_rid
    return signed


def extract_favorite_id(query: str) -> str | None:
    """Extract Bilibili favorite list (media_id / fid) from URL or ml/fid shorthand."""
    m = _FAV_FID_RE.search((query or "").strip())
    if not m:
        return None
    for group in m.groups():
        if group:
            return group
    return None


def has_explicit_page_param(query: str) -> bool:
    """Return True if the query URL explicitly specifies ?p=N / &p=N."""
    return bool(_PAGE_QUERY_RE.search(query or ""))


def parse_view_data_to_playlist(
    data: dict[str, Any],
    *,
    max_items: int = 50,
    include_season: bool = True,
    source_name: str = "bilibili",
) -> tuple[str, list[Track]]:
    """Convert Bilibili /x/web-interface/view `data` payload into (playlist_title, tracks).

    Priority:
    1. Multi-part video (`len(pages) > 1`): expands all parts P1..PN.
    2. UGC season / 合集 (`include_season=True` and >1 episodes): expands all episodes.
    3. Single video: returns `[track]`.
    """
    bvid = str(data.get("bvid") or "").strip()
    video_title = clean_bilibili_title(str(data.get("title") or bvid))
    artist = clean_bilibili_title(str((data.get("owner") or {}).get("name") or ""))
    cover = str(data.get("pic") or "")
    if cover.startswith("//"):
        cover = "https:" + cover

    pages = data.get("pages") or []
    if isinstance(pages, list) and len(pages) > 1 and bvid:
        tracks: list[Track] = []
        for idx, p_info in enumerate(pages[:max_items], start=1):
            if not isinstance(p_info, dict):
                continue
            page_num = int(p_info.get("page") or idx)
            part = clean_bilibili_title(str(p_info.get("part") or ""))
            if part and part != video_title:
                title = f"{part} [P{page_num}]"
            else:
                title = f"{video_title} [P{page_num}]"
            dur = parse_bilibili_duration(p_info.get("duration"))
            track_id = f"{bvid}_p{page_num}" if page_num > 1 else bvid
            url_suffix = f"?p={page_num}" if page_num > 1 else ""
            tracks.append(
                Track(
                    source=source_name,
                    track_id=track_id,
                    title=title,
                    artist=artist,
                    duration=dur,
                    webpage_url=f"https://www.bilibili.com/video/{bvid}{url_suffix}",
                    cover_url=cover,
                )
            )
        if tracks:
            return video_title, tracks

    if include_season:
        ugc_season = data.get("ugc_season")
        if isinstance(ugc_season, dict):
            season_title = clean_bilibili_title(str(ugc_season.get("title") or video_title))
            sections = ugc_season.get("sections") or []
            season_tracks: list[Track] = []
            seen_bvids: set[str] = set()
            for sec in sections:
                if not isinstance(sec, dict):
                    continue
                for ep in sec.get("episodes") or []:
                    if not isinstance(ep, dict):
                        continue
                    ep_bvid = str(ep.get("bvid") or "").strip()
                    if not ep_bvid or ep_bvid in seen_bvids:
                        continue
                    seen_bvids.add(ep_bvid)
                    arc = ep.get("arc") if isinstance(ep.get("arc"), dict) else {}
                    page_obj = ep.get("page") if isinstance(ep.get("page"), dict) else {}
                    ep_title = clean_bilibili_title(
                        str(ep.get("title") or arc.get("title") or ep_bvid)
                    )
                    ep_artist = clean_bilibili_title(
                        str((arc.get("author") or {}).get("name") or artist)
                    )
                    ep_dur = parse_bilibili_duration(
                        arc.get("duration") or page_obj.get("duration")
                    )
                    ep_cover = str(arc.get("pic") or cover)
                    if ep_cover.startswith("//"):
                        ep_cover = "https:" + ep_cover
                    season_tracks.append(
                        Track(
                            source=source_name,
                            track_id=ep_bvid,
                            title=ep_title,
                            artist=ep_artist,
                            duration=ep_dur,
                            webpage_url=f"https://www.bilibili.com/video/{ep_bvid}",
                            cover_url=ep_cover,
                        )
                    )
                    if len(season_tracks) >= max_items:
                        break
                if len(season_tracks) >= max_items:
                    break
            if len(season_tracks) > 1:
                return season_title, season_tracks

    if not bvid:
        return video_title, []

    duration = parse_bilibili_duration(data.get("duration"))
    return video_title, [
        Track(
            source=source_name,
            track_id=bvid,
            title=video_title,
            artist=artist,
            duration=duration,
            webpage_url=f"https://www.bilibili.com/video/{bvid}",
            cover_url=cover,
        )
    ]


def parse_favlist_medias(
    medias: list[Any],
    *,
    max_items: int = 50,
    source_name: str = "bilibili",
) -> list[Track]:
    """Parse Bilibili /x/v3/fav/resource/list `medias` entries into Tracks."""
    tracks: list[Track] = []
    for item in medias:
        if not isinstance(item, dict):
            continue
        # attr == 9 indicates deleted/invalid video in Bilibili favlist API
        if int(item.get("attr") or 0) == 9:
            continue
        bvid = str(item.get("bvid") or item.get("bv_id") or "").strip()
        title = clean_bilibili_title(str(item.get("title") or ""))
        if not bvid or not title or title == "已失效视频":
            continue
        artist = clean_bilibili_title(str((item.get("upper") or {}).get("name") or ""))
        dur = parse_bilibili_duration(item.get("duration"))
        cover = str(item.get("cover") or "")
        if cover.startswith("//"):
            cover = "https:" + cover
        tracks.append(
            Track(
                source=source_name,
                track_id=bvid,
                title=title,
                artist=artist,
                duration=dur,
                webpage_url=f"https://www.bilibili.com/video/{bvid}",
                cover_url=cover,
            )
        )
        if len(tracks) >= max_items:
            break
    return tracks


def extract_direct_bilibili_ref(query: str) -> tuple[str | None, str | None, int]:
    """Inspect query for direct Bilibili URL, BV id, or AV id.

    Returns (normalized_url_or_None, bvid_or_avid_or_None, page_num).
    """
    q = (query or "").strip()
    page = 1
    page_m = _PAGE_QUERY_RE.search(q)
    if page_m:
        page = max(1, int(page_m.group(1)))

    url_m = _BILI_URL_RE.search(q)
    if url_m:
        url = url_m.group(0)
        bvid_m = _BVID_RE.search(url)
        if bvid_m:
            return url, bvid_m.group(1), page
        avid_m = _AVID_RE.search(url)
        if avid_m:
            return url, f"av{avid_m.group(1)}", page
        return url, None, page

    bvid_m = _BVID_RE.search(q)
    if bvid_m and len(q) <= 32:
        bvid = bvid_m.group(1)
        url = f"https://www.bilibili.com/video/{bvid}" + (f"?p={page}" if page > 1 else "")
        return url, bvid, page

    avid_m = _AVID_RE.search(q)
    if avid_m and len(q) <= 32:
        avid = f"av{avid_m.group(1)}"
        url = f"https://www.bilibili.com/video/{avid}" + (f"?p={page}" if page > 1 else "")
        return url, avid, page

    return None, None, 1


def guess_audio_mime(path: Path) -> str:
    ext = path.suffix.lower()
    explicit = {
        ".m4a": "audio/mp4",
        ".mp4": "audio/mp4",
        ".mp3": "audio/mpeg",
        ".ogg": "audio/ogg",
        ".opus": "audio/ogg",
        ".webm": "audio/webm",
        ".wav": "audio/wav",
        ".flac": "audio/flac",
        ".aac": "audio/aac",
    }
    if ext in explicit:
        return explicit[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "audio/mp4"


class BilibiliSource(MusicSource):
    """Bilibili search & audio download provider."""

    name = "bilibili"

    def __init__(
        self,
        config: BilibiliConfig,
        cache: AudioCache,
        *,
        max_duration_seconds: int = 900,
    ) -> None:
        self.config = config
        self.cache = cache
        self.max_duration_seconds = max_duration_seconds
        self._session: Any = None
        self._buvid3: str = ""
        self._buvid4: str = ""
        self._wbi_mixin_key: str = ""
        self._wbi_expires_at: float = 0.0
        self._download_locks: dict[str, asyncio.Lock] = {}
        self._init_lock = asyncio.Lock()

    async def _get_session(self) -> Any:
        import aiohttp

        if self._session is None or self._session.closed:
            headers = {
                "User-Agent": _DEFAULT_UA,
                "Referer": "https://www.bilibili.com/",
                "Origin": "https://www.bilibili.com",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            }
            timeout = aiohttp.ClientTimeout(total=20)
            self._session = aiohttp.ClientSession(headers=headers, timeout=timeout)
        return self._session

    async def _ensure_cookies_and_wbi(self) -> str:
        async with self._init_lock:
            now = time.time()
            session = await self._get_session()

            if not self._buvid3:
                try:
                    async with session.get("https://api.bilibili.com/x/frontend/finger/spi") as resp:
                        data = await resp.json(content_type=None)
                        spi = data.get("data") or {}
                        self._buvid3 = str(spi.get("b_3") or "")
                        self._buvid4 = str(spi.get("b_4") or "")
                except Exception:
                    logger.debug("Failed to fetch Bilibili buvid3 spi", exc_info=True)

            if self._wbi_mixin_key and now < self._wbi_expires_at:
                return self._wbi_mixin_key

            try:
                async with session.get(
                    "https://api.bilibili.com/x/web-interface/nav",
                    cookies=self._build_cookies(),
                ) as resp:
                    payload = await resp.json(content_type=None)
                    wbi_img = (payload.get("data") or {}).get("wbi_img") or {}
                    img_url = str(wbi_img.get("img_url") or "")
                    sub_url = str(wbi_img.get("sub_url") or "")
                    img_key = Path(urllib.parse.urlparse(img_url).path).stem
                    sub_key = Path(urllib.parse.urlparse(sub_url).path).stem
                    if img_key and sub_key:
                        self._wbi_mixin_key = compute_wbi_mixin_key(img_key, sub_key)
                        self._wbi_expires_at = now + 3600
            except Exception:
                logger.debug("Failed to fetch Bilibili WBI keys", exc_info=True)

            return self._wbi_mixin_key

    def _build_cookies(self) -> dict[str, str]:
        cookies: dict[str, str] = {}
        if self._buvid3:
            cookies["buvid3"] = self._buvid3
        if self._buvid4:
            cookies["buvid4"] = self._buvid4
        if self.config.sessdata:
            cookies["SESSDATA"] = self.config.sessdata
        return cookies

    async def search(self, query: str, *, limit: int | None = None) -> list[Track]:
        q = (query or "").strip()
        if not q:
            return []

        effective_limit = limit or self.config.search_limit

        # 1. Check direct URL / BV / AV reference first
        direct_url, ref_id, page = extract_direct_bilibili_ref(q)
        if direct_url:
            track = await self._resolve_direct_video(direct_url, ref_id, page)
            return [track] if track else []

        # 2. Keyword search via Bilibili Web API (WBI signed)
        mixin_key = await self._ensure_cookies_and_wbi()
        session = await self._get_session()

        base_params: dict[str, Any] = {
            "search_type": "video",
            "keyword": q,
            "page": 1,
            "page_size": max(effective_limit * 2, 10),
        }

        items: list[dict[str, Any]] = []
        endpoints: list[tuple[str, dict[str, Any]]] = []
        if mixin_key:
            endpoints.append(
                (
                    "https://api.bilibili.com/x/web-interface/wbi/search/type",
                    sign_wbi_params(base_params, mixin_key),
                )
            )
        endpoints.append(("https://api.bilibili.com/x/web-interface/search/type", base_params))

        for endpoint, params in endpoints:
            try:
                async with session.get(endpoint, params=params, cookies=self._build_cookies()) as resp:
                    if resp.status != 200:
                        logger.warning("Bilibili search HTTP %s on %s", resp.status, endpoint)
                        continue
                    payload = await resp.json(content_type=None)
                if payload.get("code") != 0:
                    logger.warning(
                        "Bilibili search API code=%s msg=%s on %s",
                        payload.get("code"),
                        payload.get("message"),
                        endpoint,
                    )
                    continue
                result = (payload.get("data") or {}).get("result") or []
                if isinstance(result, list) and result:
                    items = result
                    break
            except Exception as exc:
                logger.warning("Bilibili search request error on %s: %s", endpoint, exc)

        tracks: list[Track] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            bvid = str(item.get("bvid") or "").strip()
            if not bvid:
                continue
            duration = parse_bilibili_duration(item.get("duration"))
            if self.max_duration_seconds > 0 and duration > self.max_duration_seconds:
                continue
            title = clean_bilibili_title(str(item.get("title") or bvid))
            artist = clean_bilibili_title(str(item.get("author") or ""))
            pic = str(item.get("pic") or "")
            if pic.startswith("//"):
                pic = "https:" + pic
            tracks.append(
                Track(
                    source=self.name,
                    track_id=bvid,
                    title=title,
                    artist=artist,
                    duration=duration,
                    webpage_url=f"https://www.bilibili.com/video/{bvid}",
                    cover_url=pic,
                )
            )
            if len(tracks) >= effective_limit:
                break

        return tracks

    async def resolve_first(self, query: str) -> Track | None:
        results = await self.search(query, limit=self.config.search_limit)
        return results[0] if results else None

    async def resolve_playlist(
        self,
        query: str,
        *,
        max_items: int | None = None,
        include_season: bool = True,
    ) -> tuple[str, list[Track]]:
        """Resolve a Bilibili favorite list, multi-P video, UGC season, or single video."""
        q = (query or "").strip()
        if not q:
            return "", []

        limit = max(1, int(max_items or self.config.max_playlist_items))

        # 1. Favorite list (收藏夹)
        fav_id = extract_favorite_id(q)
        if fav_id:
            return await self._resolve_favorite_list(fav_id, max_items=limit)

        # 2. Direct video / b23.tv / BV / AV
        direct_url, ref_id, _ = extract_direct_bilibili_ref(q)
        if not direct_url:
            return "", []

        session = await self._get_session()
        resolved_url = direct_url
        if "b23.tv" in direct_url.lower():
            try:
                async with session.get(direct_url, allow_redirects=True) as resp:
                    resolved_url = str(resp.url)
                    expanded_fav = extract_favorite_id(resolved_url)
                    if expanded_fav:
                        return await self._resolve_favorite_list(expanded_fav, max_items=limit)
                    _, expanded_ref, _ = extract_direct_bilibili_ref(resolved_url)
                    if expanded_ref:
                        ref_id = expanded_ref
            except Exception as exc:
                logger.warning("Failed to expand b23.tv URL %s: %s", direct_url, exc)

        params: dict[str, Any] = {}
        if ref_id and ref_id.startswith("BV"):
            params["bvid"] = ref_id
        elif ref_id and ref_id.lower().startswith("av"):
            params["aid"] = ref_id[2:]

        if params:
            try:
                async with session.get(
                    "https://api.bilibili.com/x/web-interface/view",
                    params=params,
                    cookies=self._build_cookies(),
                ) as resp:
                    payload = await resp.json(content_type=None)
                if payload.get("code") == 0 and isinstance(payload.get("data"), dict):
                    return parse_view_data_to_playlist(
                        payload["data"],
                        max_items=limit,
                        include_season=include_season,
                        source_name=self.name,
                    )
            except Exception as exc:
                logger.warning("Bilibili view API playlist lookup failed for %s: %s", ref_id, exc)

        single = await asyncio.to_thread(self._extract_info_sync, resolved_url)
        if single:
            return single.title, [single]
        return "", []

    async def _resolve_favorite_list(
        self,
        media_id: str,
        *,
        max_items: int,
    ) -> tuple[str, list[Track]]:
        await self._ensure_cookies_and_wbi()
        session = await self._get_session()
        tracks: list[Track] = []
        title = f"收藏夹 {media_id}"
        pn = 1
        page_size = 20

        while len(tracks) < max_items:
            params = {
                "media_id": media_id,
                "pn": pn,
                "ps": page_size,
                "platform": "web",
            }
            try:
                async with session.get(
                    "https://api.bilibili.com/x/v3/fav/resource/list",
                    params=params,
                    cookies=self._build_cookies(),
                ) as resp:
                    if resp.status != 200:
                        logger.warning("Bilibili favlist HTTP %s for media_id=%s", resp.status, media_id)
                        break
                    payload = await resp.json(content_type=None)
            except Exception as exc:
                logger.warning("Bilibili favlist request error for %s: %s", media_id, exc)
                break

            if payload.get("code") != 0 or not isinstance(payload.get("data"), dict):
                logger.warning(
                    "Bilibili favlist API code=%s msg=%s",
                    payload.get("code"),
                    payload.get("message"),
                )
                break

            data = payload["data"]
            info = data.get("info")
            if pn == 1 and isinstance(info, dict) and info.get("title"):
                title = clean_bilibili_title(str(info["title"]))

            medias = data.get("medias") or []
            if not isinstance(medias, list) or not medias:
                break

            remaining = max_items - len(tracks)
            tracks.extend(parse_favlist_medias(medias, max_items=remaining, source_name=self.name))

            if not data.get("has_more"):
                break
            pn += 1

        return title, tracks

    async def _resolve_direct_video(
        self, url: str, ref_id: str | None, page: int
    ) -> Track | None:
        """Resolve metadata for a direct Bilibili link or BV/AV id."""
        session = await self._get_session()

        # Expand b23.tv short links
        resolved_url = url
        if "b23.tv" in url.lower():
            try:
                async with session.get(url, allow_redirects=True) as resp:
                    resolved_url = str(resp.url)
                    _, expanded_ref, expanded_page = extract_direct_bilibili_ref(resolved_url)
                    if expanded_ref:
                        ref_id = expanded_ref
                    if expanded_page > 1:
                        page = expanded_page
            except Exception as exc:
                logger.warning("Failed to expand b23.tv URL %s: %s", url, exc)

        # Fetch video view info via Bilibili API (fast, no yt-dlp overhead)
        params: dict[str, Any] = {}
        if ref_id and ref_id.startswith("BV"):
            params["bvid"] = ref_id
        elif ref_id and ref_id.lower().startswith("av"):
            params["aid"] = ref_id[2:]

        if params:
            try:
                async with session.get(
                    "https://api.bilibili.com/x/web-interface/view",
                    params=params,
                    cookies=self._build_cookies(),
                ) as resp:
                    payload = await resp.json(content_type=None)
                if payload.get("code") == 0 and isinstance(payload.get("data"), dict):
                    data = payload["data"]
                    bvid = str(data.get("bvid") or ref_id or "")
                    title = clean_bilibili_title(str(data.get("title") or bvid))
                    artist = clean_bilibili_title(str((data.get("owner") or {}).get("name") or ""))
                    duration = parse_bilibili_duration(data.get("duration"))
                    cover = str(data.get("pic") or "")
                    pages = data.get("pages") or []
                    if isinstance(pages, list) and 1 <= page <= len(pages):
                        p_info = pages[page - 1]
                        part_title = clean_bilibili_title(str(p_info.get("part") or ""))
                        if len(pages) > 1 and part_title:
                            title = f"{title} [P{page} {part_title}]"
                        if p_info.get("duration"):
                            duration = parse_bilibili_duration(p_info.get("duration"))

                    track_id = f"{bvid}_p{page}" if page > 1 else bvid
                    page_suffix = f"?p={page}" if page > 1 else ""
                    return Track(
                        source=self.name,
                        track_id=track_id,
                        title=title,
                        artist=artist,
                        duration=duration,
                        webpage_url=f"https://www.bilibili.com/video/{bvid}{page_suffix}",
                        cover_url=cover,
                    )
            except Exception as exc:
                logger.warning("Bilibili view API lookup failed for %s: %s", ref_id, exc)

        # Fallback to yt-dlp metadata extraction
        return await asyncio.to_thread(self._extract_info_sync, resolved_url)

    def _extract_info_sync(self, url: str) -> Track | None:
        import yt_dlp  # type: ignore[import-untyped]

        opts = self._build_yt_dlp_opts(download=False)
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        if not isinstance(info, dict):
            return None
        track_id = str(info.get("id") or hashlib.sha1(url.encode("utf-8")).hexdigest()[:12])
        return Track(
            source=self.name,
            track_id=track_id,
            title=str(info.get("title") or track_id),
            artist=str(info.get("uploader") or ""),
            duration=parse_bilibili_duration(info.get("duration")),
            webpage_url=str(info.get("webpage_url") or url),
            cover_url=str(info.get("thumbnail") or ""),
        )

    async def ensure_downloaded(self, track: Track) -> Track:
        cache_key = f"{self.name}_{track.track_id}"
        lock = self._download_locks.setdefault(cache_key, asyncio.Lock())

        async with lock:
            existing = self.cache.find(cache_key)
            if existing is not None:
                track.local_path = existing
                track.mime_type = guess_audio_mime(existing)
                return track

            target_url = track.webpage_url or f"https://www.bilibili.com/video/{track.track_id}"
            out_tmpl = self.cache.output_template(cache_key)
            logger.info("Downloading Bilibili audio: %s (%s)", track.display_title, target_url)

            downloaded_path = await asyncio.to_thread(
                self._download_sync, target_url, out_tmpl, cache_key
            )
            track.local_path = downloaded_path
            track.mime_type = guess_audio_mime(downloaded_path)
            self.cache.evict_if_needed(keep=downloaded_path)
            return track

    def _download_sync(self, url: str, out_tmpl: str, cache_key: str) -> Path:
        import yt_dlp  # type: ignore[import-untyped]

        opts = self._build_yt_dlp_opts(download=True, outtmpl=out_tmpl)
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if isinstance(info, dict):
                # yt-dlp populates requested_downloads with final filepath
                req = info.get("requested_downloads")
                if isinstance(req, list) and req and req[0].get("filepath"):
                    p = Path(req[0]["filepath"])
                    if p.is_file():
                        return p
                prepared = Path(ydl.prepare_filename(info))
                if prepared.is_file():
                    return prepared

        found = self.cache.find(cache_key)
        if found is not None:
            return found
        raise RuntimeError(f"yt-dlp finished but audio file not found for {url}")

    def _build_yt_dlp_opts(self, *, download: bool, outtmpl: str = "") -> dict[str, Any]:
        headers = {
            "User-Agent": _DEFAULT_UA,
            "Referer": "https://www.bilibili.com/",
        }
        if self.config.sessdata:
            cookie_parts = [f"SESSDATA={self.config.sessdata}"]
            if self._buvid3:
                cookie_parts.append(f"buvid3={self._buvid3}")
            headers["Cookie"] = "; ".join(cookie_parts)

        opts: dict[str, Any] = {
            "format": self.config.yt_dlp_format,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "http_headers": headers,
            "retries": 3,
            "socket_timeout": 20,
            "skip_download": not download,
        }
        if outtmpl:
            opts["outtmpl"] = outtmpl
        return opts

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None
