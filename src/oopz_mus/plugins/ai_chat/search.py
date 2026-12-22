"""Pluggable China-friendly async web search for AI meme/slang & real-time knowledge retrieval.

Supports:
- `bocha`: Bocha AI Web Search API (https://api.bochaai.com/v1/web-search) when `api_key` is set
- `tavily`: Tavily Search API (https://api.tavily.com/search) when `api_key` is set
- `bing_cn`: Zero-key China-accessible Bing CN search (https://cn.bing.com/search)
- `moegirl` / `baike`: Zero-key anime/meme/encyclopedia API fallback for ACG & Chinese slang queries
"""

from __future__ import annotations

import html
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote_plus

from oopz_mus.config import AiSearchConfig

logger = logging.getLogger(__name__)

_CST = timezone(timedelta(hours=8))

_EXPLICIT_SEARCH_RE = re.compile(
    r"^(?:帮我|请你?|麻烦|快|去)?(?:联网|上网)?(?:查一下|查一查|查下|查查|搜一下|搜一搜|搜下|搜搜|搜索|百度一下|百度|谷歌|查询|查|搜|search\s+for|search|google|調べ(?:て)?)\s*[:：]?\s*",
    flags=re.IGNORECASE,
)

_AUTO_SEARCH_TRIGGERS = (
    # Memes, internet slang, ACG, pop culture
    "什么梗",
    "啥梗",
    "热梗",
    "烂梗",
    "玩梗",
    "出处",
    "典故",
    "什么意思",
    "啥意思",
    "啥玩意",
    "是什么",
    "是谁",
    "谁是",
    "哪部",
    "什么番",
    "什么动漫",
    "什么游戏",
    "什么歌",
    "抽象",
    "二创",
    "鬼畜",
    "联动",
    "塌房",
    "吃瓜",
    "meme",
    "slang",
    "what is",
    "who is",
    "何のネタ",
    "どういう意味",
    # Real-time, news, updates, versions, prices, weather
    "今天",
    "昨天",
    "前天",
    "最近",
    "最新",
    "今年",
    "目前",
    "新出",
    "新闻",
    "热搜",
    "版本",
    "更新",
    "补丁",
    "公告",
    "上线",
    "发售",
    "发布",
    "比分",
    "赛果",
    "比赛",
    "冠军",
    "排名",
    "排行",
    "攻略",
    "强度",
    "配装",
    "天气",
    "汇率",
    "股价",
    "多少钱",
    "价格",
    "2025",
    "2026",
    "2027",
)

_CASUAL_SKIP_EXACT = frozenset(
    {
        "你好",
        "您好",
        "嗨",
        "哈喽",
        "在吗",
        "在不在",
        "早上好",
        "中午好",
        "晚上好",
        "晚安",
        "谢谢",
        "没事",
        "没什么",
        "不用了",
        "好的",
        "嗯",
        "哦",
        "hello",
        "hi",
        "hey",
        "thanks",
        "こんにちは",
        "おはよう",
        "こんばんは",
        "ありがとう",
    }
)

_MEME_HINT_WORDS = ("梗", "意思", "出处", "抽象", "二创", "动漫", "番", "角色", "魔法", "洛琪希", "无职", "meme")

_BLOCK_TAG_RE = re.compile(r"</?(?:br|p|div|li|tr|h[1-6])\b[^>]*>", flags=re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_BING_ALGO_RE = re.compile(r'<li[^>]*class="[^"]*\bb_algo\b[^"]*"[^>]*>(.*?)</li>', flags=re.DOTALL | re.IGNORECASE)
_BING_TITLE_RE = re.compile(r'<h2[^>]*>.*?<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', flags=re.DOTALL | re.IGNORECASE)
_BING_P_RE = re.compile(r"<p[^>]*>(.*?)</p>", flags=re.DOTALL | re.IGNORECASE)
_BING_SNIPPET_FALLBACK_RE = re.compile(
    r'<div[^>]*class="[^"]*(?:b_caption|b_lineclamp|b_paractl)[^"]*"[^>]*>(.*?)</div>',
    flags=re.DOTALL | re.IGNORECASE,
)
_BING_INSTANT_RE = re.compile(
    r'<div[^>]*class="[^"]*(?:rwrl|b_focusTextMedium|b_focusTextSmall|b_entityTP)[^"]*"[^>]*>(.*?)</div>',
    flags=re.DOTALL | re.IGNORECASE,
)


@dataclass(slots=True)
class SearchResult:
    title: str
    snippet: str
    url: str = ""
    source: str = ""


def _strip_html(raw: str) -> str:
    text = _BLOCK_TAG_RE.sub(" ", raw or "")
    text = _HTML_TAG_RE.sub("", text)
    text = html.unescape(text)
    return _WS_RE.sub(" ", text).strip()


def clean_search_query(prompt: str) -> str:
    """Turn a spoken/chat question into a concise search query."""
    q = (prompt or "").strip()
    q = _EXPLICIT_SEARCH_RE.sub("", q).strip()
    q = re.sub(r"^(?:请问|你知道|你懂|告诉我|跟我说说|说说|解释一下|科普一下)\s*", "", q)
    q = q.strip(" ，,。！？!?:：~～\"'“”")
    q = re.sub(r"(?:吗|呢|呀|啊|吧)$", "", q).strip()
    return q[:80]


def normalize_search_mode(raw: str) -> str | None:
    token = (raw or "").strip().lower()
    if token in {"auto", "smart", "自动", "智能"}:
        return "auto"
    if token in {"on", "always", "all", "开启", "开", "始终", "总是", "全开"}:
        return "always"
    if token in {"off", "disable", "disabled", "none", "关闭", "关", "停用"}:
        return "off"
    return None


def should_trigger_web_search(user_prompt: str, *, mode: str = "auto") -> tuple[bool, str]:
    """Decide whether `user_prompt` needs live web search and return `(should_search, query)`."""
    eff_mode = normalize_search_mode(mode) or "auto"
    if eff_mode == "off":
        return False, ""

    raw = (user_prompt or "").strip()
    if not raw:
        return False, ""

    compact = re.sub(r"[\s，,。！？!?.~～]+", "", raw).lower()
    if compact in _CASUAL_SKIP_EXACT or len(compact) < 2:
        return False, ""

    # Explicit search command always triggers in both `auto` and `always` modes
    if _EXPLICIT_SEARCH_RE.search(raw):
        query = clean_search_query(raw)
        return (bool(query), query)

    if eff_mode == "always":
        if len(compact) < 3:
            return False, ""
        query = clean_search_query(raw)
        return (bool(query), query)

    # Smart `auto` mode: trigger on meme/slang, realtime/news, or explicit factual questions
    low = raw.lower()
    if any(kw in low for kw in _AUTO_SEARCH_TRIGGERS):
        query = clean_search_query(raw)
        return (bool(query), query)

    return False, ""


def parse_bing_cn_html(page_html: str, *, max_results: int = 4) -> list[SearchResult]:
    """Parse Bing CN HTML result blocks using stdlib regex (zero BeautifulSoup dependency)."""
    results: list[SearchResult] = []
    if not page_html:
        return results

    # 1. Capture instant answer / knowledge card snippet if available
    for m in _BING_INSTANT_RE.finditer(page_html):
        text = _strip_html(m.group(1))
        if 15 <= len(text) <= 320:
            results.append(SearchResult(title="百科/精选摘要", snippet=text[:240], source="bing_cn"))
            break

    # 2. Capture organic `li.b_algo` results
    for block_match in _BING_ALGO_RE.finditer(page_html):
        if len(results) >= max_results:
            break
        block = block_match.group(1)
        t_match = _BING_TITLE_RE.search(block)
        if not t_match:
            continue
        url = html.unescape(t_match.group(1)).strip()
        title = _strip_html(t_match.group(2))
        if not title:
            continue

        snippet = ""
        p_match = _BING_P_RE.search(block)
        if p_match:
            snippet = _strip_html(p_match.group(1))
        if not snippet:
            fb_match = _BING_SNIPPET_FALLBACK_RE.search(block)
            if fb_match:
                snippet = _strip_html(fb_match.group(1))
        if not snippet:
            continue

        # Remove noisy Bing date/prefix artifacts
        snippet = re.sub(r"^(?:网页|WEB)\s*", "", snippet).strip()
        results.append(
            SearchResult(
                title=title[:80],
                snippet=snippet[:240],
                url=url,
                source="bing_cn",
            )
        )

    return results[:max_results]


def parse_moegirl_search_json(data: Any, *, max_results: int = 3) -> list[SearchResult]:
    """Parse MediaWiki `action=query&list=search` JSON (e.g. Moegirlpedia)."""
    if not isinstance(data, dict):
        return []
    items = (data.get("query") or {}).get("search") or []
    if not isinstance(items, list):
        return []
    out: list[SearchResult] = []
    for item in items:
        if len(out) >= max_results or not isinstance(item, dict):
            break
        title = _strip_html(str(item.get("title") or ""))
        snippet = _strip_html(str(item.get("snippet") or ""))
        if title and snippet:
            out.append(SearchResult(title=title[:80], snippet=snippet[:220], source="moegirl"))
    return out


def format_search_context(query: str, results: list[SearchResult], *, now_str: str | None = None) -> str:
    """Format search snippets into a concise system/context block for the LLM."""
    if not results:
        return ""
    ts = now_str or datetime.now(_CST).strftime("%Y-%m-%d %H:%M (UTC+8)")
    lines = [
        f"【联网实时检索参考｜查询：{query}｜当前时间：{ts}】",
        "以下为刚检索到的最新网络资料与热梗解释，请结合你当前的人格与指定回复语言自然消化并回答（严禁照搬网址或念出“根据搜索结果”）：",
    ]
    for idx, item in enumerate(results, 1):
        lines.append(f"{idx}. {item.title}：{item.snippet}")
    return "\n".join(lines)


class WebSearcher:
    """Async plug-in web searcher with short TTL cache and China-direct fallbacks."""

    def __init__(self, config: AiSearchConfig) -> None:
        self.config = config
        self._session: Any = None
        self._cache: dict[str, tuple[float, list[SearchResult]]] = {}
        self._cache_ttl = 300.0

    async def _get_session(self) -> Any:
        import aiohttp

        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=max(2.0, float(self.config.timeout_seconds)))
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def search(self, query: str, *, max_results: int | None = None) -> list[SearchResult]:
        q = (query or "").strip()
        if not q:
            return []
        limit = max(1, min(6, int(max_results or self.config.max_results or 4)))

        now = time.monotonic()
        cached = self._cache.get(q.lower())
        if cached is not None and (now - cached[0]) <= self._cache_ttl:
            return cached[1][:limit]

        provider = (self.config.provider or "auto").strip().lower()
        results: list[SearchResult] = []

        if provider == "bocha":
            results = await self._search_bocha(q, limit)
        elif provider == "tavily":
            results = await self._search_tavily(q, limit)
        elif provider == "bing_cn":
            results = await self._search_bing_cn(q, limit)
        elif provider == "moegirl":
            results = await self._search_moegirl(q, limit)
        else:
            # Auto chain: configured paid/AI API first -> zero-key Bing CN -> Moegirl/Baike fallback
            if self.config.api_key:
                key = self.config.api_key.strip()
                base = (self.config.api_base_url or "").lower()
                if "tavily" in base or key.startswith("tvly-"):
                    results = await self._search_tavily(q, limit)
                else:
                    results = await self._search_bocha(q, limit)
            if not results:
                results = await self._search_bing_cn(q, limit)
            if not results or (len(results) < 2 and any(k in q.lower() for k in _MEME_HINT_WORDS)):
                extra = await self._search_moegirl(q, max(1, limit - len(results)))
                if extra:
                    results.extend(extra)

        if results:
            if len(self._cache) > 128:
                oldest_key = min(self._cache, key=lambda k: self._cache[k][0])
                self._cache.pop(oldest_key, None)
            self._cache[q.lower()] = (now, results[:limit])
        return results[:limit]

    async def _search_bocha(self, query: str, limit: int) -> list[SearchResult]:
        api_key = self.config.api_key.strip()
        if not api_key:
            return []
        url = (self.config.api_base_url or "https://api.bochaai.com/v1/web-search").strip()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "query": query,
            "summary": True,
            "count": limit,
        }
        try:
            session = await self._get_session()
            async with session.post(url, json=payload, headers=headers) as resp:
                if resp.status >= 400:
                    logger.debug("Bocha search HTTP %s", resp.status)
                    return []
                data = await resp.json(content_type=None)
        except Exception as exc:
            logger.debug("Bocha search failed: %s", exc)
            return []

        web_pages = ((data.get("data") or {}).get("webPages") or {}).get("value") or []
        out: list[SearchResult] = []
        for item in web_pages:
            if len(out) >= limit or not isinstance(item, dict):
                break
            title = str(item.get("name") or "").strip()
            snippet = str(item.get("summary") or item.get("snippet") or "").strip()
            link = str(item.get("url") or "").strip()
            if title and snippet:
                out.append(SearchResult(title=title[:80], snippet=snippet[:260], url=link, source="bocha"))
        return out

    async def _search_tavily(self, query: str, limit: int) -> list[SearchResult]:
        api_key = self.config.api_key.strip()
        if not api_key:
            return []
        url = (self.config.api_base_url or "https://api.tavily.com/search").strip()
        payload = {
            "api_key": api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": limit,
            "include_answer": True,
        }
        try:
            session = await self._get_session()
            async with session.post(url, json=payload) as resp:
                if resp.status >= 400:
                    logger.debug("Tavily search HTTP %s", resp.status)
                    return []
                data = await resp.json(content_type=None)
        except Exception as exc:
            logger.debug("Tavily search failed: %s", exc)
            return []

        out: list[SearchResult] = []
        answer = str(data.get("answer") or "").strip()
        if answer:
            out.append(SearchResult(title="AI 实时总结", snippet=answer[:260], source="tavily"))
        for item in data.get("results") or []:
            if len(out) >= limit or not isinstance(item, dict):
                break
            title = str(item.get("title") or "").strip()
            snippet = str(item.get("content") or "").strip()
            link = str(item.get("url") or "").strip()
            if title and snippet:
                out.append(SearchResult(title=title[:80], snippet=snippet[:240], url=link, source="tavily"))
        return out

    async def _search_bing_cn(self, query: str, limit: int) -> list[SearchResult]:
        url = f"https://cn.bing.com/search?q={quote_plus(query)}&mkt=zh-CN&setlang=zh-Hans&ensearch=0"
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.5",
        }
        try:
            session = await self._get_session()
            async with session.get(url, headers=headers) as resp:
                if resp.status >= 400:
                    logger.debug("Bing CN search HTTP %s", resp.status)
                    return []
                page_html = await resp.text(errors="ignore")
        except Exception as exc:
            logger.debug("Bing CN search failed: %s", exc)
            return []

        return parse_bing_cn_html(page_html, max_results=limit)

    async def _search_moegirl(self, query: str, limit: int) -> list[SearchResult]:
        # Clean meme/question suffixes so MediaWiki search hits exact ACG/slang entries
        clean_q = re.sub(r"(?:是什么梗|什么梗|啥梗|是什么|是谁|什么意思|啥意思)$", "", query).strip() or query
        url = (
            "https://zh.moegirl.org.cn/api.php?action=query&list=search"
            f"&srsearch={quote_plus(clean_q)}&srlimit={limit}&utf8=1&format=json"
        )
        headers = {
            "User-Agent": "oopz-mus-bot/1.0 (https://github.com)",
            "Accept": "application/json",
        }
        try:
            session = await self._get_session()
            async with session.get(url, headers=headers) as resp:
                if resp.status >= 400:
                    return []
                data = await resp.json(content_type=None)
        except Exception as exc:
            logger.debug("Moegirl search failed: %s", exc)
            return []

        return parse_moegirl_search_json(data, max_results=limit)

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None
