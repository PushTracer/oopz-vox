"""OpenAI-compatible async LLM client with per-session conversation memory."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import AsyncIterator
from typing import Any

from oopz_mus.config import AiConfig

logger = logging.getLogger(__name__)


class BaseLlmClient(ABC):
    """Abstract async chat completion client."""

    @abstractmethod
    async def chat(self, messages: list[dict[str, str]]) -> str:
        """Send chat messages and return assistant reply text."""

    async def chat_stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        """Yield incremental assistant text deltas (defaults to single-shot `chat()`)."""
        full = await self.chat(messages)
        if full:
            yield full

    async def close(self) -> None:
        """Release underlying HTTP resources."""


def _flatten_content_field(raw_content: Any) -> str:
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "".join(parts)
    return ""


def extract_message_content(choice: dict[str, Any]) -> str:
    """Extract assistant reply text from an OpenAI-compatible choice object."""
    message = choice.get("message") or {}
    raw_content = message.get("content")
    if isinstance(raw_content, str):
        return raw_content.strip()
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item.strip())
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt.strip())
        return "\n".join(parts).strip()
    return ""


def parse_sse_delta(payload: dict[str, Any]) -> tuple[str, str, bool]:
    """Extract `(delta_text, finish_reason, has_reasoning)` from one OpenAI SSE JSON chunk."""
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return "", "", False
    choice0 = choices[0]
    delta = choice0.get("delta") or choice0.get("message") or {}
    text = _flatten_content_field(delta.get("content"))
    finish_reason = str(choice0.get("finish_reason") or "")
    has_reasoning = bool(delta.get("reasoning_content") or delta.get("reasoning"))
    return text, finish_reason, has_reasoning


class OpenAiCompatLlmClient(BaseLlmClient):
    """Works with DeepSeek, OpenAI, Moonshot/Kimi, Qwen, SiliconFlow, Ollama, OneAPI, etc."""

    def __init__(self, config: AiConfig) -> None:
        self.config = config
        self._session: Any = None

    async def _get_session(self) -> Any:
        import aiohttp

        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def _post_completion(
        self,
        url: str,
        headers: dict[str, str],
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
    ) -> dict[str, Any]:
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        session = await self._get_session()
        async with session.post(url, json=payload, headers=headers) as resp:
            body_text = await resp.text()
            if resp.status >= 400:
                raise RuntimeError(f"AI API HTTP {resp.status}: {body_text[:240]}")
            return await resp.json(content_type=None)

    async def chat(self, messages: list[dict[str, str]]) -> str:
        if not self.config.api_key and "localhost" not in self.config.api_base_url and "127.0.0.1" not in self.config.api_base_url:
            raise RuntimeError("AI_API_KEY 未配置，请在 .env 或 config.yaml 的 ai.api_key 中填入密钥。")

        url = f"{self.config.api_base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        data = await self._post_completion(
            url, headers, messages, max_tokens=self.config.max_tokens
        )
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise RuntimeError(f"AI API 返回格式异常: {str(data)[:200]}")

        choice0 = choices[0]
        content = extract_message_content(choice0)
        if content:
            return content

        finish_reason = str(choice0.get("finish_reason") or "")
        message0 = choice0.get("message") or {}
        has_reasoning = bool(message0.get("reasoning_content") or message0.get("reasoning"))
        logger.warning(
            "AI API returned empty content (model=%s, finish_reason=%r, has_reasoning=%s, usage=%s, choice=%s)",
            self.config.model,
            finish_reason,
            has_reasoning,
            data.get("usage"),
            str(choice0)[:300],
        )

        # Some thinking/reasoning models (e.g. *-flash / *-r1) spend all max_tokens on
        # reasoning_content and leave content empty. Retry once with a larger token budget.
        if finish_reason == "length" and has_reasoning:
            retry_tokens = max(int(self.config.max_tokens) * 3, 1536)
            logger.info(
                "Retrying AI completion with larger max_tokens=%d after reasoning truncation",
                retry_tokens,
            )
            data = await self._post_completion(url, headers, messages, max_tokens=retry_tokens)
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                content = extract_message_content(choices[0])
                if content:
                    return content
                finish_reason = str(choices[0].get("finish_reason") or finish_reason)

        suffix = f" (finish_reason={finish_reason})" if finish_reason else ""
        raise RuntimeError(f"AI API 返回内容为空{suffix}")

    async def chat_stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        """Stream assistant reply deltas via OpenAI-compatible SSE (`stream=True`)."""
        if not self.config.api_key and "localhost" not in self.config.api_base_url and "127.0.0.1" not in self.config.api_base_url:
            raise RuntimeError("AI_API_KEY 未配置，请在 .env 或 config.yaml 的 ai.api_key 中填入密钥。")

        url = f"{self.config.api_base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": True,
        }

        emitted_any = False
        finish_reason = ""
        saw_reasoning = False

        session = await self._get_session()
        async with session.post(url, json=payload, headers=headers) as resp:
            if resp.status >= 400:
                body_text = await resp.text()
                raise RuntimeError(f"AI API HTTP {resp.status}: {body_text[:240]}")

            content_type = (resp.headers.get("Content-Type") or "").lower()
            # Graceful fallback if proxy ignores stream=True and returns plain JSON
            if "application/json" in content_type and "event-stream" not in content_type:
                data = await resp.json(content_type=None)
                choices = data.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    full = extract_message_content(choices[0])
                    if full:
                        yield full
                        return
                    finish_reason = str(choices[0].get("finish_reason") or "")
                    msg0 = choices[0].get("message") or {}
                    saw_reasoning = bool(msg0.get("reasoning_content") or msg0.get("reasoning"))
            else:
                buf = ""
                async for raw_chunk in resp.content.iter_any():
                    if not raw_chunk:
                        continue
                    buf += raw_chunk.decode("utf-8", errors="ignore")
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        stripped = line.strip()
                        if not stripped or stripped.startswith(":"):
                            continue
                        if not stripped.startswith("data:"):
                            continue
                        data_str = stripped[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            chunk_obj = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        delta_text, fr, has_r = parse_sse_delta(chunk_obj)
                        if fr:
                            finish_reason = fr
                        if has_r:
                            saw_reasoning = True
                        if delta_text:
                            emitted_any = True
                            yield delta_text

        if not emitted_any:
            if finish_reason == "length" and saw_reasoning:
                logger.info("SSE stream truncated by reasoning tokens; falling back to higher-budget chat()")
                full = await self.chat(messages)
                if full:
                    yield full
                    return
            suffix = f" (finish_reason={finish_reason})" if finish_reason else ""
            raise RuntimeError(f"AI API 返回内容为空{suffix}")

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None


class ConversationMemory:
    """Bounded per-scope multi-turn chat history."""

    def __init__(self, *, max_turns: int = 8) -> None:
        self.max_turns = max(0, int(max_turns))
        self._store: dict[str, deque[dict[str, str]]] = {}

    def build_messages(self, scope_key: str, system_prompt: str, user_text: str) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if self.max_turns > 0:
            history = self._store.get(scope_key)
            if history:
                messages.extend(history)
        messages.append({"role": "user", "content": user_text})
        return messages

    def record_turn(self, scope_key: str, user_text: str, assistant_text: str) -> None:
        if self.max_turns <= 0:
            return
        buf = self._store.get(scope_key)
        if buf is None:
            buf = deque(maxlen=self.max_turns * 2)
            self._store[scope_key] = buf
        buf.append({"role": "user", "content": user_text})
        buf.append({"role": "assistant", "content": assistant_text})

    def clear(self, scope_key: str) -> None:
        self._store.pop(scope_key, None)

    def clear_all(self) -> None:
        self._store.clear()

    def last_turn_text(self, scope_key: str) -> str:
        """Return concatenated text of the most recent turn in `scope_key` (or empty string)."""
        buf = self._store.get(scope_key)
        if not buf:
            return ""
        recent = list(buf)[-2:]
        return " ".join(str(m.get("content") or "") for m in recent)
