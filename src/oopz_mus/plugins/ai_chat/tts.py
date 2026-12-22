"""Pluggable TTS synthesizers for AI voice replies (Edge-TTS, CosyVoice2 local clone & OpenAI Speech API)."""

from __future__ import annotations

import logging
import re
import secrets
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from typing import Any

from oopz_mus.config import AiConfig, AiTtsConfig, AiTtsVoicePreset, normalize_reply_language

logger = logging.getLogger(__name__)

_MARKDOWN_CLEAN_RE = re.compile(r"[`*_#>~\[\]]+")

_MIME_MAP = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "ogg": "audio/ogg",
    "opus": "audio/ogg",
    "aac": "audio/aac",
    "flac": "audio/flac",
}

_DEFAULT_COSYVOICE_URL = "http://172.17.0.1:9880/v1"

_DEFAULT_EDGE_VOICES_BY_LANG = {
    "zh": "zh-CN-XiaoxiaoNeural",
    "ja": "ja-JP-NanamiNeural",
    "en": "en-US-AriaNeural",
}


def prepare_tts_text(text: str, *, max_chars: int = 260, language: str = "zh") -> str:
    """Clean markdown symbols and cap length so voice replies stay crisp and natural."""
    lang = normalize_reply_language(language) or "zh"
    url_word = {"en": "link", "ja": "リンク"}.get(lang, "链接")
    end_punct = "." if lang == "en" else "。"
    cleaned = re.sub(r"https?://\S+", url_word, text or "")
    cleaned = _MARKDOWN_CLEAN_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip("，。！？,.!? ") + end_punct
    return cleaned


def _prune_tts_cache(output_dir: Path, *, keep: Path, max_files: int = 12) -> None:
    files = sorted(
        (p for p in output_dir.glob("tts_*") if p.is_file() and p != keep),
        key=lambda p: p.stat().st_mtime,
    )
    while len(files) >= max_files:
        oldest = files.pop(0)
        oldest.unlink(missing_ok=True)


class BaseTtsSynthesizer(ABC):
    """Abstract text-to-speech backend producing a temporary local audio file."""

    @property
    def active_voice(self) -> str:
        return ""

    @property
    def active_language(self) -> str:
        return "zh"

    def set_language(self, language: str) -> None:
        return None

    def list_voices(self) -> dict[str, str]:
        return {}

    def set_voice(self, voice_name: str) -> tuple[bool, str]:
        return False, "当前 TTS 后端不支持在线切换音色。"

    async def fetch_remote_voices(self) -> list[dict[str, Any]]:
        return []

    @property
    def supports_pcm_stream(self) -> bool:
        return False

    async def synthesize_pcm_stream(self, text: str) -> AsyncIterator[tuple[bytes, int]]:
        """Yield `(pcm16_le_mono_bytes, sample_rate)` chunks in real time when supported."""
        raise NotImplementedError("This TTS backend does not support PCM streaming")
        yield b"", 24000  # pragma: no cover

    @abstractmethod
    async def synthesize(self, text: str) -> tuple[Path, str]:
        """Synthesize text and return (audio_file_path, mime_type)."""

    async def close(self) -> None:
        """Optional cleanup."""


class EdgeTtsSynthesizer(BaseTtsSynthesizer):
    """Free neural Chinese/English TTS powered by `edge-tts`."""

    def __init__(self, tts_config: AiTtsConfig, *, output_dir: Path) -> None:
        self.config = tts_config
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._base_voice = (tts_config.voice or "zh-CN-XiaoxiaoNeural").strip()
        self._active_voice = self._base_voice
        self._language = "zh"

    @property
    def active_voice(self) -> str:
        return self._active_voice

    @property
    def active_language(self) -> str:
        return self._language

    def set_language(self, language: str) -> None:
        norm = normalize_reply_language(language)
        if not norm:
            return
        self._language = norm
        if self._active_voice.lower().startswith(f"{norm}-"):
            return
        if norm == "zh" and self._base_voice.lower().startswith("zh-"):
            self._active_voice = self._base_voice
        else:
            self._active_voice = _DEFAULT_EDGE_VOICES_BY_LANG[norm]

    def list_voices(self) -> dict[str, str]:
        return {
            key: (preset.label or preset.voice or key)
            for key, preset in self.config.voices.items()
        }

    def set_voice(self, voice_name: str) -> tuple[bool, str]:
        candidate = (voice_name or "").strip()
        if not candidate:
            return False, "请提供有效的音色名。"
        matched_key, preset = _lookup_voice_preset(self.config.voices, candidate)
        if preset is not None:
            self._active_voice = preset.voice or matched_key
            return True, f"已切换 Edge-TTS 音色为「{matched_key}」({self._active_voice})"
        self._active_voice = candidate
        return True, f"已切换 Edge-TTS 音色为「{self._active_voice}」"

    async def synthesize(self, text: str) -> tuple[Path, str]:
        try:
            import edge_tts  # type: ignore[import-untyped]
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Edge-TTS 需要安装 `edge-tts`（pip install edge-tts），或改用本地 CosyVoice2 / OpenAI 兼容 TTS 接口。"
            ) from exc

        spoken = prepare_tts_text(text, language=self._language)
        if not spoken:
            raise ValueError("TTS text is empty")

        out_path = self.output_dir / f"tts_{secrets.token_hex(8)}.mp3"
        communicator = edge_tts.Communicate(
            spoken,
            voice=self._active_voice or "zh-CN-XiaoxiaoNeural",
            rate=self.config.rate or "+0%",
        )
        await communicator.save(str(out_path))
        _prune_tts_cache(self.output_dir, keep=out_path)
        return out_path, "audio/mpeg"


class OpenAiTtsSynthesizer(BaseTtsSynthesizer):
    """OpenAI-compatible `/audio/speech` TTS API client."""

    def __init__(self, ai_config: AiConfig, *, output_dir: Path) -> None:
        self.ai_config = ai_config
        self.tts_config = ai_config.tts
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._active_voice = (ai_config.tts.voice or "alloy").strip()
        self._language = normalize_reply_language(ai_config.reply_language) or "zh"
        self._session: Any = None

    @property
    def active_voice(self) -> str:
        return self._active_voice

    @property
    def active_language(self) -> str:
        return self._language

    def set_language(self, language: str) -> None:
        if norm := normalize_reply_language(language):
            self._language = norm

    def list_voices(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for key, preset in self.tts_config.voices.items():
            desc = preset.label or preset.instruct or preset.voice or key
            out[key] = desc
        return out

    def _resolve_preset(self, name: str) -> tuple[str, AiTtsVoicePreset | None]:
        return _lookup_voice_preset(self.tts_config.voices, name)

    def set_voice(self, voice_name: str) -> tuple[bool, str]:
        candidate = (voice_name or "").strip()
        if not candidate:
            return False, "请提供有效的音色名。"
        matched_key, preset = self._resolve_preset(candidate)
        if preset is not None:
            self._active_voice = matched_key
            label = f"（{preset.label}）" if preset.label else ""
            return True, f"已切换音色预设为「{matched_key}」{label}"
        self._active_voice = candidate
        return True, f"已切换音色为「{self._active_voice}」"

    def _resolve_base_url(self) -> str:
        return (self.tts_config.api_base_url or self.ai_config.api_base_url).rstrip("/")

    def _resolve_api_key(self) -> str:
        return self.tts_config.api_key or self.ai_config.api_key

    def _resolve_model(self) -> str:
        return self.tts_config.model or "tts-1"

    def _resolve_format(self) -> str:
        return (self.tts_config.response_format or "mp3").lower()

    def build_speech_request(self, text: str) -> tuple[str, dict[str, str], dict[str, Any], str]:
        """Build `(url, headers, payload, ext)` for `/audio/speech`."""
        spoken = prepare_tts_text(text, language=self._language)
        if not spoken:
            raise ValueError("TTS text is empty")

        _, preset = self._resolve_preset(self._active_voice)
        voice = (preset.voice if preset and preset.voice else self._active_voice) or "alloy"
        instruct = (preset.instruct if preset and preset.instruct else self.tts_config.instruct).strip()
        speed = (
            preset.speed
            if (preset is not None and abs(preset.speed - 1.0) > 1e-3)
            else self.tts_config.speed
        )
        ref_audio = (preset.ref_audio if preset and preset.ref_audio else self.tts_config.ref_audio).strip()
        ref_text = (preset.ref_text if preset and preset.ref_text else self.tts_config.ref_text).strip()

        base_url = self._resolve_base_url()
        api_key = self._resolve_api_key()
        fmt = self._resolve_format()
        model = self._resolve_model()
        url = f"{base_url}/audio/speech"

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "model": model,
            "input": spoken,
            "voice": voice,
            "response_format": fmt,
        }
        if abs(speed - 1.0) > 1e-3:
            payload["speed"] = round(speed, 3)
        if instruct:
            payload["instruct"] = instruct
        if ref_audio:
            payload["ref_audio"] = ref_audio
        if ref_text:
            payload["ref_text"] = ref_text

        ext = fmt if fmt in _MIME_MAP else "mp3"
        return url, headers, payload, ext

    async def _get_session(self) -> Any:
        import aiohttp

        if self._session is None or self._session.closed:
            timeout_val = max(5.0, float(self.tts_config.timeout_seconds))
            timeout = aiohttp.ClientTimeout(total=timeout_val)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def synthesize(self, text: str) -> tuple[Path, str]:
        url, headers, payload, ext = self.build_speech_request(text)
        session = await self._get_session()
        async with session.post(url, json=payload, headers=headers) as resp:
            if resp.status >= 400:
                err_txt = await resp.text()
                raise RuntimeError(f"TTS API HTTP {resp.status}: {err_txt[:200]}")
            audio_bytes = await resp.read()

        out_path = self.output_dir / f"tts_{secrets.token_hex(8)}.{ext}"
        out_path.write_bytes(audio_bytes)
        _prune_tts_cache(self.output_dir, keep=out_path)
        return out_path, _MIME_MAP.get(ext, "audio/mpeg")

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None


class CosyVoiceTtsSynthesizer(OpenAiTtsSynthesizer):
    """Local GPU CosyVoice 2-0.5B voice cloning HTTP client (`scripts/local_cosyvoice_server.py`)."""

    def __init__(self, ai_config: AiConfig, *, output_dir: Path) -> None:
        super().__init__(ai_config, output_dir=output_dir)
        self._active_voice = (ai_config.tts.voice or "default").strip()

    def _resolve_base_url(self) -> str:
        # Never fall back to DeepSeek/LLM `ai.api_base_url`.
        return (self.tts_config.api_base_url or _DEFAULT_COSYVOICE_URL).rstrip("/")

    def _resolve_api_key(self) -> str:
        # Never forward the LLM API key to a local TTS server.
        return self.tts_config.api_key

    def _resolve_model(self) -> str:
        if self.tts_config.model and self.tts_config.model != "tts-1":
            return self.tts_config.model
        return "cosyvoice2"

    def _resolve_format(self) -> str:
        return (self.tts_config.response_format or "wav").lower()

    @property
    def supports_pcm_stream(self) -> bool:
        return True

    def build_speech_request(self, text: str) -> tuple[str, dict[str, str], dict[str, Any], str]:
        url, headers, payload, ext = super().build_speech_request(text)
        if self._language:
            payload["language"] = self._language
        return url, headers, payload, ext

    async def synthesize_pcm_stream(self, text: str) -> AsyncIterator[tuple[bytes, int]]:
        """Stream mono 16-bit PCM chunks from local CosyVoice2 (`stream=True`) for minimal first-audio latency."""
        url, headers, payload, _ = self.build_speech_request(text)
        payload["stream"] = True
        payload["response_format"] = "pcm"

        session = await self._get_session()
        async with session.post(url, json=payload, headers=headers) as resp:
            if resp.status >= 400:
                err_txt = await resp.text()
                raise RuntimeError(f"CosyVoice streaming HTTP {resp.status}: {err_txt[:200]}")

            content_type = (resp.headers.get("Content-Type") or "").lower()
            if "audio/pcm" not in content_type and "octet-stream" not in content_type:
                raise RuntimeError(
                    f"CosyVoice server returned non-PCM content-type ({content_type}); "
                    "please update local_cosyvoice_server.py for streaming PCM support"
                )

            try:
                sample_rate = max(8000, int(resp.headers.get("X-Sample-Rate") or "24000"))
            except ValueError:
                sample_rate = 24000

            # Flush even-byte aligned chunks (min ~80ms per bridge IPC call to keep overhead tiny)
            min_chunk_bytes = max(3200, int(sample_rate * 2 * 0.08))
            buf = bytearray()
            emitted_any = False

            async for raw in resp.content.iter_any():
                if not raw:
                    continue
                buf.extend(raw)
                # Flush first chunk as soon as >= 40ms arrives for fastest possible speech onset
                threshold = min_chunk_bytes // 2 if not emitted_any else min_chunk_bytes
                if len(buf) >= threshold:
                    even_len = len(buf) & ~1
                    if even_len > 0:
                        emitted_any = True
                        yield bytes(buf[:even_len]), sample_rate
                        del buf[:even_len]

            even_len = len(buf) & ~1
            if even_len > 0:
                emitted_any = True
                yield bytes(buf[:even_len]), sample_rate

            if not emitted_any:
                raise RuntimeError("CosyVoice streaming returned empty PCM audio")

    def set_voice(self, voice_name: str) -> tuple[bool, str]:
        candidate = (voice_name or "").strip()
        if not candidate:
            return False, "请提供有效的音色名。"
        matched_key, preset = self._resolve_preset(candidate)
        if preset is not None:
            self._active_voice = matched_key
            instruct = (preset.instruct or self.tts_config.instruct).strip()
            detail = f"｜语气指令：{instruct}" if instruct else ""
            return True, f"已切换克隆音色为「{matched_key}」{detail}"
        self._active_voice = candidate
        instruct = self.tts_config.instruct.strip()
        detail = f"｜默认语气：{instruct}" if instruct else ""
        return True, f"已切换克隆音色为「{self._active_voice}」{detail}"

    async def fetch_remote_voices(self) -> list[dict[str, Any]]:
        import aiohttp

        base_url = self._resolve_base_url()
        url = f"{base_url}/voices"
        headers: dict[str, str] = {}
        api_key = self._resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            session = await self._get_session()
            timeout = aiohttp.ClientTimeout(total=3.0)
            async with session.get(url, headers=headers, timeout=timeout) as resp:
                if resp.status >= 400:
                    return []
                data = await resp.json(content_type=None)
        except Exception:
            return []

        items = data.get("voices") if isinstance(data, dict) else data
        if not isinstance(items, list):
            return []
        result: list[dict[str, Any]] = []
        for item in items:
            if isinstance(item, dict) and item.get("id"):
                result.append(item)
            elif isinstance(item, str) and item.strip():
                result.append({"id": item.strip()})
        return result


class FallbackTtsSynthesizer(BaseTtsSynthesizer):
    """Wraps a primary TTS backend and falls back cleanly to Edge-TTS if offline/errors occur."""

    def __init__(
        self,
        primary: BaseTtsSynthesizer,
        fallback: BaseTtsSynthesizer,
        *,
        primary_label: str = "primary",
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.primary_label = primary_label

    @property
    def active_voice(self) -> str:
        return self.primary.active_voice

    @property
    def active_language(self) -> str:
        return self.primary.active_language

    def set_language(self, language: str) -> None:
        self.primary.set_language(language)
        self.fallback.set_language(language)

    def list_voices(self) -> dict[str, str]:
        return self.primary.list_voices()

    def set_voice(self, voice_name: str) -> tuple[bool, str]:
        return self.primary.set_voice(voice_name)

    async def fetch_remote_voices(self) -> list[dict[str, Any]]:
        return await self.primary.fetch_remote_voices()

    @property
    def supports_pcm_stream(self) -> bool:
        return self.primary.supports_pcm_stream

    async def synthesize_pcm_stream(self, text: str) -> AsyncIterator[tuple[bytes, int]]:
        async for chunk in self.primary.synthesize_pcm_stream(text):
            yield chunk

    async def synthesize(self, text: str) -> tuple[Path, str]:
        try:
            return await self.primary.synthesize(text)
        except Exception as exc:
            logger.warning(
                "Primary TTS (%s) failed (%s); falling back to Edge-TTS",
                self.primary_label,
                exc,
            )
            return await self.fallback.synthesize(text)

    async def close(self) -> None:
        try:
            await self.primary.close()
        finally:
            await self.fallback.close()


def _lookup_voice_preset(
    voices: dict[str, AiTtsVoicePreset],
    name: str,
) -> tuple[str, AiTtsVoicePreset | None]:
    if not name or not voices:
        return name, None
    if name in voices:
        return name, voices[name]
    low = name.lower()
    for key, preset in voices.items():
        if key.lower() == low:
            return key, preset
    return name, None


def create_tts_synthesizer(ai_config: AiConfig, *, cache_root: str | Path) -> BaseTtsSynthesizer | None:
    if not ai_config.tts.enabled or ai_config.tts.backend == "none":
        return None
    out_dir = Path(cache_root) / "tts"
    backend = (ai_config.tts.backend or "edge").strip().lower()

    if backend == "edge":
        synth: BaseTtsSynthesizer = EdgeTtsSynthesizer(ai_config.tts, output_dir=out_dir)
        synth.set_language(ai_config.reply_language)
        return synth

    if backend in {"cosyvoice", "cosyvoice2", "local_clone"}:
        primary: BaseTtsSynthesizer = CosyVoiceTtsSynthesizer(ai_config, output_dir=out_dir)
    elif backend == "openai":
        primary = OpenAiTtsSynthesizer(ai_config, output_dir=out_dir)
    else:
        logger.warning("Unknown AI TTS backend %r; TTS disabled.", ai_config.tts.backend)
        return None

    if ai_config.tts.fallback_to_edge:
        edge_cfg = replace(
            ai_config.tts,
            voice=ai_config.tts.fallback_edge_voice or "zh-CN-XiaoxiaoNeural",
        )
        fallback = EdgeTtsSynthesizer(edge_cfg, output_dir=out_dir)
        wrapped = FallbackTtsSynthesizer(primary, fallback, primary_label=backend)
        wrapped.set_language(ai_config.reply_language)
        return wrapped

    primary.set_language(ai_config.reply_language)
    return primary
