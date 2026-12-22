"""Persistent JSON store for runtime AI persona, wake words, language, and active voice."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from oopz_mus.config import normalize_reply_language

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class AiRuntimeSettings:
    """Optional runtime overrides applied on top of `config.yaml`."""

    system_prompt: str | None = None
    voice_wake_words: list[str] | None = None
    reply_language: str | None = None
    active_voice: str | None = None
    followup_seconds: float | None = None
    asr_corrections: dict[str, str] | None = None
    search_mode: str | None = None
    model: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.system_prompt is not None:
            payload["system_prompt"] = self.system_prompt
        if self.voice_wake_words is not None:
            payload["voice_wake_words"] = list(self.voice_wake_words)
        if self.reply_language is not None:
            payload["reply_language"] = self.reply_language
        if self.active_voice is not None:
            payload["active_voice"] = self.active_voice
        if self.followup_seconds is not None:
            payload["followup_seconds"] = float(self.followup_seconds)
        if self.asr_corrections:
            payload["asr_corrections"] = dict(self.asr_corrections)
        if self.search_mode is not None:
            payload["search_mode"] = self.search_mode
        if self.model is not None:
            payload["model"] = self.model
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AiRuntimeSettings":
        prompt_raw = data.get("system_prompt")
        system_prompt = str(prompt_raw).strip() if isinstance(prompt_raw, str) and prompt_raw.strip() else None

        wakes_raw = data.get("voice_wake_words")
        voice_wake_words: list[str] | None = None
        if isinstance(wakes_raw, list):
            cleaned = [str(w).strip() for w in wakes_raw if str(w).strip()]
            if cleaned:
                voice_wake_words = cleaned

        lang_raw = data.get("reply_language")
        reply_language = normalize_reply_language(str(lang_raw)) if isinstance(lang_raw, str) else None

        voice_raw = data.get("active_voice")
        active_voice = str(voice_raw).strip() if isinstance(voice_raw, str) and voice_raw.strip() else None

        followup_raw = data.get("followup_seconds")
        followup_seconds: float | None = None
        if isinstance(followup_raw, (int, float)):
            followup_seconds = max(0.0, min(60.0, float(followup_raw)))

        corr_raw = data.get("asr_corrections")
        asr_corrections: dict[str, str] | None = None
        if isinstance(corr_raw, dict):
            parsed = {
                str(k).strip(): str(v).strip()
                for k, v in corr_raw.items()
                if str(k).strip() and str(v).strip()
            }
            if parsed:
                asr_corrections = parsed

        search_raw = data.get("search_mode")
        search_mode = (
            str(search_raw).strip().lower()
            if isinstance(search_raw, str) and str(search_raw).strip().lower() in {"auto", "always", "off"}
            else None
        )

        model_raw = data.get("model")
        model = str(model_raw).strip() if isinstance(model_raw, str) and model_raw.strip() else None

        return cls(
            system_prompt=system_prompt,
            voice_wake_words=voice_wake_words,
            reply_language=reply_language,
            active_voice=active_voice,
            followup_seconds=followup_seconds,
            asr_corrections=asr_corrections,
            search_mode=search_mode,
            model=model,
        )


class AiSettingsStore:
    """Atomically persists cloud-edited AI settings under `./data/` across restarts."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._settings = AiRuntimeSettings()
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._settings = AiRuntimeSettings.from_dict(raw)
        except Exception:
            logger.warning("Failed to load AI runtime settings from %s", self.path, exc_info=True)

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(
                json.dumps(self._settings.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp.replace(self.path)
        except Exception:
            logger.warning("Failed to persist AI runtime settings to %s", self.path, exc_info=True)

    def get(self) -> AiRuntimeSettings:
        return self._settings

    def set_system_prompt(self, prompt: str | None) -> None:
        cleaned = prompt.strip() if isinstance(prompt, str) and prompt.strip() else None
        self._settings.system_prompt = cleaned
        self._save()

    def set_voice_wake_words(self, words: list[str] | None) -> None:
        if words is None:
            self._settings.voice_wake_words = None
        else:
            cleaned = [w.strip() for w in words if w and w.strip()]
            self._settings.voice_wake_words = cleaned or None
        self._save()

    def set_reply_language(self, language: str | None) -> None:
        self._settings.reply_language = normalize_reply_language(language or "") if language else None
        self._save()

    def set_active_voice(self, voice: str | None) -> None:
        cleaned = voice.strip() if isinstance(voice, str) and voice.strip() else None
        self._settings.active_voice = cleaned
        self._save()

    def set_followup_seconds(self, seconds: float | None) -> None:
        if seconds is None:
            self._settings.followup_seconds = None
        else:
            self._settings.followup_seconds = max(0.0, min(60.0, float(seconds)))
        self._save()

    def set_asr_corrections(self, corrections: dict[str, str] | None) -> None:
        if not corrections:
            self._settings.asr_corrections = None
        else:
            cleaned = {
                str(k).strip(): str(v).strip()
                for k, v in corrections.items()
                if str(k).strip() and str(v).strip()
            }
            self._settings.asr_corrections = cleaned or None
        self._save()

    def set_search_mode(self, mode: str | None) -> None:
        cleaned = mode.strip().lower() if isinstance(mode, str) and mode.strip() else None
        if cleaned not in {"auto", "always", "off"}:
            cleaned = None
        self._settings.search_mode = cleaned
        self._save()

    def set_model(self, model: str | None) -> None:
        cleaned = model.strip() if isinstance(model, str) and model.strip() else None
        self._settings.model = cleaned
        self._save()
