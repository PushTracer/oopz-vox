#!/usr/bin/env python3
"""Standalone local GPU CosyVoice 2-0.5B HTTP speech server for GTX 1080 Ti (FP32).

Runs directly on the Linux host (outside the `oopz-mus` Docker container) so
PyTorch/CUDA and large model weights stay on `/home` rather than bloating Docker.
Exposes an OpenAI-compatible `/v1/audio/speech` endpoint plus `/v1/voices` and `/health`.
"""

from __future__ import annotations

import argparse
import array
import atexit
import hashlib
import inspect
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

logger = logging.getLogger("local_cosyvoice_server")

_SUPPORTED_AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")
_ENDOF_PROMPT_TOKEN = "<|endofprompt|>"


@dataclass(slots=True)
class VoiceEntry:
    """Discovered or configured reference voice definition."""

    voice_id: str
    ref_audio: Path
    ref_text: str = ""
    instruct: str = ""
    speed: float = 1.0
    label: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.voice_id,
            "label": self.label or self.voice_id,
            "ref_audio": str(self.ref_audio),
            "has_ref_text": bool(self.ref_text),
            "instruct": self.instruct,
            "speed": self.speed,
        }


def _clamp_speed(value: Any, *, default: float = 1.0) -> float:
    if value is None:
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.5, min(2.0, parsed))


def _resolve_audio_path(raw: str, *, voices_dir: Path, manifest_dir: Path) -> Path:
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate
    in_voices = voices_dir / candidate
    if in_voices.exists():
        return in_voices
    in_manifest = manifest_dir / candidate
    if in_manifest.exists():
        return in_manifest
    return in_voices


def discover_voices(
    voices_dir: Path,
    *,
    manifest_path: Path | None = None,
    cli_default: VoiceEntry | None = None,
) -> dict[str, VoiceEntry]:
    """Scan `voices_dir` and optional `voices.json` manifest into named voice presets."""
    voices: dict[str, VoiceEntry] = {}

    if voices_dir.exists() and voices_dir.is_dir():
        for entry in sorted(voices_dir.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file() or entry.suffix.lower() not in _SUPPORTED_AUDIO_EXTS:
                continue
            voice_id = entry.stem
            ref_text = ""
            instruct = ""
            speed = 1.0
            label = ""

            txt_sidecar = entry.with_suffix(".txt")
            if txt_sidecar.is_file():
                ref_text = txt_sidecar.read_text(encoding="utf-8", errors="ignore").strip()

            json_sidecar = entry.with_suffix(".json")
            if json_sidecar.is_file():
                try:
                    meta = json.loads(json_sidecar.read_text(encoding="utf-8"))
                    if isinstance(meta, dict):
                        ref_text = str(meta.get("ref_text") or ref_text).strip()
                        instruct = str(meta.get("instruct") or "").strip()
                        speed = _clamp_speed(meta.get("speed"), default=1.0)
                        label = str(meta.get("label") or "").strip()
                except Exception as exc:
                    logger.warning("Ignoring invalid sidecar %s: %s", json_sidecar, exc)

            voices[voice_id] = VoiceEntry(
                voice_id=voice_id,
                ref_audio=entry.resolve(),
                ref_text=ref_text,
                instruct=instruct,
                speed=speed,
                label=label,
            )

    resolved_manifest = manifest_path if manifest_path is not None else (voices_dir / "voices.json")
    if resolved_manifest.is_file():
        try:
            raw_manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
            mapping = (
                raw_manifest.get("voices")
                if isinstance(raw_manifest, dict) and isinstance(raw_manifest.get("voices"), dict)
                else raw_manifest
            )
            if isinstance(mapping, dict):
                for raw_key, item in mapping.items():
                    key = str(raw_key).strip()
                    if not key or not isinstance(item, dict):
                        continue
                    existing = voices.get(key)
                    raw_audio = str(item.get("ref_audio") or "").strip()
                    ref_text = str(item.get("ref_text") or "").strip()

                    if raw_audio in voices:
                        base_entry = voices[raw_audio]
                        ref_audio_path = base_entry.ref_audio
                        if not ref_text:
                            ref_text = base_entry.ref_text
                    elif raw_audio:
                        ref_audio_path = _resolve_audio_path(
                            raw_audio,
                            voices_dir=voices_dir,
                            manifest_dir=resolved_manifest.parent,
                        ).resolve()
                    elif existing is not None:
                        ref_audio_path = existing.ref_audio
                        if not ref_text:
                            ref_text = existing.ref_text
                    elif cli_default is not None:
                        ref_audio_path = cli_default.ref_audio
                        if not ref_text:
                            ref_text = cli_default.ref_text
                    else:
                        continue

                    voices[key] = VoiceEntry(
                        voice_id=key,
                        ref_audio=ref_audio_path,
                        ref_text=ref_text or (existing.ref_text if existing else ""),
                        instruct=str(item.get("instruct") if "instruct" in item else (existing.instruct if existing else "")).strip(),
                        speed=_clamp_speed(item.get("speed"), default=(existing.speed if existing else 1.0)),
                        label=str(item.get("label") or (existing.label if existing else "")).strip(),
                    )
        except Exception as exc:
            logger.warning("Ignoring invalid manifest %s: %s", resolved_manifest, exc)

    if cli_default is not None:
        if cli_default.voice_id:
            voices.setdefault(cli_default.voice_id, cli_default)
        voices.setdefault("default", cli_default)

    return voices


def resolve_voice_entry(voices: dict[str, VoiceEntry], requested: str) -> VoiceEntry | None:
    """Resolve exact, case-insensitive, or fallback default voice from discovered map."""
    if not voices:
        return None
    name = (requested or "").strip()
    if name in voices:
        return voices[name]
    low = name.lower()
    for key, entry in voices.items():
        if key.lower() == low:
            return entry
    if low in {"", "default", "alloy"}:
        if "default" in voices:
            return voices["default"]
        return next(iter(voices.values()))
    return None


def format_instruct_text(instruct: str, *, frontend_adds_endofprompt: bool) -> str:
    """Format CosyVoice2 `instruct_text` without duplicating `<|endofprompt|>`."""
    cleaned = (instruct or "").strip()
    while cleaned.endswith(_ENDOF_PROMPT_TOKEN):
        cleaned = cleaned[: -len(_ENDOF_PROMPT_TOKEN)].rstrip()
    if not cleaned:
        return ""
    if frontend_adds_endofprompt:
        return cleaned
    return f"{cleaned}{_ENDOF_PROMPT_TOKEN}"


def _has_kana(text: str) -> bool:
    return any("\u3040" <= ch <= "\u30ff" for ch in text)


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def adapt_tts_for_language(
    text: str,
    instruct: str,
    ref_text: str,
    language: str,
) -> tuple[str, str, str]:
    """Adapt text/instruct/ref_text so CosyVoice2 speaks cleanly in target language (`zh`/`ja`/`en`)."""
    lang = (language or "").strip().lower()
    out_text = text.strip()
    out_instruct = (instruct or "").strip()
    out_ref_text = (ref_text or "").strip()

    if lang == "ja":
        if out_instruct:
            for src_tok, dst_tok in (
                ("中文口语", "日语口语"),
                ("英语口语", "日语口语"),
                ("中文", "日语"),
                ("普通话", "日语"),
                ("汉语", "日语"),
                ("英语", "日语"),
                ("英文", "日语"),
            ):
                out_instruct = out_instruct.replace(src_tok, dst_tok)
            low = out_instruct.lower()
            if not any(k in low for k in ("日语", "日本语", "日本語", "japanese")):
                out_instruct = f"用自然地道的日语，{out_instruct}"
        elif out_ref_text and _has_cjk(out_ref_text) and not _has_kana(out_ref_text):
            out_ref_text = ""
        return out_text, out_instruct, out_ref_text

    if lang == "en":
        if out_instruct:
            for src_tok, dst_tok in (
                ("中文口语", "英语口语"),
                ("日语口语", "英语口语"),
                ("中文", "英语"),
                ("普通话", "英语"),
                ("汉语", "英语"),
                ("日语", "英语"),
                ("日本语", "英语"),
                ("日本語", "英语"),
            ):
                out_instruct = out_instruct.replace(src_tok, dst_tok)
            low = out_instruct.lower()
            if not any(k in low for k in ("英语", "英文", "english")):
                out_instruct = f"用自然流利的英语，{out_instruct}"
        else:
            if out_ref_text and (_has_cjk(out_ref_text) or _has_kana(out_ref_text)):
                out_ref_text = ""
            if out_text and not out_text.startswith("<|"):
                out_text = f"<|en|>{out_text}"
        return out_text, out_instruct, out_ref_text

    if lang == "zh":
        if out_instruct:
            for src_tok, dst_tok in (
                ("日语口语", "中文口语"),
                ("英语口语", "中文口语"),
                ("日语", "中文"),
                ("日本语", "中文"),
                ("日本語", "中文"),
                ("英语", "中文"),
                ("英文", "中文"),
            ):
                out_instruct = out_instruct.replace(src_tok, dst_tok)
        elif out_ref_text and _has_kana(out_ref_text):
            out_ref_text = ""
        return out_text, out_instruct, out_ref_text

    return out_text, out_instruct, out_ref_text


def _samples_to_pcm16_bytes(samples: Any) -> bytes:
    """Convert float waveform [-1.0, 1.0] (Tensor, ndarray, or sequence) to mono PCM16 bytes."""
    if hasattr(samples, "detach"):
        tensor = samples.detach().cpu().float()
        if getattr(tensor, "ndim", 1) > 1:
            tensor = tensor.reshape(-1) if tensor.shape[0] == 1 else tensor.mean(dim=0)
        try:
            import torch

            pcm = (tensor.clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16)
            return pcm.numpy().tobytes()
        except Exception:
            samples = tensor.tolist()

    if hasattr(samples, "ndim") and hasattr(samples, "tobytes"):
        import numpy as np

        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.reshape(-1) if arr.shape[0] == 1 else arr.mean(axis=0)
        pcm = np.clip(np.rint(np.clip(arr, -1.0, 1.0) * 32767.0), -32768, 32767).astype("<i2")
        return pcm.tobytes()

    flat: Iterable[Any]
    if isinstance(samples, (list, tuple)) and samples and isinstance(samples[0], (list, tuple, Iterable)) and not isinstance(samples[0], (str, bytes)):
        flat = samples[0]
    else:
        flat = samples

    buf = array.array("h")
    for sample in flat:
        val = float(sample)
        if val > 1.0:
            val = 1.0
        elif val < -1.0:
            val = -1.0
        ival = int(round(val * 32767.0))
        if ival > 32767:
            ival = 32767
        elif ival < -32768:
            ival = -32768
        buf.append(ival)
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tobytes()


def detect_non_audio_text_file(path: Path) -> str | None:
    """Return a friendly diagnostic if a reference audio file is empty, HTML, or a Git LFS pointer."""
    try:
        head = path.read_bytes()[:256]
    except OSError:
        return None
    stripped = head.lstrip(b"\xef\xbb\xbf \t\r\n")
    if not stripped:
        return "参考音频文件为空（0 字节）"
    if stripped.startswith(b"version https://git-lfs.github.com/spec/"):
        return "参考音频是 Git LFS 指针文本而非真实音频，请在 GitHub 页面点击 Download raw file 下载真实音频"
    low = stripped.lower()
    if low.startswith(b"<!doctype html") or low.startswith(b"<html"):
        return "参考音频实际是 HTML 网页而非音频（常见于直接右键保存 GitHub 链接），请点击 Download raw file 下载真实音频"
    return None


def get_wav_duration_seconds(path: Path) -> float | None:
    """Return WAV duration in seconds via stdlib `wave`, or None if unreadable."""
    try:
        with wave.open(str(path), "rb") as wf:
            rate = wf.getframerate()
            if rate <= 0:
                return None
            return wf.getnframes() / float(rate)
    except Exception:
        return None


def float_samples_to_wav_bytes(
    samples: Sequence[float] | Any,
    sample_rate: int,
    *,
    lead_silence_ms: int = 0,
    trail_silence_ms: int = 0,
) -> bytes:
    """Encode float samples in [-1.0, 1.0] to mono 16-bit PCM WAV bytes with optional silence padding."""
    sr = max(8000, int(sample_rate))
    pcm_bytes = _samples_to_pcm16_bytes(samples)
    lead_samples = max(0, int(round(sr * max(0, int(lead_silence_ms)) / 1000.0)))
    trail_samples = max(0, int(round(sr * max(0, int(trail_silence_ms)) / 1000.0)))
    if lead_samples or trail_samples:
        pcm_bytes = (b"\x00\x00" * lead_samples) + pcm_bytes + (b"\x00\x00" * trail_samples)
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_bytes)
    return out.getvalue()


def detect_prompt_expects_path(model: Any) -> bool:
    """Detect whether CosyVoice2 expects a `prompt_wav` file path (new upstream) or a 16kHz Tensor (legacy)."""
    for method_name in ("inference_zero_shot", "inference_instruct2", "inference_cross_lingual"):
        fn = getattr(model, method_name, None)
        if fn is None:
            continue
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            continue
        if "prompt_wav" in params:
            return True
        if "prompt_speech_16k" in params:
            return False

    frontend = getattr(model, "frontend", None)
    fn_zs = getattr(frontend, "frontend_zero_shot", None)
    if fn_zs is not None:
        try:
            if "load_wav(" in inspect.getsource(fn_zs):
                return True
        except Exception:
            pass
    return True


def _call_with_supported_kwargs(fn: Any, *args: Any, **kwargs: Any) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)


def _auto_detect_cosyvoice_dir(explicit_dir: str) -> Path | None:
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        explicit_dir,
        os.environ.get("COSYVOICE_REPO_DIR", ""),
        str(repo_root / "CosyVoice"),
        str(repo_root.parent / "CosyVoice"),
        str(Path.home() / "learn_pytorch" / "CosyVoice"),
        str(Path.home() / "CosyVoice"),
    ]
    for raw in candidates:
        cleaned = (raw or "").strip()
        if not cleaned:
            continue
        p = Path(cleaned).expanduser().resolve()
        if (p / "cosyvoice").is_dir():
            return p
    return None


def _maybe_download_model(model_dir: Path, *, repo_id: str = "iic/CosyVoice2-0.5B") -> None:
    try:
        from modelscope import snapshot_download  # type: ignore[import-untyped]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "缺少 modelscope，无法自动下载权重。请运行 `pip install modelscope` 后重试。"
        ) from exc
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s into %s via ModelScope...", repo_id, model_dir)
    snapshot_download(repo_id, local_dir=str(model_dir))


class CosyVoice2Engine:
    """Lazy-loaded FP32 CosyVoice2 inference engine safe for Pascal GTX 1080 Ti (SM 6.1)."""

    def __init__(
        self,
        *,
        cosyvoice_dir: Path,
        model_dir: Path,
        voices_dir: Path,
        manifest_path: Path | None = None,
        cli_default: VoiceEntry | None = None,
        gpu_id: str = "0",
        fp16: bool = False,
        default_instruct: str = "",
        max_prompt_seconds: float = 6.5,
        lead_silence_ms: int = 180,
        trail_silence_ms: int = 100,
    ) -> None:
        self.cosyvoice_dir = cosyvoice_dir
        self.model_dir = model_dir
        self.voices_dir = voices_dir
        self.manifest_path = manifest_path
        self.cli_default = cli_default
        self.gpu_id = gpu_id
        self.fp16 = fp16
        self.default_instruct = default_instruct.strip()
        self.max_prompt_seconds = max(0.0, float(max_prompt_seconds))
        self.lead_silence_ms = max(0, int(lead_silence_ms))
        self.trail_silence_ms = max(0, int(trail_silence_ms))

        self._infer_lock = threading.Lock()
        self._prompt_cache: dict[tuple[str, int], Any] = {}
        self._converted_wav_cache: dict[tuple[str, int], Path] = {}
        self._wav_cache_dir = Path(tempfile.mkdtemp(prefix="cosyvoice_prompts_"))
        atexit.register(shutil.rmtree, self._wav_cache_dir, True)
        self._registered_spks: set[str] = set()
        self._spk_info_templates: dict[str, dict[str, Any]] = {}
        self._can_cache_instruct_spk = True
        self._can_cache_cross_lingual_spk = True
        self._frontend_adds_endofprompt = False
        self._prompt_expects_path = True
        self._device_label = "cpu"
        self.sample_rate = 24000
        self._model: Any = None
        self._torch: Any = None
        self._torchaudio: Any = None
        self._load_wav_fn: Any = None

    def load(self) -> None:
        if self.gpu_id and self.gpu_id.lower() != "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = self.gpu_id

        for extra in (self.cosyvoice_dir, self.cosyvoice_dir / "third_party" / "Matcha-TTS"):
            extra_str = str(extra)
            if extra.is_dir() and extra_str not in sys.path:
                sys.path.insert(0, extra_str)

        import torch  # type: ignore[import-untyped]
        import torchaudio  # type: ignore[import-untyped]

        self._torch = torch
        self._torchaudio = torchaudio

        effective_fp16 = bool(self.fp16)
        if torch.cuda.is_available() and self.gpu_id.lower() != "cpu":
            torch.backends.cudnn.benchmark = True
            major, minor = torch.cuda.get_device_capability(0)
            dev_name = torch.cuda.get_device_name(0)
            self._device_label = f"cuda:{self.gpu_id} ({dev_name}, SM {major}.{minor})"
            if effective_fp16 and major < 7:
                logger.warning(
                    "GPU %s is Pascal SM %d.%d without Tensor Cores; forcing fp16=False (FP32) for stability.",
                    dev_name,
                    major,
                    minor,
                )
                effective_fp16 = False
        else:
            self._device_label = "cpu"
            effective_fp16 = False
        self.fp16 = effective_fp16

        try:
            from cosyvoice.cli.cosyvoice import CosyVoice2  # type: ignore[import-untyped]

            self._model = _call_with_supported_kwargs(
                CosyVoice2,
                str(self.model_dir),
                load_jit=False,
                load_trt=False,
                load_vllm=False,
                fp16=self.fp16,
            )
        except Exception:
            from cosyvoice.cli.cosyvoice import AutoModel  # type: ignore[import-untyped]

            self._model = _call_with_supported_kwargs(
                AutoModel,
                model_dir=str(self.model_dir),
                load_jit=False,
                load_trt=False,
                load_vllm=False,
                fp16=self.fp16,
            )

        try:
            from cosyvoice.utils.file_utils import load_wav  # type: ignore[import-untyped]

            self._load_wav_fn = load_wav
        except Exception:
            self._load_wav_fn = None

        self.sample_rate = int(getattr(self._model, "sample_rate", 24000) or 24000)
        self._detect_endofprompt_behavior()
        self._prompt_expects_path = detect_prompt_expects_path(self._model)
        logger.info(
            "CosyVoice2 loaded: model=%s device=%s fp16=%s sr=%d auto_endofprompt=%s prompt_mode=%s",
            self.model_dir,
            self._device_label,
            self.fp16,
            self.sample_rate,
            self._frontend_adds_endofprompt,
            "path" if self._prompt_expects_path else "tensor",
        )

    def _detect_endofprompt_behavior(self) -> None:
        frontend = getattr(self._model, "frontend", None)
        candidates = [
            getattr(frontend, "frontend_instruct2", None),
            getattr(self._model, "inference_instruct2", None),
        ]
        for fn in candidates:
            if fn is None:
                continue
            try:
                src = inspect.getsource(fn)
            except Exception:
                continue
            if _ENDOF_PROMPT_TOKEN in src and "not in" not in src:
                self._frontend_adds_endofprompt = True
                return
        self._frontend_adds_endofprompt = False

    def list_voices(self) -> dict[str, VoiceEntry]:
        return discover_voices(
            self.voices_dir,
            manifest_path=self.manifest_path,
            cli_default=self.cli_default,
        )

    def _ensure_prompt_wav_file(self, audio_path: Path) -> tuple[Path, int]:
        """Validate prompt file, transcode non-WAV inputs, and cap duration for low latency."""
        resolved = audio_path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Reference audio not found: {resolved}")
        mtime_ns = resolved.stat().st_mtime_ns

        bad_reason = detect_non_audio_text_file(resolved)
        if bad_reason:
            raise ValueError(f"{bad_reason}: {resolved}")

        is_wav = resolved.suffix.lower() == ".wav"
        wav_dur = get_wav_duration_seconds(resolved) if is_wav else None
        needs_trim = (
            self.max_prompt_seconds > 0
            and wav_dur is not None
            and wav_dur > (self.max_prompt_seconds + 0.25)
        )
        if is_wav and not needs_trim:
            return resolved, mtime_ns

        cache_key = (str(resolved), mtime_ns)
        cached_wav = self._converted_wav_cache.get(cache_key)
        if cached_wav is not None and cached_wav.is_file():
            return cached_wav, mtime_ns

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            return resolved, mtime_ns

        digest = hashlib.sha256(
            f"{resolved}:{mtime_ns}:{self.max_prompt_seconds}".encode("utf-8")
        ).hexdigest()[:16]
        out_wav = self._wav_cache_dir / f"prompt_{digest}.wav"
        cmd = [ffmpeg_bin, "-y", "-v", "error", "-i", str(resolved)]
        if self.max_prompt_seconds > 0:
            cmd.extend(["-t", f"{self.max_prompt_seconds:.2f}"])
        cmd.extend(["-ar", "16000", "-ac", "1", "-f", "wav", str(out_wav)])
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0 or not out_wav.is_file():
            err_detail = proc.stderr.decode("utf-8", errors="ignore").strip()[:200]
            raise ValueError(
                f"ffmpeg 无法解码参考音频 {resolved}（请确认是有效音频文件）：{err_detail}"
            )
        if needs_trim and wav_dur is not None:
            logger.info(
                "Trimmed reference prompt %s (%.1fs -> %.1fs) for low-latency synthesis",
                resolved.name,
                wav_dur,
                self.max_prompt_seconds,
            )
        self._converted_wav_cache[cache_key] = out_wav
        return out_wav, mtime_ns

    def _load_wav_direct(self, path: Path) -> Any:
        if self._load_wav_fn is not None:
            return self._load_wav_fn(str(path), 16000)
        wav, sr = self._torchaudio.load(str(path))
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != 16000:
            wav = self._torchaudio.functional.resample(wav, sr, 16000)
        return wav

    def _load_prompt_16k(self, wav_path: Path, mtime_ns: int) -> Any:
        cache_key = (str(wav_path), mtime_ns)
        cached = self._prompt_cache.get(cache_key)
        if cached is not None:
            return cached
        wav = self._load_wav_direct(wav_path)
        self._prompt_cache[cache_key] = wav
        return wav

    def _run_instruct2_cached(
        self,
        *,
        text: str,
        formatted_instruct: str,
        prompt_arg: Any,
        voice_id: str,
        mtime_ns: int,
        speed: float,
        stream: bool = False,
    ) -> Iterable[Any]:
        frontend = getattr(self._model, "frontend", None)
        spk2info = getattr(frontend, "spk2info", None)
        if (
            self._can_cache_instruct_spk
            and hasattr(self._model, "add_zero_shot_spk")
            and isinstance(spk2info, dict)
            and "zero_shot_spk_id" in inspect.signature(self._model.inference_instruct2).parameters
        ):
            spk_key = f"inst:{voice_id}:{mtime_ns}:{hash(formatted_instruct)}"
            try:
                if spk_key not in self._spk_info_templates:
                    self._model.add_zero_shot_spk(formatted_instruct, prompt_arg, spk_key)
                    self._spk_info_templates[spk_key] = dict(spk2info[spk_key])
                # Restore a fresh shallow copy so frontend_instruct2's `del` never mutates our template.
                spk2info[spk_key] = dict(self._spk_info_templates[spk_key])
                yield from _call_with_supported_kwargs(
                    self._model.inference_instruct2,
                    text,
                    formatted_instruct,
                    prompt_arg,
                    zero_shot_spk_id=spk_key,
                    stream=stream,
                    speed=speed,
                )
                return
            except Exception as exc:
                logger.warning(
                    "Cached instruct2 speaker reuse failed (%s); falling back to direct mode",
                    exc,
                )
                self._can_cache_instruct_spk = False
                self._spk_info_templates.pop(spk_key, None)
                spk2info.pop(spk_key, None)

        yield from _call_with_supported_kwargs(
            self._model.inference_instruct2,
            text,
            formatted_instruct,
            prompt_arg,
            stream=stream,
            speed=speed,
        )

    def _run_cross_lingual_cached(
        self,
        *,
        text: str,
        prompt_arg: Any,
        voice_id: str,
        mtime_ns: int,
        speed: float,
        stream: bool = False,
    ) -> Iterable[Any]:
        frontend = getattr(self._model, "frontend", None)
        spk2info = getattr(frontend, "spk2info", None)
        if (
            self._can_cache_cross_lingual_spk
            and hasattr(self._model, "add_zero_shot_spk")
            and isinstance(spk2info, dict)
            and "zero_shot_spk_id" in inspect.signature(self._model.inference_cross_lingual).parameters
        ):
            spk_key = f"xling:{voice_id}:{mtime_ns}"
            try:
                if spk_key not in self._spk_info_templates:
                    self._model.add_zero_shot_spk(" ", prompt_arg, spk_key)
                    self._spk_info_templates[spk_key] = dict(spk2info[spk_key])
                spk2info[spk_key] = dict(self._spk_info_templates[spk_key])
                yield from _call_with_supported_kwargs(
                    self._model.inference_cross_lingual,
                    text,
                    prompt_arg,
                    zero_shot_spk_id=spk_key,
                    stream=stream,
                    speed=speed,
                )
                return
            except Exception as exc:
                logger.warning(
                    "Cached cross-lingual speaker reuse failed (%s); falling back to direct mode",
                    exc,
                )
                self._can_cache_cross_lingual_spk = False
                self._spk_info_templates.pop(spk_key, None)
                spk2info.pop(spk_key, None)

        yield from _call_with_supported_kwargs(
            self._model.inference_cross_lingual,
            text,
            prompt_arg,
            stream=stream,
            speed=speed,
        )

    def _prepare_request(
        self,
        *,
        text: str,
        voice: str,
        instruct: str,
        speed: float | None,
        ref_audio_override: str,
        ref_text_override: str,
        language: str,
    ) -> tuple[str, str, str, str, float, Any, int]:
        voices = self.list_voices()
        entry = resolve_voice_entry(voices, voice)

        if ref_audio_override:
            ref_path = _resolve_audio_path(
                ref_audio_override,
                voices_dir=self.voices_dir,
                manifest_dir=self.voices_dir,
            )
            eff_voice_id = voice or "override"
            eff_ref_text = ref_text_override or (entry.ref_text if entry else "")
            eff_instruct = instruct or (entry.instruct if entry else self.default_instruct)
            eff_speed = _clamp_speed(speed, default=(entry.speed if entry else 1.0))
        elif entry is not None:
            ref_path = entry.ref_audio
            eff_voice_id = entry.voice_id
            eff_ref_text = ref_text_override or entry.ref_text
            eff_instruct = instruct or entry.instruct or self.default_instruct
            eff_speed = _clamp_speed(speed, default=entry.speed)
        else:
            available = ", ".join(sorted(voices)) or "无（请在 data/voices/ 放入 3~10 秒干净人声 wav/mp3）"
            raise KeyError(f"未找到音色 {voice!r}。当前可用音色：{available}")

        eff_text, eff_instruct, eff_ref_text = adapt_tts_for_language(
            text,
            eff_instruct,
            eff_ref_text,
            language,
        )

        wav_path, mtime_ns = self._ensure_prompt_wav_file(ref_path)
        prompt_arg: Any = (
            str(wav_path)
            if self._prompt_expects_path
            else self._load_prompt_16k(wav_path, mtime_ns)
        )
        return eff_voice_id, eff_text, eff_instruct, eff_ref_text, eff_speed, prompt_arg, mtime_ns

    def _build_inference_generator(
        self,
        *,
        eff_voice_id: str,
        eff_text: str,
        eff_instruct: str,
        eff_ref_text: str,
        eff_speed: float,
        prompt_arg: Any,
        mtime_ns: int,
        stream: bool,
    ) -> Iterable[Any]:
        assert self._model is not None
        if eff_instruct and hasattr(self._model, "inference_instruct2"):
            formatted_instruct = format_instruct_text(
                eff_instruct,
                frontend_adds_endofprompt=self._frontend_adds_endofprompt,
            )
            return self._run_instruct2_cached(
                text=eff_text,
                formatted_instruct=formatted_instruct,
                prompt_arg=prompt_arg,
                voice_id=eff_voice_id,
                mtime_ns=mtime_ns,
                speed=eff_speed,
                stream=stream,
            )
        if eff_ref_text and hasattr(self._model, "inference_zero_shot"):
            spk_key = f"{eff_voice_id}:{mtime_ns}:{hash(eff_ref_text)}"
            zero_shot_spk_id = ""
            if hasattr(self._model, "add_zero_shot_spk"):
                if spk_key not in self._registered_spks:
                    self._model.add_zero_shot_spk(eff_ref_text, prompt_arg, spk_key)
                    self._registered_spks.add(spk_key)
                zero_shot_spk_id = spk_key
            return _call_with_supported_kwargs(
                self._model.inference_zero_shot,
                eff_text,
                eff_ref_text,
                prompt_arg,
                zero_shot_spk_id=zero_shot_spk_id,
                stream=stream,
                speed=eff_speed,
            )
        if hasattr(self._model, "inference_cross_lingual"):
            return self._run_cross_lingual_cached(
                text=eff_text,
                prompt_arg=prompt_arg,
                voice_id=eff_voice_id,
                mtime_ns=mtime_ns,
                speed=eff_speed,
                stream=stream,
            )
        raise RuntimeError("Loaded CosyVoice model does not expose expected inference methods.")

    def iter_pcm16_stream(
        self,
        *,
        text: str,
        voice: str = "default",
        instruct: str = "",
        speed: float | None = None,
        ref_audio_override: str = "",
        ref_text_override: str = "",
        language: str = "",
    ) -> Iterable[bytes]:
        """Yield mono 16-bit PCM chunks in real time using CosyVoice2 native `stream=True`."""
        assert self._model is not None and self._torch is not None
        eff_voice_id, eff_text, eff_instruct, eff_ref_text, eff_speed, prompt_arg, mtime_ns = (
            self._prepare_request(
                text=text,
                voice=voice,
                instruct=instruct,
                speed=speed,
                ref_audio_override=ref_audio_override,
                ref_text_override=ref_text_override,
                language=language,
            )
        )
        t0 = time.monotonic()
        t_first: float | None = None
        chunk_count = 0
        lead_samples = max(0, int(round(self.sample_rate * self.lead_silence_ms / 1000.0)))
        trail_samples = max(0, int(round(self.sample_rate * self.trail_silence_ms / 1000.0)))

        with self._infer_lock:
            with self._torch.inference_mode():
                gen = self._build_inference_generator(
                    eff_voice_id=eff_voice_id,
                    eff_text=eff_text,
                    eff_instruct=eff_instruct,
                    eff_ref_text=eff_ref_text,
                    eff_speed=eff_speed,
                    prompt_arg=prompt_arg,
                    mtime_ns=mtime_ns,
                    stream=True,
                )
                for item in gen:
                    speech = item.get("tts_speech") if isinstance(item, dict) else item
                    if speech is None:
                        continue
                    pcm = _samples_to_pcm16_bytes(speech.detach().cpu())
                    if not pcm:
                        continue
                    if chunk_count == 0:
                        t_first = time.monotonic() - t0
                        if lead_samples > 0:
                            pcm = (b"\x00\x00" * lead_samples) + pcm
                    chunk_count += 1
                    yield pcm

        if chunk_count == 0:
            raise RuntimeError("CosyVoice2 returned empty audio stream")

        if trail_samples > 0:
            yield b"\x00\x00" * trail_samples

        elapsed = time.monotonic() - t0
        logger.info(
            "Streamed %d chars in %d chunks (voice=%s, lang=%s, first=%.2fs, total=%.2fs)",
            len(eff_text),
            chunk_count,
            eff_voice_id,
            language or "auto",
            t_first if t_first is not None else elapsed,
            elapsed,
        )

    def synthesize(
        self,
        *,
        text: str,
        voice: str = "default",
        instruct: str = "",
        speed: float | None = None,
        ref_audio_override: str = "",
        ref_text_override: str = "",
        language: str = "",
        response_format: str = "wav",
    ) -> tuple[bytes, str]:
        assert self._model is not None and self._torch is not None
        eff_voice_id, eff_text, eff_instruct, eff_ref_text, eff_speed, prompt_arg, mtime_ns = (
            self._prepare_request(
                text=text,
                voice=voice,
                instruct=instruct,
                speed=speed,
                ref_audio_override=ref_audio_override,
                ref_text_override=ref_text_override,
                language=language,
            )
        )
        t0 = time.monotonic()
        chunks: list[Any] = []

        with self._infer_lock:
            with self._torch.inference_mode():
                gen = self._build_inference_generator(
                    eff_voice_id=eff_voice_id,
                    eff_text=eff_text,
                    eff_instruct=eff_instruct,
                    eff_ref_text=eff_ref_text,
                    eff_speed=eff_speed,
                    prompt_arg=prompt_arg,
                    mtime_ns=mtime_ns,
                    stream=False,
                )
                for item in gen:
                    speech = item.get("tts_speech") if isinstance(item, dict) else item
                    if speech is not None:
                        chunks.append(speech.detach().cpu())

        if not chunks:
            raise RuntimeError("CosyVoice2 returned empty audio output")

        full_audio = self._torch.cat(chunks, dim=-1) if len(chunks) > 1 else chunks[0]
        wav_bytes = float_samples_to_wav_bytes(
            full_audio,
            self.sample_rate,
            lead_silence_ms=self.lead_silence_ms,
            trail_silence_ms=self.trail_silence_ms,
        )
        elapsed = time.monotonic() - t0
        logger.info(
            "Synthesized %d chars (voice=%s, lang=%s, instruct=%s) in %.2fs",
            len(eff_text),
            eff_voice_id,
            language or "auto",
            bool(eff_instruct),
            elapsed,
        )

        fmt = (response_format or "wav").strip().lower()
        if fmt != "wav" and shutil.which("ffmpeg"):
            converted, mime = _transcode_wav(wav_bytes, target_format=fmt)
            if converted is not None:
                return converted, mime
        return wav_bytes, "audio/wav"


def _transcode_wav(wav_bytes: bytes, *, target_format: str) -> tuple[bytes | None, str]:
    codec_map = {
        "mp3": ("mp3", "libmp3lame", "audio/mpeg"),
        "ogg": ("ogg", "libvorbis", "audio/ogg"),
        "opus": ("opus", "libopus", "audio/ogg"),
        "flac": ("flac", "flac", "audio/flac"),
    }
    spec = codec_map.get(target_format)
    if spec is None:
        return None, "audio/wav"
    ext, codec, mime = spec
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "in.wav"
        out_path = Path(tmp) / f"out.{ext}"
        in_path.write_bytes(wav_bytes)
        proc = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(in_path), "-acodec", codec, str(out_path)],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and out_path.is_file():
            return out_path.read_bytes(), mime
    return None, "audio/wav"


class _CosyVoiceHttpHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    engine: CosyVoice2Engine
    api_key: str = ""

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("HTTP %s - %s", self.address_string(), format % args)

    def _authorized(self) -> bool:
        if not self.api_key:
            return True
        auth = self.headers.get("Authorization", "")
        return auth == f"Bearer {self.api_key}"

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/")
        if path in {"", "/health"}:
            voices = self.engine.list_voices()
            self._send_json(
                200,
                {
                    "ok": True,
                    "model_dir": str(self.engine.model_dir),
                    "device": self.engine._device_label,
                    "fp16": self.engine.fp16,
                    "sample_rate": self.engine.sample_rate,
                    "voice_count": len(voices),
                    "voices": [v.voice_id for v in voices.values()],
                },
            )
            return

        if path in {"/v1/voices", "/voices"}:
            if not self._authorized():
                self._send_json(401, {"error": "Unauthorized"})
                return
            voices = self.engine.list_voices()
            self._send_json(200, {"voices": [v.to_public_dict() for v in voices.values()]})
            return

        self._send_json(404, {"error": f"Unknown path: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/")
        if path not in {"/v1/audio/speech", "/audio/speech"}:
            self._send_json(404, {"error": f"Unknown path: {path}"})
            return

        if not self._authorized():
            self._send_json(401, {"error": "Unauthorized"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(max(0, length))
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
            return

        if not isinstance(payload, dict):
            self._send_json(400, {"error": "JSON body must be an object"})
            return

        text = str(payload.get("input") or "").strip()
        if not text:
            self._send_json(400, {"error": "Missing `input` text"})
            return

        voice = str(payload.get("voice") or "default").strip()
        instruct = str(payload.get("instruct") or "").strip()
        speed = _clamp_speed(payload.get("speed"), default=1.0) if payload.get("speed") is not None else None
        ref_audio = str(payload.get("ref_audio") or "").strip()
        ref_text = str(payload.get("ref_text") or "").strip()
        language = str(payload.get("language") or "").strip().lower()
        fmt = str(payload.get("response_format") or "wav").strip().lower()
        stream_mode = bool(payload.get("stream", False))

        if stream_mode:
            try:
                pcm_iter = iter(
                    self.engine.iter_pcm16_stream(
                        text=text,
                        voice=voice,
                        instruct=instruct,
                        speed=speed,
                        ref_audio_override=ref_audio,
                        ref_text_override=ref_text,
                        language=language,
                    )
                )
                first_chunk = next(pcm_iter)
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except (FileNotFoundError, ValueError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except StopIteration:
                self._send_json(500, {"error": "CosyVoice2 returned empty audio stream"})
                return
            except Exception as exc:
                logger.exception("Streaming speech synthesis error")
                self._send_json(500, {"error": str(exc)})
                return

            self.send_response(200)
            self.send_header("Content-Type", "audio/pcm")
            self.send_header("X-Sample-Rate", str(self.engine.sample_rate))
            self.send_header("X-Channels", "1")
            self.send_header("X-Sample-Width", "2")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()

            def _write_chunk(data: bytes) -> None:
                if not data:
                    return
                self.wfile.write(f"{len(data):x}\r\n".encode("ascii"))
                self.wfile.write(data)
                self.wfile.write(b"\r\n")
                self.wfile.flush()

            try:
                _write_chunk(first_chunk)
                for chunk in pcm_iter:
                    _write_chunk(chunk)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                logger.debug("Streaming TTS client disconnected early")
            except Exception:
                logger.exception("Streaming TTS mid-stream error")
            self.close_connection = True
            return

        try:
            audio_bytes, mime = self.engine.synthesize(
                text=text,
                voice=voice,
                instruct=instruct,
                speed=speed,
                ref_audio_override=ref_audio,
                ref_text_override=ref_text,
                language=language,
                response_format=fmt,
            )
        except KeyError as exc:
            self._send_json(404, {"error": str(exc)})
            return
        except (FileNotFoundError, ValueError) as exc:
            self._send_json(400, {"error": str(exc)})
            return
        except Exception as exc:
            logger.exception("Speech synthesis error")
            self._send_json(500, {"error": str(exc)})
            return

        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(audio_bytes)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(audio_bytes)
        self.close_connection = True


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local GPU CosyVoice 2-0.5B OpenAI-compatible TTS server (GTX 1080 Ti FP32 ready)."
    )
    parser.add_argument("--host", default=os.environ.get("COSYVOICE_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("COSYVOICE_PORT", "9880")))
    parser.add_argument("--gpu", default=os.environ.get("COSYVOICE_GPU", "0"), help="CUDA GPU index or 'cpu'")
    parser.add_argument("--cosyvoice-dir", default=os.environ.get("COSYVOICE_REPO_DIR", ""))
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("COSYVOICE_MODEL_DIR", "data/models/CosyVoice2-0.5B"),
    )
    parser.add_argument(
        "--voices-dir",
        default=os.environ.get("COSYVOICE_VOICES_DIR", "data/voices"),
    )
    parser.add_argument("--voices-file", default="")
    parser.add_argument("--default-voice", default="default")
    parser.add_argument("--default-instruct", default="")
    parser.add_argument("--ref-audio", default="")
    parser.add_argument("--ref-text", default="")
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 (auto-disabled on GTX 1080 Ti / Pascal)")
    parser.add_argument(
        "--max-prompt-seconds",
        type=float,
        default=float(os.environ.get("COSYVOICE_MAX_PROMPT_SECONDS", "6.5")),
        help="Trim reference prompt audio longer than N seconds (0 disables trimming)",
    )
    parser.add_argument(
        "--lead-silence-ms",
        type=int,
        default=int(os.environ.get("COSYVOICE_LEAD_SILENCE_MS", "80")),
        help="Leading silence padding (ms) to prevent RTC first-syllable clipping",
    )
    parser.add_argument(
        "--trail-silence-ms",
        type=int,
        default=int(os.environ.get("COSYVOICE_TRAIL_SILENCE_MS", "60")),
        help="Trailing silence padding (ms) to prevent RTC tail clipping",
    )
    parser.add_argument("--auto-download", action="store_true", help="Download iic/CosyVoice2-0.5B via ModelScope if missing")
    parser.add_argument("--api-key", default=os.environ.get("AI_TTS_API_KEY", ""))
    parser.add_argument("--check-voices", action="store_true", help="List discovered voices and exit cleanly")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args(argv)
    voices_dir = Path(args.voices_dir).expanduser()
    manifest_path = Path(args.voices_file).expanduser() if args.voices_file else None
    cli_default: VoiceEntry | None = None
    if args.ref_audio:
        cli_default = VoiceEntry(
            voice_id=args.default_voice or "default",
            ref_audio=Path(args.ref_audio).expanduser().resolve(),
            ref_text=args.ref_text.strip(),
            instruct=args.default_instruct.strip(),
        )

    voices = discover_voices(voices_dir, manifest_path=manifest_path, cli_default=cli_default)
    if args.check_voices:
        print(json.dumps({"voices_dir": str(voices_dir), "voices": [v.to_public_dict() for v in voices.values()]}, ensure_ascii=False, indent=2))
        return 0

    cosyvoice_dir = _auto_detect_cosyvoice_dir(args.cosyvoice_dir)
    if cosyvoice_dir is None:
        logger.error(
            "找不到 CosyVoice 仓库目录。请先克隆 FunAudioLLM/CosyVoice 并传 `--cosyvoice-dir /path/to/CosyVoice`。"
        )
        return 2

    model_dir = Path(args.model_dir).expanduser()
    if not model_dir.exists():
        if args.auto_download:
            _maybe_download_model(model_dir)
        else:
            logger.error("模型目录不存在: %s（可加 --auto-download 通过 ModelScope 自动下载）", model_dir)
            return 2

    engine = CosyVoice2Engine(
        cosyvoice_dir=cosyvoice_dir,
        model_dir=model_dir,
        voices_dir=voices_dir,
        manifest_path=manifest_path,
        cli_default=cli_default,
        gpu_id=str(args.gpu),
        fp16=bool(args.fp16),
        default_instruct=args.default_instruct,
        max_prompt_seconds=float(args.max_prompt_seconds),
        lead_silence_ms=int(args.lead_silence_ms),
        trail_silence_ms=int(args.trail_silence_ms),
    )
    engine.load()

    handler_cls = type(
        "_BoundCosyVoiceHttpHandler",
        (_CosyVoiceHttpHandler,),
        {"engine": engine, "api_key": str(args.api_key or "").strip()},
    )
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    logger.info(
        "CosyVoice2 TTS HTTP server listening on http://%s:%d/v1 (voices=%d)",
        args.host,
        args.port,
        len(engine.list_voices()),
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down CosyVoice2 TTS server...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
