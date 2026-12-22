"""Local offline ASR recognizer powered by sherpa-onnx SenseVoice-Small."""

from __future__ import annotations

import array
import logging
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from oopz_mus.config import AsrConfig

logger = logging.getLogger(__name__)


def preprocess_pcm16_for_asr(
    pcm_bytes: bytes,
    sample_rate: int = 16000,
    *,
    np_module: Any = None,
    pad_start_ms: int = 200,
    pad_end_ms: int = 250,
    target_rms: float = 0.12,
    min_rms_for_agc: float = 0.003,
    max_gain: float = 6.0,
    peak_limit: float = 0.92,
) -> Any:
    """Normalize 16-bit mono PCM audio (DC removal, bounded AGC, edge silence padding)."""
    n_samples = len(pcm_bytes) // 2
    if n_samples == 0:
        return np_module.zeros(0, dtype=np_module.float32) if np_module is not None else array.array("f")

    aligned = pcm_bytes[: n_samples * 2]
    pad_start = max(0, int(sample_rate * pad_start_ms / 1000))
    pad_end = max(0, int(sample_rate * pad_end_ms / 1000))

    if np_module is not None:
        np = np_module
        samples = np.frombuffer(aligned, dtype=np.int16).astype(np.float32) / 32768.0
        samples = samples - np.mean(samples)
        rms = float(np.sqrt(np.mean(samples * samples)))
        peak = float(np.max(np.abs(samples)))
        if rms >= min_rms_for_agc and peak > 0.0:
            gain = min(max_gain, target_rms / rms, peak_limit / peak)
            samples = np.clip(samples * gain, -1.0, 1.0)
        if pad_start > 0 or pad_end > 0:
            samples = np.pad(samples, (pad_start, pad_end), mode="constant")
        return samples.astype(np.float32, copy=False)

    raw = array.array("h")
    raw.frombytes(aligned)
    floats = [s / 32768.0 for s in raw]
    mean = sum(floats) / n_samples
    centered = [x - mean for x in floats]
    rms = math.sqrt(sum(x * x for x in centered) / n_samples)
    peak = max((abs(x) for x in centered), default=0.0)
    if rms >= min_rms_for_agc and peak > 0.0:
        gain = min(max_gain, target_rms / rms, peak_limit / peak)
        centered = [max(-1.0, min(1.0, x * gain)) for x in centered]

    out = array.array("f", [0.0] * pad_start)
    out.extend(centered)
    if pad_end > 0:
        out.extend(0.0 for _ in range(pad_end))
    return out


class BaseRecognizer(ABC):
    """Abstract speech-to-text recognizer."""

    @abstractmethod
    def recognize(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        """Transcribe 16-bit mono PCM bytes to text."""

    def close(self) -> None:
        """Optional resource cleanup."""


class SenseVoiceRecognizer(BaseRecognizer):
    """Offline SenseVoice-Small recognizer via sherpa-onnx (CPU-friendly, Chinese+English)."""

    def __init__(self, config: AsrConfig) -> None:
        self.config = config
        self._recognizer: Any = None
        self._np: Any = None
        self._load_model()

    def _resolve_model_files(self) -> tuple[Path, Path]:
        model_dir = Path(self.config.model_dir)
        if not model_dir.exists():
            raise FileNotFoundError(
                f"ASR model directory not found: {model_dir}. "
                "Run `python scripts/download_asr_model.py` to download SenseVoice-Small."
            )

        # Support either flat directory or nested extracted archive folder
        candidates = [model_dir] + [p for p in model_dir.iterdir() if p.is_dir()]
        for directory in candidates:
            tokens = directory / "tokens.txt"
            if not tokens.is_file():
                continue
            for model_name in ("model.onnx", "model.int8.onnx"):
                model_file = directory / model_name
                if model_file.is_file():
                    return model_file, tokens

        raise FileNotFoundError(
            f"Could not locate model.onnx/model.int8.onnx and tokens.txt under {model_dir}. "
            "Run `python scripts/download_asr_model.py` first."
        )

    def _load_model(self) -> None:
        try:
            import numpy as np  # type: ignore[import-untyped]
            import sherpa_onnx  # type: ignore[import-untyped]
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Local SenseVoice ASR requires `sherpa-onnx` and `numpy`. "
                "Install with: pip install -r requirements-asr.txt"
            ) from exc

        model_file, tokens_file = self._resolve_model_files()
        logger.info(
            "Loading local SenseVoice ASR model: %s (language=%s)",
            model_file,
            self.config.language,
        )

        self._np = np
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_file),
            tokens=str(tokens_file),
            num_threads=self.config.num_threads,
            use_itn=True,
            language=self.config.language,
            debug=False,
        )
        logger.info("SenseVoice ASR model loaded successfully")

    def recognize(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        if not pcm_bytes or self._recognizer is None:
            return ""
        samples = preprocess_pcm16_for_asr(
            pcm_bytes,
            sample_rate,
            np_module=self._np,
        )
        if samples.size == 0:
            return ""
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        self._recognizer.decode_stream(stream)
        return str(stream.result.text or "").strip()
