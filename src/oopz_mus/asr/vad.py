"""Per-speaker Voice Activity Detection (Silero ONNX + adaptive energy fallback)."""

from __future__ import annotations

import array
import logging
import math
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Any

from oopz_mus.config import VadConfig

logger = logging.getLogger(__name__)


def pcm16_rms(pcm_bytes: bytes) -> float:
    """Compute normalized RMS amplitude [0.0, 1.0] for 16-bit signed little-endian PCM."""
    if not pcm_bytes:
        return 0.0
    n_samples = len(pcm_bytes) // 2
    if n_samples == 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm_bytes[: n_samples * 2])
    sum_sq = sum(s * s for s in samples)
    return math.sqrt(sum_sq / n_samples) / 32768.0


class BaseVadSegmenter(ABC):
    """Stateful per-speaker speech segmenter."""

    @abstractmethod
    def feed(self, pcm_bytes: bytes) -> list[bytes]:
        """Feed a chunk of 16-bit mono PCM and return any completed utterance segments."""

    @abstractmethod
    def flush(self) -> list[bytes]:
        """Flush any buffered speech when speaker stops or leaves."""

    @abstractmethod
    def reset(self) -> None:
        """Clear internal state."""


class EnergyVadSegmenter(BaseVadSegmenter):
    """Lightweight adaptive RMS VAD with pre-roll buffer (zero external model required)."""

    def __init__(self, config: VadConfig) -> None:
        self.config = config
        self.sample_rate = config.sample_rate
        self.bytes_per_ms = (self.sample_rate * 2) / 1000.0
        self.pre_roll_max_chunks = 3  # ~300ms pre-roll so wake-word onset isn't clipped

        self._pre_roll: deque[bytes] = deque(maxlen=self.pre_roll_max_chunks)
        self._buffer = bytearray()
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._noise_floor = config.energy_threshold * 0.4

    def feed(self, pcm_bytes: bytes) -> list[bytes]:
        if not pcm_bytes:
            return []

        chunk_ms = len(pcm_bytes) / self.bytes_per_ms
        rms = pcm16_rms(pcm_bytes)
        threshold = max(self.config.energy_threshold, self._noise_floor * 2.5)
        is_voice = rms >= threshold

        emitted: list[bytes] = []

        if not self._in_speech:
            if is_voice:
                self._in_speech = True
                self._speech_ms = chunk_ms
                self._silence_ms = 0.0
                for prev in self._pre_roll:
                    self._buffer.extend(prev)
                self._pre_roll.clear()
                self._buffer.extend(pcm_bytes)
            else:
                # Slowly track background noise floor during silence
                self._noise_floor = 0.92 * self._noise_floor + 0.08 * rms
                self._pre_roll.append(pcm_bytes)
            return emitted

        # Currently inside speech utterance
        self._buffer.extend(pcm_bytes)
        self._speech_ms += chunk_ms
        if is_voice:
            self._silence_ms = 0.0
        else:
            self._silence_ms += chunk_ms

        if self._speech_ms >= self.config.max_speech_ms or self._silence_ms >= self.config.silence_ms:
            seg = self._finalize_utterance()
            if seg:
                emitted.append(seg)

        return emitted

    def flush(self) -> list[bytes]:
        if not self._in_speech:
            self._pre_roll.clear()
            return []
        seg = self._finalize_utterance()
        return [seg] if seg else []

    def reset(self) -> None:
        self._pre_roll.clear()
        self._buffer.clear()
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0

    def _finalize_utterance(self) -> bytes | None:
        data = bytes(self._buffer)
        # Active speech duration excluding trailing silence
        voiced_ms = max(0.0, self._speech_ms - self._silence_ms)
        self.reset()
        if voiced_ms < self.config.min_speech_ms:
            return None
        return data


class SileroVadSegmenter(BaseVadSegmenter):
    """Neural Silero VAD powered by sherpa-onnx VoiceActivityDetector with sample-accurate pre-roll."""

    def __init__(self, config: VadConfig, model_path: str | Path) -> None:
        import numpy as np  # type: ignore[import-untyped]
        import sherpa_onnx  # type: ignore[import-untyped]

        self._np = np
        self.config = config
        vad_cfg = sherpa_onnx.VadModelConfig()
        vad_cfg.silero_vad.model = str(model_path)
        vad_cfg.silero_vad.threshold = float(config.silero_threshold)
        vad_cfg.silero_vad.min_silence_duration = config.silence_ms / 1000.0
        vad_cfg.silero_vad.min_speech_duration = config.min_speech_ms / 1000.0
        vad_cfg.silero_vad.max_speech_duration = config.max_speech_ms / 1000.0
        vad_cfg.silero_vad.window_size = 512
        vad_cfg.sample_rate = config.sample_rate
        vad_cfg.num_threads = 1

        self._vad: Any = sherpa_onnx.VoiceActivityDetector(
            vad_cfg, buffer_size_in_seconds=max(15.0, config.max_speech_ms / 1000.0 + 5.0)
        )
        self._pending = np.zeros(0, dtype=np.float32)
        self._window_size = 512

        # Keep a rolling audio ring buffer so we can prepend ~280ms immediately before
        # Silero's detected speech start index, preventing soft opening syllables (e.g. "洛")
        # from being clipped before SenseVoice ASR sees them.
        self._pre_roll_samples = int(config.sample_rate * 0.28)
        self._max_history_samples = int(config.sample_rate * (config.max_speech_ms / 1000.0 + 4.0))
        self._history: deque[tuple[int, Any]] = deque()
        self._history_samples = 0
        self._total_samples = 0

    def _record_history(self, frame: Any) -> None:
        start_idx = self._total_samples
        n = int(frame.size)
        self._total_samples += n
        self._history.append((start_idx, frame))
        self._history_samples += n
        while self._history and self._history_samples > self._max_history_samples:
            _, dropped = self._history.popleft()
            self._history_samples -= int(dropped.size)

    def _slice_history(self, start_idx: int, end_idx: int) -> Any | None:
        if end_idx <= start_idx or not self._history:
            return None
        parts: list[Any] = []
        for chunk_start, chunk in self._history:
            chunk_end = chunk_start + int(chunk.size)
            if chunk_end <= start_idx:
                continue
            if chunk_start >= end_idx:
                break
            lo = max(0, start_idx - chunk_start)
            hi = min(int(chunk.size), end_idx - chunk_start)
            if hi > lo:
                parts.append(chunk[lo:hi])
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else self._np.concatenate(parts)

    def feed(self, pcm_bytes: bytes) -> list[bytes]:
        if not pcm_bytes:
            return []
        np = self._np
        int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
        floats = int16.astype(np.float32) / 32768.0
        buf = np.concatenate([self._pending, floats]) if self._pending.size else floats

        offset = 0
        while offset + self._window_size <= buf.size:
            frame = buf[offset : offset + self._window_size]
            self._record_history(frame)
            self._vad.accept_waveform(frame)
            offset += self._window_size
        self._pending = buf[offset:]

        return self._drain_segments()

    def flush(self) -> list[bytes]:
        self._vad.flush()
        segments = self._drain_segments()
        self.reset()
        return segments

    def reset(self) -> None:
        self._vad.reset()
        self._pending = self._np.zeros(0, dtype=self._np.float32)
        self._history.clear()
        self._history_samples = 0
        self._total_samples = 0

    def _drain_segments(self) -> list[bytes]:
        np = self._np
        emitted: list[bytes] = []
        while not self._vad.empty():
            front = self._vad.front
            samples = np.asarray(front.samples, dtype=np.float32)
            seg_start = getattr(front, "start", None)
            self._vad.pop()
            if samples.size > 0:
                if isinstance(seg_start, int) and seg_start > 0 and self._pre_roll_samples > 0:
                    pre_start = max(0, seg_start - self._pre_roll_samples)
                    pre_audio = self._slice_history(pre_start, seg_start)
                    if pre_audio is not None and pre_audio.size > 0:
                        samples = np.concatenate([pre_audio, samples])
                clipped = np.clip(samples, -1.0, 1.0)
                pcm = (clipped * 32767.0).astype(np.int16).tobytes()
                emitted.append(pcm)
        return emitted


def create_vad_segmenter(
    vad_config: VadConfig,
    *,
    silero_model_path: str | Path | None = None,
) -> BaseVadSegmenter:
    """Create SileroVadSegmenter if model + sherpa-onnx exist, else EnergyVadSegmenter."""
    if silero_model_path:
        path = Path(silero_model_path)
        if path.is_file():
            try:
                return SileroVadSegmenter(vad_config, path)
            except Exception as exc:
                logger.warning(
                    "Failed to initialize Silero VAD (%s), falling back to Energy VAD: %s",
                    path,
                    exc,
                )
    return EnergyVadSegmenter(vad_config)
