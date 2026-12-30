"""
Offline Local Voice Search (Speech-to-Text) for DeepSearch AI.

Inspired by lightweight WhisperFlow-style local pipelines:
- Uses `faster-whisper` (`tiny.en` int8 by default, ~75 MB, fast CPU inference)
  with automatic fallback to `base` if already cached.
- Uses `sounddevice` + `numpy` for 16 kHz mono capture with pre-roll buffer,
  adaptive trailing-silence detection, and manual stop support.
- Normalizes quiet mic audio and disables aggressive Silero VAD filtering so
  short 1–3 word photo search queries (e.g., "beach", "red car") are never dropped.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Callable, Optional

import numpy as np

try:
    import sounddevice as sd
except ImportError:
    sd = None

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None


LIGHTWEIGHT_MODELS = ("tiny.en", "base.en", "base")


class VoiceSearchEngine:
    """Fast offline microphone capture + lightweight faster-whisper STT engine."""

    def __init__(
        self,
        model_size: str = "base",
        compute_type: str = "int8",
        fallback_model: str = "tiny.en",
        language: Optional[str] = "en",
    ) -> None:
        self.model_size = model_size
        self.compute_type = compute_type
        self.fallback_model = fallback_model
        self.language = language
        self._whisper: Optional[object] = None
        self._loaded_model_name: Optional[str] = None
        self._model_lock = threading.Lock()

    @staticmethod
    def check_dependencies() -> Optional[str]:
        missing = []
        if sd is None:
            missing.append("sounddevice")
        if WhisperModel is None:
            missing.append("faster-whisper")
        if missing:
            return (
                f"Missing voice search packages: {', '.join(missing)}.\n"
                f"Install with: pip install {' '.join(missing)}"
            )
        return None

    def _ensure_model(self, on_state: Optional[Callable[[str], None]] = None) -> None:
        err = self.check_dependencies()
        if err:
            raise RuntimeError(err)
        with self._model_lock:
            if self._whisper is not None:
                return
            try:
                if on_state:
                    on_state(f"Loading voice model ({self.model_size})...")
                self._whisper = WhisperModel(
                    self.model_size, device="cpu", compute_type=self.compute_type
                )
                self._loaded_model_name = self.model_size
            except Exception as primary_exc:
                if self.fallback_model and self.fallback_model != self.model_size:
                    if on_state:
                        on_state(f"Falling back to {self.fallback_model}...")
                    self._whisper = WhisperModel(
                        self.fallback_model, device="cpu", compute_type=self.compute_type
                    )
                    self._loaded_model_name = self.fallback_model
                else:
                    raise primary_exc

    @staticmethod
    def list_input_devices() -> list[tuple[int, str]]:
        """Return available microphone input devices as (index, name)."""
        if sd is None:
            return []
        devices = []
        try:
            for idx, info in enumerate(sd.query_devices()):
                if info.get("max_input_channels", 0) > 0:
                    devices.append((idx, str(info.get("name", f"Device {idx}"))))
        except Exception:
            pass
        return devices

    @staticmethod
    def _normalize_audio(audio: np.ndarray) -> np.ndarray:
        """DC-offset removal and gentle peak normalization for quiet speech."""
        if audio.size == 0:
            return audio
        audio = audio.astype("float32")
        audio = audio - float(np.mean(audio))
        peak = float(np.max(np.abs(audio)))
        if 1e-4 < peak < 0.7:
            gain = min(0.85 / peak, 15.0)
            audio = np.clip(audio * gain, -1.0, 1.0)
        return audio.astype("float32")

    def record_audio(
        self,
        max_duration_sec: float = 8.0,
        sample_rate: int = 16000,
        silence_threshold: float = 0.006,
        silence_duration_sec: float = 1.2,
        stop_event: Optional[threading.Event] = None,
        device: Optional[int] = None,
    ) -> np.ndarray:
        """
        Record mono 16 kHz float32 audio with a 0.4s pre-roll buffer,
        adaptive trailing-silence stop, and optional manual stop_event.
        """
        if sd is None:
            raise RuntimeError("sounddevice is not installed. Run: pip install sounddevice")

        chunk_sec = 0.1
        chunk_samples = int(sample_rate * chunk_sec)
        max_chunks = int(max_duration_sec / chunk_sec)
        silence_chunks_needed = int(silence_duration_sec / chunk_sec)

        pre_roll: deque[np.ndarray] = deque(maxlen=4)  # 0.4s before speech
        frames: list[np.ndarray] = []
        heard_speech = False
        silent_chunks = 0
        raw_peak = 0.0

        try:
            with sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                device=device,
            ) as stream:
                for _ in range(max_chunks):
                    if stop_event is not None and stop_event.is_set():
                        break
                    data, _overflow = stream.read(chunk_samples)
                    mono = data[:, 0].copy()
                    chunk_peak = float(np.max(np.abs(mono)))
                    if chunk_peak > raw_peak:
                        raw_peak = chunk_peak
                    rms = float(np.sqrt(np.mean(mono ** 2)))

                    if not heard_speech:
                        pre_roll.append(mono)
                        if rms >= silence_threshold:
                            heard_speech = True
                            frames.extend(pre_roll)
                            pre_roll.clear()
                            silent_chunks = 0
                    else:
                        frames.append(mono)
                        if rms >= silence_threshold * 0.8:
                            silent_chunks = 0
                        else:
                            silent_chunks += 1
                            if silent_chunks >= silence_chunks_needed:
                                break
        except Exception as exc:
            raise RuntimeError(
                f"Microphone error ({exc}). Check that a microphone is connected and permissions are granted."
            ) from exc

        if raw_peak == 0.0:
            raise RuntimeError(
                "Microphone captured silence (0.0).\n"
                "On macOS, grant Microphone access to your terminal/IDE/Python under "
                "System Settings → Privacy & Security → Microphone."
            )

        if not frames:
            if pre_roll:
                frames = list(pre_roll)
            else:
                return np.zeros(0, dtype="float32")

        audio = np.concatenate(frames).astype("float32")
        return self._normalize_audio(audio)

    def transcribe(
        self,
        audio: np.ndarray,
        on_state: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Transcribe 16 kHz float32 mono audio using lightweight faster-whisper."""
        if audio.size < 1600:  # < 0.1s
            return ""
        self._ensure_model(on_state=on_state)
        audio = self._normalize_audio(audio)

        # Use vad_filter=False so short 1-3 word search queries aren't dropped
        segments, _info = self._whisper.transcribe(
            audio,
            beam_size=2,
            best_of=1,
            language=self.language,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
            initial_prompt="Photo search query: beach, car, food, dog, receipts, screenshots.",
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        # Clean trailing punctuation that hurts exact OCR/keyword matching
        text = text.strip(" .,!?;:\"'")
        return text

    def listen_and_transcribe(
        self,
        on_state: Optional[Callable[[str], None]] = None,
        max_duration_sec: float = 8.0,
        stop_event: Optional[threading.Event] = None,
        device: Optional[int] = None,
    ) -> str:
        """Record from microphone and transcribe, emitting UI state updates."""
        err = self.check_dependencies()
        if err:
            raise RuntimeError(err)

        # Warm the lightweight model before recording so transcription is instant
        self._ensure_model(on_state=on_state)

        if on_state:
            on_state("Listening... Speak now (click ⏹ to stop)")
        audio = self.record_audio(
            max_duration_sec=max_duration_sec,
            stop_event=stop_event,
            device=device,
        )

        if on_state:
            on_state("Transcribing...")
        return self.transcribe(audio, on_state=on_state)
