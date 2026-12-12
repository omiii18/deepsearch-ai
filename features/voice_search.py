"""
Offline Local Voice Search (Speech-to-Text) for DeepSearch AI.

Uses `sounddevice` + `numpy` for microphone capture with silence detection
and `faster-whisper` (int8 local CPU) for offline transcription.
"""

from __future__ import annotations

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


class VoiceSearchEngine:
    """Offline microphone capture + faster-whisper STT engine."""

    def __init__(self, model_size: str = "base", compute_type: str = "int8") -> None:
        self.model_size = model_size
        self.compute_type = compute_type
        self._whisper: Optional[object] = None

    @staticmethod
    def check_dependencies() -> Optional[str]:
        missing = []
        if sd is None:
            missing.append("sounddevice")
        if WhisperModel is None:
            missing.append("faster-whisper")
        if missing:
            return f"Missing voice search packages: {', '.join(missing)}.\nInstall with: pip install {' '.join(missing)}"
        return None

    def _ensure_model(self) -> None:
        err = self.check_dependencies()
        if err:
            raise RuntimeError(err)
        if self._whisper is None:
            self._whisper = WhisperModel(self.model_size, device="cpu", compute_type=self.compute_type)

    def record_audio(
        self,
        max_duration_sec: float = 6.0,
        sample_rate: int = 16000,
        silence_threshold: float = 0.012,
        silence_duration_sec: float = 1.3,
    ) -> np.ndarray:
        """
        Record mono 16kHz float32 audio from the default microphone with
        automatic trailing-silence stop.
        """
        if sd is None:
            raise RuntimeError("sounddevice is not installed. Run: pip install sounddevice")

        chunk_sec = 0.1
        chunk_samples = int(sample_rate * chunk_sec)
        max_chunks = int(max_duration_sec / chunk_sec)
        silence_chunks_needed = int(silence_duration_sec / chunk_sec)

        frames = []
        heard_speech = False
        silent_chunks = 0

        try:
            with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32") as stream:
                for _ in range(max_chunks):
                    data, _ = stream.read(chunk_samples)
                    mono = data[:, 0].copy()
                    frames.append(mono)
                    rms = float(np.sqrt(np.mean(mono ** 2)))
                    if rms >= silence_threshold:
                        heard_speech = True
                        silent_chunks = 0
                    elif heard_speech:
                        silent_chunks += 1
                        if silent_chunks >= silence_chunks_needed:
                            break
        except Exception as exc:
            raise RuntimeError(
                f"Microphone error ({exc}). Check that a microphone is connected and permissions are granted."
            ) from exc

        if not frames:
            return np.zeros(0, dtype="float32")
        audio = np.concatenate(frames).astype("float32")
        if float(np.max(np.abs(audio))) == 0.0:
            raise RuntimeError(
                "Microphone captured silence (0.0).\n"
                "On macOS, grant Microphone access to your terminal/IDE/Python under "
                "System Settings → Privacy & Security → Microphone."
            )
        return audio

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe 16kHz float32 mono audio using faster-whisper."""
        if audio.size == 0:
            return ""
        self._ensure_model()
        segments, _info = self._whisper.transcribe(audio, beam_size=3, vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text

    def listen_and_transcribe(
        self,
        on_state: Optional[Callable[[str], None]] = None,
        max_duration_sec: float = 6.0,
    ) -> str:
        """Record from microphone and transcribe, emitting UI state updates."""
        err = self.check_dependencies()
        if err:
            raise RuntimeError(err)

        if on_state:
            on_state("Listening...")
        audio = self.record_audio(max_duration_sec=max_duration_sec)

        if on_state:
            on_state("Transcribing...")
        return self.transcribe(audio)
