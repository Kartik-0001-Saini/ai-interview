"""Local speech-to-text helper using faster-whisper (free, offline, no API key)."""

from __future__ import annotations

import io
import os
from typing import Any

WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL") or "base"


class SpeechToTextError(Exception):
    """Raised when local audio transcription fails or faster-whisper is missing."""


def is_whisper_available() -> bool:
    """Return True if the faster_whisper package is importable."""
    try:
        import faster_whisper  # noqa: F401

        return True
    except ImportError:
        return False


def load_whisper_model(model_size: str = WHISPER_MODEL_SIZE) -> Any:
    """Load the local faster-whisper model on CPU with int8 quantization."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise SpeechToTextError(
            "faster-whisper is not installed. Run `pip install faster-whisper` "
            "to enable offline voice answers."
        ) from exc

    try:
        return WhisperModel(model_size, device="cpu", compute_type="int8")
    except Exception as exc:
        raise SpeechToTextError(f"Could not initialize faster-whisper: {exc}") from exc


def transcribe_audio_bytes(audio_bytes: bytes, model: Any) -> str:
    """Transcribe WAV/audio bytes locally using a loaded faster-whisper model."""
    if not audio_bytes:
        raise SpeechToTextError("Recorded audio was empty.")

    try:
        segments, _info = model.transcribe(io.BytesIO(audio_bytes), beam_size=5)
        text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
    except Exception as exc:
        raise SpeechToTextError(f"Local transcription failed: {exc}") from exc

    cleaned = text.strip()
    if not cleaned:
        raise SpeechToTextError("No speech detected in the recording. Please try again.")
    return cleaned
