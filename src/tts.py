"""
Local, high-quality text-to-speech using Kokoro ONNX.

Kokoro is a lightweight, high-quality TTS model that runs fully locally via ONNX
Runtime. No cloud APIs, no third-party services.

Model files are downloaded once by scripts/download_tts_models.py.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

import soundfile as sf

from .config import Config

log = logging.getLogger(__name__)


class KokoroTTS:
    def __init__(self, config: Config) -> None:
        self.model_path = config.kokoro_model
        self.voices_path = config.kokoro_voices
        self.voice = config.kokoro_voice
        self._kokoro = None

    def _ensure_loaded(self) -> None:
        if self._kokoro is not None:
            return

        if not self.model_path.exists() or not self.voices_path.exists():
            raise FileNotFoundError(
                "Kokoro model files not found.\n"
                f"  Expected model:  {self.model_path}\n"
                f"  Expected voices: {self.voices_path}\n"
                "Run: python scripts/download_tts_models.py"
            )

        # Import here so the rest of the app can start even if TTS deps are missing.
        from kokoro_onnx import Kokoro  # type: ignore

        log.info("Loading Kokoro TTS model (local)...")
        self._kokoro = Kokoro(str(self.model_path), str(self.voices_path))
        log.info("Kokoro TTS ready (voice=%s)", self.voice)

    def synthesize(self, text: str, out_dir: Path) -> Path:
        """Synthesize text to a WAV file and return its path."""
        self._ensure_loaded()
        assert self._kokoro is not None

        text = " ".join(text.split()).strip()
        if not text:
            raise ValueError("Cannot synthesize empty text")

        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"reply-{uuid.uuid4().hex}.wav"

        # kokoro-onnx returns (samples, sample_rate)
        samples, sample_rate = self._kokoro.create(
            text,
            voice=self.voice,
            speed=1.0,
            lang="en-us",
        )

        sf.write(str(out_path), samples, sample_rate)
        log.info("TTS wrote %s (%.2fs)", out_path.name, len(samples) / float(sample_rate))
        return out_path
