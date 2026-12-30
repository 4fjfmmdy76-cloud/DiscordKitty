"""
Local speech-to-text using faster-whisper.

Runs fully on-device (CPU by default). No cloud APIs.
"""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)


class WhisperSTT:
    def __init__(self, model_size: str = "base", device: str = "cpu", log_transcripts: bool = False) -> None:
        self.model_size = model_size
        self.device = device
        self.log_transcripts = log_transcripts
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        from faster_whisper import WhisperModel  # type: ignore

        # int8 is fast and memory-friendly on CPU; float16 is good on CUDA.
        compute_type = "int8" if self.device == "cpu" else "float16"
        log.info("Loading faster-whisper model '%s' (%s, %s)...", self.model_size, self.device, compute_type)
        self._model = WhisperModel(self.model_size, device=self.device, compute_type=compute_type)
        log.info("Whisper STT ready")

    def transcribe(self, audio_path: Path) -> str:
        """Transcribe a WAV/PCM audio file to text."""
        self._ensure_loaded()
        assert self._model is not None

        segments, _info = self._model.transcribe(
            str(audio_path),
            beam_size=5,
            vad_filter=True,  # ignore non-speech segments
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        if self.log_transcripts:
            log.info("STT: %r", text)
        else:
            log.info("STT transcribed (%d chars)", len(text))
        return text
