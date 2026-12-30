"""
Download Kokoro ONNX model files for local, high-quality TTS.

This is a one-time setup step. After download, TTS runs fully offline.

Usage:
  python scripts/download_tts_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.request import urlretrieve

MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"

DEST_DIR = Path("models")


def _download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"Already exists: {dest}")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}")
    print(f"  -> {dest}")

    def report(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(block_num * block_size, total_size)
        pct = downloaded * 100 / total_size
        mb = downloaded / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        print(f"\r  {pct:5.1f}% ({mb:,.1f}/{total_mb:,.1f} MB)", end="", flush=True)

    urlretrieve(url, tmp, reporthook=report)  # noqa: S310 - fixed, known model URL
    print()
    tmp.replace(dest)
    print(f"Saved: {dest}")


def main() -> int:
    print("Downloading Kokoro TTS model files (one-time setup)...\n")
    _download(MODEL_URL, DEST_DIR / "kokoro-v1.0.onnx")
    _download(VOICES_URL, DEST_DIR / "voices-v1.0.bin")
    print("\nDone. TTS will run fully locally from the models/ directory.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
