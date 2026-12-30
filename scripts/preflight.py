"""
Preflight checks for DiscordKitty.

Checks local prerequisites and prints clear fix instructions.
Uses only the Python standard library so it can run before deps are installed.

Usage:
  python scripts/preflight.py
  python scripts/preflight.py --skip-discord --skip-ollama --skip-models
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path


def _load_dotenv(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def _get(name: str, dotenv: dict[str, str], default: str = "") -> str:
    return os.getenv(name) or dotenv.get(name) or default


def ok(msg: str) -> None:
    print(f"[OK]   {msg}")


def warn(msg: str) -> None:
    print(f"[WARN] {msg}")


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}")


def check_python() -> bool:
    if sys.version_info >= (3, 10):
        ok(f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
        return True
    fail(f"Python 3.10+ required (found {sys.version.split()[0]})")
    return False


def check_ffmpeg() -> bool:
    path = shutil.which("ffmpeg")
    if path:
        ok(f"FFmpeg found: {path}")
        return True
    fail("FFmpeg not found on PATH. Install it (e.g. `sudo apt install ffmpeg` / `brew install ffmpeg` / Windows: install FFmpeg and add to PATH).")
    return False


def check_env_file(dotenv: dict[str, str]) -> bool:
    if Path(".env").exists():
        ok(".env file present")
        return True
    warn(".env not found. Copy `.env.example` to `.env` and set DISCORD_TOKEN.")
    # Warning only: CI and first-run setups may not have .env yet.
    return True


def check_discord_token(dotenv: dict[str, str], skip: bool) -> bool:
    if skip:
        warn("Skipping Discord token check (--skip-discord)")
        return True
    token = _get("DISCORD_TOKEN", dotenv)
    if not token or token == "put-your-token-here":
        fail("DISCORD_TOKEN is not set. Put your bot token in .env (see .env.example).")
        return False
    # Don't print token.
    ok("DISCORD_TOKEN is set")
    return True


def check_kokoro(dotenv: dict[str, str], skip: bool) -> bool:
    if skip:
        warn("Skipping Kokoro model file check (--skip-models)")
        return True
    model = Path(_get("KOKORO_MODEL", dotenv, "models/kokoro-v1.0.onnx"))
    voices = Path(_get("KOKORO_VOICES", dotenv, "models/voices-v1.0.bin"))
    good = True
    if model.exists():
        ok(f"Kokoro model found: {model}")
    else:
        fail(f"Kokoro model missing: {model} (run `python scripts/download_tts_models.py`)")
        good = False
    if voices.exists():
        ok(f"Kokoro voices found: {voices}")
    else:
        fail(f"Kokoro voices missing: {voices} (run `python scripts/download_tts_models.py`)")
        good = False
    return good


def check_ollama(dotenv: dict[str, str], skip: bool) -> bool:
    if skip:
        warn("Skipping Ollama check (--skip-ollama)")
        return True
    base = _get("OLLAMA_URL", dotenv, "http://localhost:11434").rstrip("/")
    model = _get("OLLAMA_MODEL", dotenv, "llama3.2:3b")
    try:
        req = urllib.request.Request(f"{base}/api/tags", headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:  # noqa: S310 - local user-configured URL
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        fail(f"Could not reach Ollama at {base} ({e}). Start it with `ollama serve` and make sure it's installed.")
        return False

    ok(f"Ollama reachable at {base}")
    names = {m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)}
    # Also accept prefix match (tags like :latest)
    if model in names or any(n == model or n.startswith(model + ":") for n in names):
        ok(f"Ollama model available: {model}")
        return True

    warn(f"Ollama model '{model}' not found locally. Pull it with: `ollama pull {model}`")
    if names:
        sample = ", ".join(sorted(list(names))[:5])
        print(f"       Installed models (sample): {sample}")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="DiscordKitty preflight checks")
    parser.add_argument("--skip-discord", action="store_true", help="Skip DISCORD_TOKEN check")
    parser.add_argument("--skip-ollama", action="store_true", help="Skip Ollama reachability/model check")
    parser.add_argument("--skip-models", action="store_true", help="Skip local TTS model file check")
    args = parser.parse_args()

    dotenv = _load_dotenv(Path(".env"))
    print("DiscordKitty preflight\n")

    checks = [
        check_python(),
        check_ffmpeg(),
        check_env_file(dotenv),
        check_discord_token(dotenv, args.skip_discord),
        check_kokoro(dotenv, args.skip_models),
        check_ollama(dotenv, args.skip_ollama),
    ]

    passed = all(checks)
    print()
    if passed:
        print("All checks passed. You can run: python -m src.bot")
        return 0

    print("Some checks failed. Fix the items above, then run preflight again.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
