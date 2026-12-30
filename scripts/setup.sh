#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "==> DiscordKitty setup"

if [ ! -d ".venv" ]; then
  echo "==> Creating virtual environment (.venv)"
  python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "==> Installing Python dependencies"
python -m pip install --upgrade pip
pip install -r requirements.txt

if [ ! -f ".env" ]; then
  echo "==> Creating .env from .env.example"
  cp .env.example .env
  echo "    Edit .env and set DISCORD_TOKEN before running the bot."
else
  echo "==> .env already exists (leaving it unchanged)"
fi

echo "==> Downloading local TTS model files (one-time)"
python scripts/download_tts_models.py

echo
echo "==> Running preflight checks (Discord/Ollama checks may warn until configured)"
python scripts/preflight.py || true

echo
echo "Setup complete."
echo "Next: edit .env, make sure Ollama is running, then run: ./scripts/run.sh"
