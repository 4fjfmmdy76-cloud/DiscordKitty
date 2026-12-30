$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

Write-Host "==> DiscordKitty setup"

if (-not (Test-Path ".venv")) {
  Write-Host "==> Creating virtual environment (.venv)"
  py -3 -m venv .venv
}

$venvPython = ".\.venv\Scripts\python.exe"

Write-Host "==> Installing Python dependencies"
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r requirements.txt

if (-not (Test-Path ".env")) {
  Write-Host "==> Creating .env from .env.example"
  Copy-Item .env.example .env
  Write-Host "    Edit .env and set DISCORD_TOKEN before running the bot."
} else {
  Write-Host "==> .env already exists (leaving it unchanged)"
}

Write-Host "==> Downloading local TTS model files (one-time)"
& $venvPython scripts/download_tts_models.py

Write-Host ""
Write-Host "==> Running preflight checks (Discord/Ollama checks may warn until configured)"
try { & $venvPython scripts/preflight.py } catch { }

Write-Host ""
Write-Host "Setup complete."
Write-Host "Next: edit .env, make sure Ollama is running, then run: .\scripts\run.ps1"
