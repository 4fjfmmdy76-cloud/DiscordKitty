$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$venvPython = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
  $venvPython = "python"
}

& $venvPython scripts/preflight.py
& $venvPython -m src.bot
