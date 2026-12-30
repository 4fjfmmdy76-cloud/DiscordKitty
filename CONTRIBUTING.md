# Contributing to DiscordKitty

Thanks for your interest in improving DiscordKitty.

## Ground rules

- Keep the project **local-first** and **privacy-friendly**. Do not add cloud AI dependencies by default.
- Keep changes small and easy to review.
- Test your change locally before opening a PR.

## Development setup

```bash
git clone <your-fork-url>
cd discordkitty
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
cp .env.example .env
python scripts/download_tts_models.py
```

You will also need FFmpeg and a running local Ollama instance for end-to-end voice testing.

## Before opening a PR

Run the basic checks:

```bash
python -m py_compile src/*.py scripts/*.py
python scripts/preflight.py --skip-discord
```

If you changed behavior, update `README.md` and `.env.example` as needed.

## Reporting bugs

Please use the bug report issue template and include:

- OS and Python version
- FFmpeg version (`ffmpeg -version`)
- Ollama version/model (`ollama --version`, model name)
- Relevant logs (redact tokens and personal data)

## Security / privacy

- Never commit `.env`, tokens, or personal audio recordings.
- Do not include real user transcripts in issues unless they are fully redacted.
- See `SECURITY.md` for reporting security concerns.
