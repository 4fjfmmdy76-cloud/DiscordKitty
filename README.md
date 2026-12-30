# DiscordKitty

A local-first Discord voice chatbot with a custom personality.

You talk in a Discord voice channel; Kitty listens, thinks, and replies out loud in character.

> **Privacy model:** STT, LLM, and TTS run locally on your machine. Discord is only the transport platform (voice/text passes through Discord as part of normal bot operation).

## What it does

```text
Your voice (Discord VC)
  -> faster-whisper (local speech-to-text)
  -> Ollama LLM (local, in-character)
  -> Kokoro ONNX (local, high-quality text-to-speech)
  -> spoken reply back in the voice channel
```

## Features

- **Fully local AI stack** (no cloud inference APIs)
- **High-quality local TTS** using Kokoro ONNX (configurable voice)
- **Character/personality** via `persona.txt`
- **Voice conversation loop** with silence-based turn taking
- **Barge-in**: start speaking and Kitty stops talking
- **Per-server memory** (in-memory, reset with `!reset`)
- **Text fallback** (`!say`) and TTS test (`!voice`)
- **Preflight checks** for common setup issues
- **Configurable** via `.env` (models, voice, logging, access controls)

## Quickstart (Linux/macOS)

### Prerequisites

- Python 3.10+
- [FFmpeg](https://ffmpeg.org/) on your `PATH`
- [Ollama](https://ollama.com/) installed and running
- A Discord bot token

### 1) Setup

```bash
git clone https://github.com/<your-username>/discordkitty.git
cd discordkitty
./scripts/setup.sh
```

Or manually:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python scripts/download_tts_models.py
```

### 2) Pull a local model (Ollama)

```bash
ollama pull llama3.2:3b
```

### 3) Configure

Edit `.env` and set `DISCORD_TOKEN`.

Create a Discord bot in the [Discord Developer Portal](https://discord.com/developers/applications):
- Create an application + bot, copy the bot token.
- Enable intents: **Message Content**, **Voice States**, **Guilds**.
- Invite the bot to a private server with permissions: **View Channels**, **Connect**, **Speak**, **Send Messages**, **Read Message History**.

### 4) Run

```bash
./scripts/run.sh
# or
python scripts/preflight.py
python -m src.bot
```

## Windows (PowerShell)

```powershell
git clone https://github.com/<your-username>/discordkitty.git
cd discordkitty
.\scripts\setup.ps1
# Edit .env, then:
.\scripts\run.ps1
```

## Discord commands

| Command | Description |
|---|---|
| `!join` | Join your current voice channel and start listening |
| `!leave` | Leave the voice channel |
| `!reset` | Clear conversation memory for this server |
| `!say <text>` | Text chat (no voice needed) |
| `!voice <text>` | Speak text in voice channel (TTS test) |
| `!ptt` | Push-to-talk fallback: listen for the next utterance |
| `!status` | Show current config/status |

## Configuration

See `.env.example` for all options. Key ones:

- `OLLAMA_MODEL` - local LLM model (default: `llama3.2:3b`)
- `KOKORO_VOICE` - TTS voice (default: `af_heart`)
- `WHISPER_MODEL` - STT model (`tiny`/`base`/`small`/`medium`, default: `base`)
- `SILENCE_SECONDS`, `MIN_SPEECH_SECONDS`, `MAX_UTTERANCE_SECONDS` - turn-taking tuning
- `BARGE_IN` - stop speaking when user starts talking (`true`/`false`)
- `LOG_LEVEL` - `DEBUG`, `INFO`, `WARNING`, `ERROR`
- `LOG_TRANSCRIPTS` - log transcript/reply text (`false` by default for privacy)
- `ALLOWED_GUILD_IDS`, `ALLOWED_USER_IDS` - optional access control (comma-separated IDs)

## Customize the personality

Edit `persona.txt`. This is the character's system prompt.

Tips for voice:
- Keep replies short (1-3 sentences)
- Use plain spoken language (no markdown/lists)
- Define tone, boundaries, and style clearly

## Troubleshooting

Run the preflight checker:

```bash
python scripts/preflight.py
```

Common issues:

- **`DISCORD_TOKEN is not set`**: edit `.env` with your real bot token.
- **FFmpeg not found**: install FFmpeg and make sure `ffmpeg` is on your `PATH`.
- **Ollama not reachable**: start Ollama (`ollama serve`) and confirm `OLLAMA_URL`.
- **Model not found**: run `ollama pull <model>`.
- **Kokoro model missing**: run `python scripts/download_tts_models.py`.
- **Bot joins but doesn’t hear you**: confirm Discord bot permissions/intents, check logs, and make sure you’re speaking in the same voice channel. Voice receive depends on `discord-ext-voice-recv` + working FFmpeg/PyNaCl.
- **Slow replies**: use a smaller Whisper model (`tiny`/`base`) and a smaller Ollama model.

## Project layout

```text
discordkitty/
  src/
    bot.py      # Discord bot, voice receive/playback loop
    stt.py      # local speech-to-text (faster-whisper)
    llm.py      # local LLM chat (Ollama) + per-session memory
    tts.py      # local TTS (Kokoro ONNX)
    config.py   # env config + validation
  scripts/
    download_tts_models.py
    preflight.py
    setup.sh / setup.ps1
    run.sh / run.ps1
  persona.txt
  .env.example
  requirements.txt
```

## Security & privacy

- Audio transcription, LLM generation, and TTS synthesis run locally.
- Discord still handles voice/text transport.
- Keep `.env` private (never commit tokens).
- Transcript logging is off by default (`LOG_TRANSCRIPTS=false`).
- See [SECURITY.md](SECURITY.md).

## Model / license notes

- Project code is licensed under [MIT](LICENSE).
- Dependencies and models have their own licenses:
  - [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (model weights)
  - [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx)
  - [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
  - [Ollama](https://ollama.com/) and the model you choose
- Review model licenses before redistribution or commercial use.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Limitations (MVP)

- Silence-based turn taking (not full duplex conversation)
- Single-process bot (best for a small/private server)
- In-memory conversation history (resets on restart)
- Voice receive can be environment-sensitive (Discord/FFmpeg/PyNaCl setup)
