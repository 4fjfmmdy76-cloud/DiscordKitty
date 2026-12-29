# DiscordKitty

A minimal, **fully local** Discord voice chatbot with a custom personality.

You talk in a Discord voice channel; Kitty listens, thinks, and replies out loud in character.

## What it does

```text
Your voice (Discord VC)
  -> faster-whisper (local speech-to-text)
  -> Ollama LLM (local, in-character)
  -> Kokoro ONNX (local, high-quality text-to-speech)
  -> spoken reply back in the voice channel
```

**No cloud APIs, no third-party inference services.** Everything runs on your machine.
(Discord is the transport platform; the bot, STT, LLM, and TTS all run locally.)

## Why this TTS

This prototype uses **Kokoro-82M (ONNX)** for speech:

- **High quality** for a local model (natural prosody, clear voice)
- **Fast** on CPU via ONNX Runtime (good "voice call" responsiveness)
- **Free & local** (no API keys, no usage limits)
- **Simple** to run (one model file + one voices file)

You can change the voice with `KOKORO_VOICE` in `.env` (e.g. `af_heart`, `af_bella`, `am_michael`, `bf_emma`).

## Prerequisites

- **Python 3.10+**
- **FFmpeg** installed and on your `PATH` (required for Discord voice playback)
- **Ollama** installed and running locally: https://ollama.com
- A local Ollama model pulled (small/fast recommended for voice):
  ```bash
  ollama pull llama3.2:3b
  ```
- A Discord bot token (free)

## Setup

1. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the local TTS model (one-time)**
   ```bash
   python scripts/download_tts_models.py
   ```
   This downloads the Kokoro ONNX model + voices into `models/`.

4. **Configure environment**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set `DISCORD_TOKEN`. Adjust `OLLAMA_MODEL` / `KOKORO_VOICE` if you like.

5. **Create the Discord bot (Discord Developer Portal)**
   - Create an application + bot, copy the bot token.
   - Enable intents: **Guilds**, **Voice States**, **Message Content**.
   - Invite the bot to a private server with permissions: **View Channels**, **Connect**, **Speak**.

## Run

Make sure Ollama is running (`ollama serve`), then:

```bash
python -m src.bot
```

In Discord (in your private server):
1. Join a voice channel.
2. Type `!join` in a text channel.
3. Talk. Kitty will listen, then reply in voice.
4. `!leave` to disconnect, `!reset` to clear conversation memory.

Text-only test (no voice needed): `!say hello there`

## Customize the personality

Edit `persona.txt`. This is the character's system prompt (name, style, rules). Keep the "short replies" rule for the best voice experience.

## Project layout

```text
discordkitty/
  src/
    bot.py      # Discord bot, voice receive/playback loop
    stt.py      # local speech-to-text (faster-whisper)
    llm.py      # local LLM chat (Ollama) + memory
    tts.py      # local TTS (Kokoro ONNX)
    config.py   # env config
  scripts/
    download_tts_models.py
  persona.txt   # Kitty's character prompt
  .env.example
  requirements.txt
```

## Tuning notes

- **Faster responses:** use a smaller Whisper model (`WHISPER_MODEL=tiny` or `base`) and a small LLM (`llama3.2:3b`).
- **Better transcription:** set `WHISPER_MODEL=small` (slower on CPU).
- **Different voice:** change `KOKORO_VOICE` (see Kokoro voice list).
- **GPU:** set `WHISPER_DEVICE=cuda` if you have a CUDA-capable setup; Kokoro ONNX runs via ONNX Runtime (CPU by default).

## Notes / limitations (MVP)

- Voice turn-taking is silence-based (simple VAD by pause detection), not full duplex interruption.
- One active conversation at a time (single-process MVP).
- Discord bot voice receive can be sensitive to FFmpeg/PyNaCl setup; if audio isn't heard, check logs and FFmpeg installation.
- The model download is a one-time setup step; inference is fully local afterward.
