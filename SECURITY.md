# Security & Privacy

## Reporting a security issue

If you find a security issue (for example: token exposure, unsafe file handling, or a dependency vulnerability with impact), please **do not** open a public issue with exploit details.

Instead, contact the repository maintainer privately through GitHub. If private contact is not available, open a minimal issue without sensitive details and ask for a private channel.

## Privacy model

DiscordKitty is designed to run locally:

- Speech-to-text (faster-whisper) runs locally.
- LLM inference uses a local Ollama instance.
- Text-to-speech (Kokoro ONNX) runs locally.

Discord is the transport platform: voice/text data passes through Discord's service as part of normal Discord bot operation.

## Operational safety

- Keep your `DISCORD_TOKEN` secret. Never commit `.env`.
- Do not expose your Ollama instance publicly.
- Review logs before sharing them; redact tokens, user IDs, and transcripts if sensitive.
- If you publish binaries, ensure they do not contain embedded secrets.
