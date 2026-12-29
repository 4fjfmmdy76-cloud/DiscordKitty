import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str | None = None) -> str:
    value = os.getenv(name, default)
    if value is None or value == "":
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


@dataclass(frozen=True)
class Config:
    discord_token: str
    ollama_model: str
    ollama_url: str
    kokoro_model: Path
    kokoro_voices: Path
    kokoro_voice: str
    whisper_model: str
    whisper_device: str
    persona_path: Path
    max_history_turns: int = 20  # user+assistant pairs kept in memory


def load_config() -> Config:
    return Config(
        discord_token=_env("DISCORD_TOKEN"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/"),
        kokoro_model=Path(os.getenv("KOKORO_MODEL", "models/kokoro-v1.0.onnx")),
        kokoro_voices=Path(os.getenv("KOKORO_VOICES", "models/voices-v1.0.bin")),
        kokoro_voice=os.getenv("KOKORO_VOICE", "af_heart"),
        whisper_model=os.getenv("WHISPER_MODEL", "base"),
        whisper_device=os.getenv("WHISPER_DEVICE", "cpu"),
        persona_path=Path(os.getenv("PERSONA_PATH", "persona.txt")),
    )
