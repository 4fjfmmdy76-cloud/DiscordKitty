import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


class ConfigError(RuntimeError):
    pass


def _env(name: str, default: str | None = None) -> str:
    value = os.getenv(name, default)
    if value is None or value == "":
        raise ConfigError(f"Missing required environment variable: {name}")
    return value


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as e:
        raise ConfigError(f"{name} must be a number (got {raw!r})") from e


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{name} must be true/false (got {raw!r})")


def _id_set(name: str) -> set[int]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return set()
    out: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if not part.isdigit():
            raise ConfigError(f"{name} must be a comma-separated list of numeric IDs (got {part!r})")
        out.add(int(part))
    return out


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
    silence_seconds: float = 1.2
    min_speech_seconds: float = 0.4
    max_utterance_seconds: float = 20.0
    barge_in: bool = True
    log_level: str = "INFO"
    log_transcripts: bool = False
    allowed_guild_ids: set[int] = field(default_factory=set)
    allowed_user_ids: set[int] = field(default_factory=set)


def load_config() -> Config:
    token = _env("DISCORD_TOKEN")
    if token == "put-your-token-here":
        raise ConfigError(
            "DISCORD_TOKEN is still set to the placeholder. "
            "Edit .env and set your real Discord bot token."
        )

    whisper_device = os.getenv("WHISPER_DEVICE", "cpu").strip().lower() or "cpu"
    if whisper_device not in {"cpu", "cuda", "auto"}:
        raise ConfigError("WHISPER_DEVICE must be one of: cpu, cuda, auto")

    log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO"
    if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
        raise ConfigError("LOG_LEVEL must be one of: DEBUG, INFO, WARNING, ERROR")

    silence_seconds = _float("SILENCE_SECONDS", 1.2)
    min_speech_seconds = _float("MIN_SPEECH_SECONDS", 0.4)
    max_utterance_seconds = _float("MAX_UTTERANCE_SECONDS", 20.0)
    if silence_seconds <= 0 or min_speech_seconds <= 0 or max_utterance_seconds <= 0:
        raise ConfigError("SILENCE_SECONDS, MIN_SPEECH_SECONDS, and MAX_UTTERANCE_SECONDS must be > 0")
    if min_speech_seconds > max_utterance_seconds:
        raise ConfigError("MIN_SPEECH_SECONDS cannot be greater than MAX_UTTERANCE_SECONDS")

    persona_path = Path(os.getenv("PERSONA_PATH", "persona.txt"))
    if not persona_path.exists():
        raise ConfigError(f"Persona file not found: {persona_path}")

    return Config(
        discord_token=token,
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:3b").strip() or "llama3.2:3b",
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434").strip().rstrip("/"),
        kokoro_model=Path(os.getenv("KOKORO_MODEL", "models/kokoro-v1.0.onnx")),
        kokoro_voices=Path(os.getenv("KOKORO_VOICES", "models/voices-v1.0.bin")),
        kokoro_voice=os.getenv("KOKORO_VOICE", "af_heart").strip() or "af_heart",
        whisper_model=os.getenv("WHISPER_MODEL", "base").strip() or "base",
        whisper_device=whisper_device,
        persona_path=persona_path,
        silence_seconds=silence_seconds,
        min_speech_seconds=min_speech_seconds,
        max_utterance_seconds=max_utterance_seconds,
        barge_in=_bool("BARGE_IN", True),
        log_level=log_level,
        log_transcripts=_bool("LOG_TRANSCRIPTS", False),
        allowed_guild_ids=_id_set("ALLOWED_GUILD_IDS"),
        allowed_user_ids=_id_set("ALLOWED_USER_IDS"),
    )
