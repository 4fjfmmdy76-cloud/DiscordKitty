"""
Discord voice chatbot ("Kitty") - fully local MVP.

Flow:
  Discord voice audio -> faster-whisper (local STT) -> Ollama (local LLM)
  -> Kokoro ONNX (local TTS) -> Discord voice playback

No cloud APIs are used by the bot. (Discord itself is the chat/voice platform.)
"""

from __future__ import annotations

import asyncio
import logging
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import discord
import numpy as np
from discord.ext import commands, voice_recv

from .config import load_config
from .llm import OllamaLLM
from .stt import WhisperSTT
from .tts import KokoroTTS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("discordkitty")

# Discord voice PCM format (decoded): 48kHz, 16-bit signed, stereo
SAMPLE_RATE = 48000
CHANNELS = 2
SAMPLE_WIDTH = 2  # bytes (16-bit)
BYTES_PER_SEC = SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH

# Utterance detection tuning
SILENCE_SECONDS = 1.2      # how long silence means "user finished speaking"
MIN_SPEECH_SECONDS = 0.4   # ignore tiny blips
MAX_UTTERANCE_SECONDS = 20  # cap a single utterance
POLL_INTERVAL = 0.25


@dataclass
class UserBuffer:
    pcm: bytearray = field(default_factory=bytearray)
    last_audio_at: float = 0.0
    speech_started_at: float = 0.0

    @property
    def duration(self) -> float:
        return len(self.pcm) / BYTES_PER_SEC

    def clear(self) -> None:
        self.pcm.clear()
        self.last_audio_at = 0.0
        self.speech_started_at = 0.0


class UtteranceSink(voice_recv.AudioSink):
    """Collects decoded PCM per user for simple silence-based utterance detection."""

    def __init__(self) -> None:
        super().__init__()
        self.buffers: dict[int, UserBuffer] = {}
        self._lock = asyncio.Lock() if False else None  # sync writes from voice thread

    def wants_opus(self) -> bool:
        # We want decoded PCM so we can run STT/VAD easily.
        return False

    def write(self, user: discord.abc.User | discord.Member | None, data: voice_recv.VoiceData) -> None:
        if user is None or getattr(user, "bot", False):
            return
        pcm = data.pcm
        if not pcm:
            return

        buf = self.buffers.get(user.id)
        if buf is None:
            buf = UserBuffer()
            self.buffers[user.id] = buf

        now = time.monotonic()
        if not buf.pcm:
            buf.speech_started_at = now
        buf.pcm.extend(pcm)
        buf.last_audio_at = now

        # Safety cap: drop oldest audio if someone never stops.
        max_bytes = int(MAX_UTTERANCE_SECONDS * BYTES_PER_SEC)
        if len(buf.pcm) > max_bytes:
            buf.pcm[:] = buf.pcm[-max_bytes:]

    def cleanup(self) -> None:
        self.buffers.clear()

    def pop_ready_utterances(self) -> list[tuple[int, bytes]]:
        """Return completed utterances (user_id, pcm_bytes) that ended with silence."""
        now = time.monotonic()
        ready: list[tuple[int, bytes]] = []
        for user_id, buf in list(self.buffers.items()):
            if not buf.pcm:
                continue
            silence = now - buf.last_audio_at
            if silence < SILENCE_SECONDS:
                continue
            duration = buf.duration
            pcm = bytes(buf.pcm)
            buf.clear()
            if duration < MIN_SPEECH_SECONDS:
                continue
            ready.append((user_id, pcm))
        return ready


def pcm_to_wav(pcm: bytes, out_path: Path) -> Path:
    """Convert 48kHz stereo 16-bit PCM to a mono 16kHz WAV for Whisper."""
    if not pcm:
        raise ValueError("No audio data")

    # Ensure even number of samples for int16 stereo.
    usable = len(pcm) - (len(pcm) % (CHANNELS * SAMPLE_WIDTH))
    if usable <= 0:
        raise ValueError("Audio buffer too small")
    audio = np.frombuffer(pcm[:usable], dtype=np.int16).reshape(-1, CHANNELS)

    # Downmix stereo -> mono.
    mono = audio.mean(axis=1).astype(np.int16)

    # Resample 48kHz -> 16kHz (exact factor of 3).
    mono_16k = mono[::3]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(16000)
        wf.writeframes(mono_16k.tobytes())
    return out_path


class KittyBot(commands.Bot):
    def __init__(self) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.voice_states = True
        intents.guilds = True
        super().__init__(command_prefix="!", intents=intents)

        self.cfg = load_config()
        self.stt = WhisperSTT(model_size=self.cfg.whisper_model, device=self.cfg.whisper_device)
        self.tts = KokoroTTS(self.cfg)
        self.llm = OllamaLLM(self.cfg)

        self.sink: UtteranceSink | None = None
        self.listen_task: asyncio.Task | None = None
        self.processing_lock = asyncio.Lock()
        self.tmp_dir = Path("tmp")

    async def setup_hook(self) -> None:
        self.add_command(join)
        self.add_command(leave)
        self.add_command(reset)
        self.add_command(say)

    async def on_ready(self) -> None:
        log.info("Logged in as %s (%s)", self.user, self.user and self.user.id)
        log.info("Commands: !join  !leave  !reset  !say <text>")

    async def start_listening(self, vc: voice_recv.VoiceRecvClient) -> None:
        self.stop_listening(vc)
        self.sink = UtteranceSink()
        vc.listen(self.sink)
        self.listen_task = asyncio.create_task(self._listen_loop(vc))
        log.info("Listening loop started")

    def stop_listening(self, vc: voice_recv.VoiceRecvClient | None = None) -> None:
        if self.listen_task and not self.listen_task.done():
            self.listen_task.cancel()
        self.listen_task = None

        if vc is not None:
            try:
                vc.stop_listening()
            except Exception:
                pass

        if self.sink is not None:
            try:
                self.sink.cleanup()
            except Exception:
                pass
        self.sink = None

    async def _listen_loop(self, vc: voice_recv.VoiceRecvClient) -> None:
        try:
            while True:
                await asyncio.sleep(POLL_INTERVAL)
                if not vc.is_connected():
                    return
                if self.sink is None:
                    return
                if self.processing_lock.locked():
                    continue  # don't pile up; let current reply finish

                utterances = self.sink.pop_ready_utterances()
                for user_id, pcm in utterances:
                    # Process one at a time to keep replies coherent.
                    await self._handle_utterance(vc, user_id, pcm)
        except asyncio.CancelledError:
            return
        except Exception:
            log.exception("Listen loop crashed")

    async def _handle_utterance(self, vc: voice_recv.VoiceRecvClient, user_id: int, pcm: bytes) -> None:
        async with self.processing_lock:
            wav_path = self.tmp_dir / "utterance.wav"
            try:
                pcm_to_wav(pcm, wav_path)
                user_text = await asyncio.to_thread(self.stt.transcribe, wav_path)
                if not user_text:
                    return

                # Ignore very short noise transcriptions.
                if len(user_text.strip()) < 2:
                    return

                log.info("User %s said: %s", user_id, user_text)
                reply = await self.llm.reply(user_text)
                if not reply:
                    return

                tts_path = await asyncio.to_thread(self.tts.synthesize, reply, self.tmp_dir)
                await self._play_audio(vc, tts_path)
            except Exception:
                log.exception("Failed to handle utterance")
            finally:
                # Best-effort cleanup of temp files.
                for p in (wav_path,):
                    try:
                        if p.exists():
                            p.unlink()
                    except Exception:
                        pass
                # Drop any audio buffered while we were thinking/speaking.
                if self.sink is not None:
                    for buf in self.sink.buffers.values():
                        buf.clear()

    async def _play_audio(self, vc: voice_recv.VoiceRecvClient, audio_path: Path) -> None:
        if not vc.is_connected():
            return

        # Wait for any current playback to finish.
        while vc.is_playing():
            await asyncio.sleep(0.1)

        source = discord.FFmpegPCMAudio(str(audio_path))
        done = asyncio.get_running_loop().create_future()

        def _after(err: Exception | None) -> None:
            if err:
                log.error("Playback error: %s", err)
            if not done.done():
                done.get_loop().call_soon_threadsafe(done.set_result, True)

        vc.play(source, after=_after)
        await done

        # Clean up the generated reply file.
        try:
            audio_path.unlink(missing_ok=True)
        except Exception:
            pass


bot = KittyBot()


@commands.command(name="join")
async def join(ctx: commands.Context) -> None:
    """Join your voice channel and start listening."""
    if not ctx.author.voice or not ctx.author.voice.channel:
        await ctx.reply("Join a voice channel first, then run `!join`.")
        return

    channel = ctx.author.voice.channel
    if ctx.voice_client and ctx.voice_client.is_connected():
        vc = ctx.voice_client
        if vc.channel != channel:
            await vc.move_to(channel)
    else:
        vc = await channel.connect(cls=voice_recv.VoiceRecvClient)

    assert isinstance(vc, voice_recv.VoiceRecvClient)
    await bot.start_listening(vc)
    await ctx.reply("Kitty is here. I'm listening. (Use `!leave` to stop, `!reset` to clear memory.)")


@commands.command(name="leave")
async def leave(ctx: commands.Context) -> None:
    """Leave the voice channel."""
    vc = ctx.voice_client
    if not vc:
        await ctx.reply("I'm not in a voice channel.")
        return

    if isinstance(vc, voice_recv.VoiceRecvClient):
        bot.stop_listening(vc)
    else:
        bot.stop_listening(None)
    await vc.disconnect()
    await ctx.reply("Bye for now.")


@commands.command(name="reset")
async def reset(ctx: commands.Context) -> None:
    """Clear Kitty's conversation memory."""
    bot.llm.reset()
    await ctx.reply("Memory cleared. Fresh start.")


@commands.command(name="say")
async def say(ctx: commands.Context, *, text: str) -> None:
    """Text chat with Kitty (useful for testing without voice)."""
    reply = await bot.llm.reply(text)
    await ctx.reply(reply or "...")


def main() -> None:
    if not bot.cfg.discord_token or bot.cfg.discord_token == "put-your-token-here":
        raise SystemExit("Set DISCORD_TOKEN in .env (see .env.example).")
    bot.run(bot.cfg.discord_token)


if __name__ == "__main__":
    main()
