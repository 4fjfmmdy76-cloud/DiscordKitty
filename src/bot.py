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

from .config import ConfigError, load_config
from .llm import OllamaLLM
from .stt import WhisperSTT
from .tts import KokoroTTS

log = logging.getLogger("discordkitty")

# Discord voice PCM format (decoded): 48kHz, 16-bit signed, stereo
SAMPLE_RATE = 48000
CHANNELS = 2
SAMPLE_WIDTH = 2  # bytes (16-bit)
BYTES_PER_SEC = SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH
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

    def __init__(
        self,
        *,
        max_utterance_seconds: float,
        on_speech_start=None,
    ) -> None:
        super().__init__()
        self.buffers: dict[int, UserBuffer] = {}
        self.max_utterance_seconds = max_utterance_seconds
        self.on_speech_start = on_speech_start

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
        was_empty = not buf.pcm
        if was_empty:
            buf.speech_started_at = now
            if self.on_speech_start is not None:
                try:
                    self.on_speech_start(user.id)
                except Exception:
                    # Never let callback errors break voice receive.
                    pass

        buf.pcm.extend(pcm)
        buf.last_audio_at = now

        # Safety cap: drop oldest audio if someone never stops.
        max_bytes = int(self.max_utterance_seconds * BYTES_PER_SEC)
        if len(buf.pcm) > max_bytes:
            buf.pcm[:] = buf.pcm[-max_bytes:]

    def cleanup(self) -> None:
        for buf in self.buffers.values():
            buf.clear()
        self.buffers.clear()

    def pop_ready_utterances(self, *, silence_seconds: float, min_speech_seconds: float) -> list[tuple[int, bytes]]:
        """Return completed utterances (user_id, pcm_bytes) that ended with silence."""
        now = time.monotonic()
        ready: list[tuple[int, bytes]] = []
        for user_id, buf in list(self.buffers.items()):
            if not buf.pcm:
                continue
            silence = now - buf.last_audio_at
            if silence < silence_seconds:
                continue
            duration = buf.duration
            pcm = bytes(buf.pcm)
            buf.clear()
            if duration < min_speech_seconds:
                continue
            ready.append((user_id, pcm))
        return ready

    def has_speech(self) -> bool:
        return any(bool(b.pcm) for b in self.buffers.values())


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
        self.cfg = load_config()

        logging.basicConfig(
            level=getattr(logging, self.cfg.log_level, logging.INFO),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        logging.getLogger("discord").setLevel(max(logging.INFO, getattr(logging, self.cfg.log_level, logging.INFO)))
        logging.getLogger("httpx").setLevel(logging.WARNING)

        intents = discord.Intents.default()
        intents.message_content = True
        intents.voice_states = True
        intents.guilds = True
        super().__init__(command_prefix="!", intents=intents, help_command=commands.DefaultHelpCommand())

        self.stt = WhisperSTT(
            model_size=self.cfg.whisper_model,
            device=self.cfg.whisper_device,
            log_transcripts=self.cfg.log_transcripts,
        )
        self.tts = KokoroTTS(self.cfg)
        self.llm = OllamaLLM(self.cfg)

        self.sink: UtteranceSink | None = None
        self.listen_task: asyncio.Task | None = None
        self.processing_lock = asyncio.Lock()
        self.tmp_dir = Path("tmp")
        self._status_channel_id: int | None = None
        self._barge_in_requested = False

    async def setup_hook(self) -> None:
        # Commands are registered in main() after config is validated.
        return

    async def on_ready(self) -> None:
        log.info("Logged in as %s (%s)", self.user, self.user and self.user.id)
        log.info("Commands: !join !leave !reset !say <text> !voice <text> !status !ptt")

    async def on_command_error(self, ctx: commands.Context, error: Exception) -> None:
        if isinstance(error, commands.CommandNotFound):
            return
        if isinstance(error, commands.MissingRequiredArgument):
            await ctx.reply(f"Missing argument: {error.param.name}. Try `!help {ctx.command}`.")
            return
        log.exception("Command error", exc_info=error)
        await ctx.reply("Something went wrong running that command. Check the bot logs for details.")

    def is_allowed(self, ctx: commands.Context) -> bool:
        if self.cfg.allowed_guild_ids and ctx.guild and ctx.guild.id not in self.cfg.allowed_guild_ids:
            return False
        if self.cfg.allowed_user_ids and ctx.author.id not in self.cfg.allowed_user_ids:
            return False
        return True

    async def _send_status(self, message: str) -> None:
        if not self._status_channel_id:
            return
        channel = self.get_channel(self._status_channel_id)
        if channel is None:
            try:
                channel = await self.fetch_channel(self._status_channel_id)
            except Exception:
                return
        if isinstance(channel, (discord.TextChannel, discord.Thread, discord.VoiceChannel)):
            try:
                await channel.send(message)
            except Exception:
                pass

    async def start_listening(self, vc: voice_recv.VoiceRecvClient) -> None:
        self.stop_listening(vc)
        loop = asyncio.get_running_loop()

        def _on_speech_start(_user_id: int) -> None:
            # Barge-in: if Kitty is speaking and user starts talking, stop playback.
            if self.cfg.barge_in and vc.is_playing():
                self._barge_in_requested = True
                try:
                    loop.call_soon_threadsafe(vc.stop)
                except Exception:
                    pass

        self.sink = UtteranceSink(
            max_utterance_seconds=self.cfg.max_utterance_seconds,
            on_speech_start=_on_speech_start,
        )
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

                utterances = self.sink.pop_ready_utterances(
                    silence_seconds=self.cfg.silence_seconds,
                    min_speech_seconds=self.cfg.min_speech_seconds,
                )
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
            session_id = vc.guild.id if vc.guild else user_id
            try:
                pcm_to_wav(pcm, wav_path)
                user_text = await asyncio.to_thread(self.stt.transcribe, wav_path)
                if not user_text or len(user_text.strip()) < 2:
                    return

                if self.cfg.log_transcripts:
                    log.info("User %s said: %s", user_id, user_text)
                else:
                    log.info("User %s spoke (%d chars)", user_id, len(user_text))

                await self._send_status("Thinking...")
                reply = await self.llm.reply(session_id, user_text)
                if not reply:
                    return

                await self._send_status("Speaking...")
                tts_path = await asyncio.to_thread(self.tts.synthesize, reply, self.tmp_dir)
                await self._play_audio(vc, tts_path)
            except Exception:
                log.exception("Failed to handle utterance")
                await self._send_status("I hit an error processing that. Check logs.")
            finally:
                try:
                    if wav_path.exists():
                        wav_path.unlink()
                except Exception:
                    pass
                # Drop any audio buffered while we were thinking/speaking,
                # but keep buffers if the user barged in (that's new input).
                if self.sink is not None and not self._barge_in_requested:
                    for buf in self.sink.buffers.values():
                        buf.clear()
                self._barge_in_requested = False

    async def _play_audio(self, vc: voice_recv.VoiceRecvClient, audio_path: Path) -> None:
        if not vc.is_connected():
            return

        # Wait for any current playback to finish.
        while vc.is_playing():
            await asyncio.sleep(0.1)

        self._barge_in_requested = False
        source = discord.FFmpegPCMAudio(str(audio_path))
        done = asyncio.get_running_loop().create_future()

        def _after(err: Exception | None) -> None:
            if err and not self._barge_in_requested:
                log.error("Playback error: %s", err)
            if not done.done():
                loop = done.get_loop()
                loop.call_soon_threadsafe(done.set_result, True)

        vc.play(source, after=_after)
        await done

        try:
            audio_path.unlink(missing_ok=True)
        except Exception:
            pass

    async def close(self) -> None:
        # Graceful shutdown.
        for vc in list(self.voice_clients):
            try:
                if isinstance(vc, voice_recv.VoiceRecvClient):
                    self.stop_listening(vc)
                await vc.disconnect(force=True)
            except Exception:
                pass
        await super().close()


bot: KittyBot | None = None


def _bot() -> KittyBot:
    assert bot is not None, "Bot not initialized"
    return bot


async def _guard(ctx: commands.Context) -> bool:
    b = _bot()
    if not b.is_allowed(ctx):
        await ctx.reply("This bot is not configured to respond in this server/user context.")
        return False
    return True


@commands.command(name="join")
async def join(ctx: commands.Context) -> None:
    """Join your voice channel and start listening."""
    if not await _guard(ctx):
        return
    b = _bot()
    if not ctx.author.voice or not ctx.author.voice.channel:
        await ctx.reply("Join a voice channel first, then run `!join`.")
        return

    channel = ctx.author.voice.channel
    b._status_channel_id = ctx.channel.id
    if ctx.voice_client and ctx.voice_client.is_connected():
        vc = ctx.voice_client
        if vc.channel != channel:
            await vc.move_to(channel)
    else:
        vc = await channel.connect(cls=voice_recv.VoiceRecvClient)

    assert isinstance(vc, voice_recv.VoiceRecvClient)
    await b.start_listening(vc)
    await ctx.reply(
        "Kitty is here. I'm listening. (Use `!leave` to stop, `!reset` to clear memory, `!say` for text chat.)"
    )


@commands.command(name="leave")
async def leave(ctx: commands.Context) -> None:
    """Leave the voice channel."""
    if not await _guard(ctx):
        return
    b = _bot()
    vc = ctx.voice_client
    if not vc:
        await ctx.reply("I'm not in a voice channel.")
        return

    if isinstance(vc, voice_recv.VoiceRecvClient):
        b.stop_listening(vc)
    else:
        b.stop_listening(None)
    await vc.disconnect()
    await ctx.reply("Bye for now.")


@commands.command(name="reset")
async def reset(ctx: commands.Context) -> None:
    """Clear Kitty's conversation memory for this server/session."""
    if not await _guard(ctx):
        return
    b = _bot()
    session_id = ctx.guild.id if ctx.guild else ctx.author.id
    b.llm.reset(session_id)
    await ctx.reply("Memory cleared. Fresh start.")


@commands.command(name="say")
async def say(ctx: commands.Context, *, text: str) -> None:
    """Text chat with Kitty (useful for testing without voice)."""
    if not await _guard(ctx):
        return
    b = _bot()
    session_id = ctx.guild.id if ctx.guild else ctx.author.id
    reply = await b.llm.reply(session_id, text)
    await ctx.reply(reply or "...")


@commands.command(name="voice")
async def voice(ctx: commands.Context, *, text: str) -> None:
    """Speak a line in the current voice channel (TTS test)."""
    if not await _guard(ctx):
        return
    b = _bot()
    vc = ctx.voice_client
    if not vc or not isinstance(vc, voice_recv.VoiceRecvClient) or not vc.is_connected():
        await ctx.reply("I need to be in a voice channel first. Use `!join`.")
        return
    await ctx.reply("Speaking...")
    try:
        tts_path = await asyncio.to_thread(b.tts.synthesize, text, b.tmp_dir)
        await b._play_audio(vc, tts_path)
    except Exception:
        log.exception("TTS/voice command failed")
        await ctx.reply("I couldn't speak that. Check TTS model files and FFmpeg.")


@commands.command(name="status")
async def status(ctx: commands.Context) -> None:
    """Show bot status and configuration."""
    if not await _guard(ctx):
        return
    b = _bot()
    vc = ctx.voice_client
    vc_state = "connected" if vc and vc.is_connected() else "not connected"
    await ctx.reply(
        "\n".join(
            [
                f"Voice: {vc_state}",
                f"LLM model: {b.cfg.ollama_model}",
                f"TTS voice: {b.cfg.kokoro_voice}",
                f"STT model: {b.cfg.whisper_model} ({b.cfg.whisper_device})",
                f"Barge-in: {'on' if b.cfg.barge_in else 'off'}",
                f"Log transcripts: {'on' if b.cfg.log_transcripts else 'off'}",
            ]
        )
    )


@commands.command(name="ptt")
async def ptt(ctx: commands.Context) -> None:
    """Push-to-talk fallback: tell Kitty to listen for your next utterance."""
    if not await _guard(ctx):
        return
    b = _bot()
    vc = ctx.voice_client
    if not vc or not isinstance(vc, voice_recv.VoiceRecvClient) or not vc.is_connected():
        await ctx.reply("I need to be in a voice channel first. Use `!join`.")
        return
    if b.sink is None:
        await b.start_listening(vc)
    # Clear stale buffers so the next utterance is clean.
    for buf in b.sink.buffers.values():
        buf.clear()
    await ctx.reply("PTT mode: speak now. I'll respond after a short pause.")


def main() -> None:
    global bot
    try:
        bot = KittyBot()
    except ConfigError as e:
        raise SystemExit(
            f"Configuration error: {e}\n\n"
            "Check your .env (see .env.example) and run: python scripts/preflight.py"
        )

    # Register commands after successful config load.
    for cmd in (join, leave, reset, say, voice, status, ptt):
        bot.add_command(cmd)

    # Avoid logging the token; discord.py does not print it, but be explicit.
    bot.run(bot.cfg.discord_token, log_handler=None)


if __name__ == "__main__":
    main()
