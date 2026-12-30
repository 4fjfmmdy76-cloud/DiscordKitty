"""
Local LLM client using Ollama.

Talks to a locally running Ollama instance (http://localhost:11434) only.
No cloud APIs, no third-party services.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import httpx

from .config import Config

log = logging.getLogger(__name__)


@dataclass
class ChatHistory:
    messages: list[dict[str, str]] = field(default_factory=list)
    max_turns: int = 20

    def add(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})
        # Keep system message (index 0) + last N turns (2 messages per turn)
        max_messages = 1 + self.max_turns * 2
        if len(self.messages) > max_messages:
            self.messages = [self.messages[0]] + self.messages[-(max_messages - 1) :]

    def clear(self) -> None:
        system = self.messages[:1] if self.messages and self.messages[0]["role"] == "system" else []
        self.messages = system


class OllamaLLM:
    def __init__(self, config: Config) -> None:
        self.base_url = config.ollama_url
        self.model = config.ollama_model
        self.persona = config.persona_path.read_text(encoding="utf-8").strip()
        self.max_turns = config.max_history_turns
        self.log_transcripts = config.log_transcripts
        self._histories: dict[int, ChatHistory] = {}

    def _history(self, session_id: int) -> ChatHistory:
        history = self._histories.get(session_id)
        if history is None:
            history = ChatHistory(max_turns=self.max_turns)
            history.add("system", self.persona)
            self._histories[session_id] = history
        return history

    def reset(self, session_id: int) -> None:
        self._history(session_id).clear()
        log.info("Chat history reset (session=%s)", session_id)

    async def reply(self, session_id: int, user_text: str) -> str:
        """Send user text to the local Ollama model and return the character's reply."""
        user_text = user_text.strip()
        if not user_text:
            return ""

        history = self._history(session_id)
        history.add("user", user_text)

        payload = {
            "model": self.model,
            "messages": history.messages,
            "stream": False,
            "options": {
                "temperature": 0.8,
                "num_predict": 180,  # keep replies short for voice
            },
        }

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPStatusError as e:
            log.error("Ollama HTTP error: %s", e.response.status_code)
            return "I had trouble reaching my brain. Is Ollama running?"
        except httpx.RequestError as e:
            log.error("Ollama request failed: %s", e)
            return "I can't reach my local model right now. Is Ollama running?"

        content = (data.get("message") or {}).get("content", "").strip()
        if not content:
            content = "Sorry, I lost my train of thought. Say that again?"

        # Safety net: keep voice replies short
        content = self._shorten_for_voice(content)
        history.add("assistant", content)
        if self.log_transcripts:
            log.info("LLM reply (session=%s): %r", session_id, content)
        else:
            log.info("LLM reply generated (session=%s, chars=%d)", session_id, len(content))
        return content

    @staticmethod
    def _shorten_for_voice(text: str) -> str:
        # Remove markdown-ish formatting that sounds bad when spoken.
        cleaned = text.replace("*", "").replace("_", "").replace("`", "").replace("#", "")
        cleaned = " ".join(cleaned.split())
        # If the model rambles, keep the first ~3 sentences.
        sentences = []
        buf = []
        for ch in cleaned:
            buf.append(ch)
            if ch in ".!?":
                sentence = "".join(buf).strip()
                if sentence:
                    sentences.append(sentence)
                buf = []
                if len(sentences) >= 3:
                    break
        if sentences:
            return " ".join(sentences)
        # No sentence punctuation found; hard cap.
        return cleaned[:320].strip()
