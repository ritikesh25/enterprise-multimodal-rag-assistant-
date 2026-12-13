"""Provider-agnostic LLM interface: cloud (Anthropic, OpenAI) or local (Ollama)."""
from typing import Protocol

import httpx

from .config import Settings


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class AnthropicLLM:
    def __init__(self, s: Settings):
        import anthropic

        self.client = anthropic.Anthropic(api_key=s.anthropic_api_key)
        self.model = s.llm_model

    def complete(self, system: str, user: str) -> str:
        msg = self.client.messages.create(
            model=self.model, max_tokens=1024, system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if b.type == "text")


class OpenAILLM:
    def __init__(self, s: Settings):
        from openai import OpenAI

        self.client = OpenAI(api_key=s.openai_api_key)
        self.model = s.llm_model

    def complete(self, system: str, user: str) -> str:
        r = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return r.choices[0].message.content or ""


class OllamaLLM:
    def __init__(self, s: Settings):
        self.base = s.ollama_base_url.rstrip("/")
        self.model = s.llm_model

    def complete(self, system: str, user: str) -> str:
        r = httpx.post(
            f"{self.base}/api/chat",
            json={"model": self.model, "stream": False,
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            timeout=300,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]


def get_llm(s: Settings) -> LLM:
    return {"anthropic": AnthropicLLM, "openai": OpenAILLM, "ollama": OllamaLLM}[s.llm_provider](s)
