"""Provider-agnostic multimodal LLM interface: cloud (Anthropic, OpenAI) or local (Ollama)."""
import base64
import mimetypes
from pathlib import Path
from typing import Protocol

import httpx

from .config import Settings

CAPTION_PROMPT = (
    "Describe this image for a search index over enterprise documents. "
    "If it is a chart, give its type, axes, series and the key numbers and trends. "
    "If it is a diagram, list its components and relationships. Transcribe any visible text. "
    "Be factual and concise (max 120 words)."
)


def _b64(path: str) -> tuple[str, str]:
    mime = mimetypes.guess_type(path)[0] or "image/png"
    return base64.b64encode(Path(path).read_bytes()).decode(), mime


class LLM(Protocol):
    def complete(self, system: str, user: str, images: list[str] | None = None) -> str: ...


class AnthropicLLM:
    def __init__(self, s: Settings):
        import anthropic

        self.client = anthropic.Anthropic(api_key=s.anthropic_api_key)
        self.model = s.llm_model

    def complete(self, system, user, images=None):
        content = []
        for p in images or []:
            data, mime = _b64(p)
            content.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}})
        content.append({"type": "text", "text": user})
        msg = self.client.messages.create(model=self.model, max_tokens=1024, system=system,
                                          messages=[{"role": "user", "content": content}])
        return "".join(b.text for b in msg.content if b.type == "text")


class OpenAILLM:
    def __init__(self, s: Settings):
        from openai import OpenAI

        self.client = OpenAI(api_key=s.openai_api_key)
        self.model = s.llm_model

    def complete(self, system, user, images=None):
        content = [{"type": "text", "text": user}]
        for p in images or []:
            data, mime = _b64(p)
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
        r = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "system", "content": system}, {"role": "user", "content": content}])
        return r.choices[0].message.content or ""


class OllamaLLM:
    """Use a vision-capable model (e.g. qwen2.5vl, llama3.2-vision) to get image understanding offline."""

    def __init__(self, s: Settings):
        self.base = s.ollama_base_url.rstrip("/")
        self.model = s.llm_model

    def complete(self, system, user, images=None):
        msg = {"role": "user", "content": user}
        if images:
            msg["images"] = [_b64(p)[0] for p in images]
        r = httpx.post(f"{self.base}/api/chat", timeout=300,
                       json={"model": self.model, "stream": False,
                             "messages": [{"role": "system", "content": system}, msg]})
        r.raise_for_status()
        return r.json()["message"]["content"]


def get_llm(s: Settings) -> LLM:
    return {"anthropic": AnthropicLLM, "openai": OpenAILLM, "ollama": OllamaLLM}[s.llm_provider](s)


def caption_image(llm: LLM, path: str) -> str:
    return llm.complete("You write precise image descriptions.", CAPTION_PROMPT, images=[path]).strip()
