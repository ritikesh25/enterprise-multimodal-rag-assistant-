"""Provider-agnostic multimodal LLM interface: cloud (Anthropic, OpenAI, Google Gemini) or local (Ollama).

Every provider supports blocking `complete`, token `stream`, and records `last_usage` (input/output tokens)
for tracing and cost tracking.
"""
import base64
import json
import mimetypes
from collections.abc import Iterator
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
    model: str
    last_usage: dict

    def complete(self, system: str, user: str, images: list[str] | None = None) -> str: ...
    def stream(self, system: str, user: str, images: list[str] | None = None) -> Iterator[str]: ...


class AnthropicLLM:
    def __init__(self, s: Settings):
        import anthropic

        self.client = anthropic.Anthropic(api_key=s.anthropic_api_key)
        self.model, self.last_usage, self.max_tokens = s.llm_model, {}, s.max_output_tokens

    def _args(self, system, user, images):
        content = []
        for p in images or []:
            data, mime = _b64(p)
            content.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}})
        content.append({"type": "text", "text": user})
        return {"model": self.model, "max_tokens": self.max_tokens, "system": system,
                "messages": [{"role": "user", "content": content}]}

    def _usage(self, u):
        self.last_usage = {"input": u.input_tokens, "output": u.output_tokens}

    def complete(self, system, user, images=None):
        msg = self.client.messages.create(**self._args(system, user, images))
        self._usage(msg.usage)
        return "".join(b.text for b in msg.content if b.type == "text")

    def stream(self, system, user, images=None):
        with self.client.messages.stream(**self._args(system, user, images)) as s:
            yield from s.text_stream
            self._usage(s.get_final_message().usage)


class OpenAILLM:
    def __init__(self, s: Settings):
        from openai import OpenAI

        self.client = OpenAI(api_key=s.openai_api_key)
        self.model, self.last_usage, self.max_tokens = s.llm_model, {}, s.max_output_tokens

    def _messages(self, system, user, images):
        content = [{"type": "text", "text": user}]
        for p in images or []:
            data, mime = _b64(p)
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
        return [{"role": "system", "content": system}, {"role": "user", "content": content}]

    def complete(self, system, user, images=None):
        r = self.client.chat.completions.create(model=self.model, max_completion_tokens=self.max_tokens, messages=self._messages(system, user, images))
        self.last_usage = {"input": r.usage.prompt_tokens, "output": r.usage.completion_tokens} if r.usage else {}
        return r.choices[0].message.content or ""

    def stream(self, system, user, images=None):
        chunks = self.client.chat.completions.create(model=self.model, stream=True, max_completion_tokens=self.max_tokens,
                                                     stream_options={"include_usage": True},
                                                     messages=self._messages(system, user, images))
        for ch in chunks:
            if ch.usage:
                self.last_usage = {"input": ch.usage.prompt_tokens, "output": ch.usage.completion_tokens}
            if ch.choices and ch.choices[0].delta.content:
                yield ch.choices[0].delta.content


class OllamaLLM:
    """Use a vision-capable model (e.g. qwen2.5vl, llama3.2-vision) to get image understanding offline."""

    def __init__(self, s: Settings):
        self.base = s.ollama_base_url.rstrip("/")
        self.model, self.last_usage = s.llm_model, {}

    def _body(self, system, user, images, stream):
        msg = {"role": "user", "content": user}
        if images:
            msg["images"] = [_b64(p)[0] for p in images]
        return {"model": self.model, "stream": stream, "messages": [{"role": "system", "content": system}, msg]}

    def _usage(self, d):
        self.last_usage = {"input": d.get("prompt_eval_count", 0), "output": d.get("eval_count", 0)}

    def complete(self, system, user, images=None):
        r = httpx.post(f"{self.base}/api/chat", json=self._body(system, user, images, False), timeout=300)
        r.raise_for_status()
        self._usage(r.json())
        return r.json()["message"]["content"]

    def stream(self, system, user, images=None):
        with httpx.stream("POST", f"{self.base}/api/chat", json=self._body(system, user, images, True), timeout=300) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                d = json.loads(line)
                if d.get("done"):
                    self._usage(d)
                elif d.get("message", {}).get("content"):
                    yield d["message"]["content"]


class GeminiLLM:
    """Google Gemini via the google-genai SDK. Flash-Lite models are multimodal and have a free tier."""

    def __init__(self, s: Settings, client=None):
        if client is None:
            from google import genai

            client = genai.Client(api_key=s.gemini_api_key)
        self.client = client
        self.model, self.last_usage, self.max_tokens = s.llm_model, {}, s.max_output_tokens

    def _request(self, system, user, images):
        from google.genai import types

        parts = []
        for p in images or []:
            data, mime = _b64(p)
            parts.append(types.Part.from_bytes(data=base64.b64decode(data), mime_type=mime))
        parts.append(types.Part.from_text(text=user))
        config = types.GenerateContentConfig(system_instruction=system, max_output_tokens=self.max_tokens)
        return {"model": self.model, "contents": [types.Content(role="user", parts=parts)], "config": config}

    def _usage(self, u):
        if u is not None:
            self.last_usage = {"input": u.prompt_token_count or 0, "output": u.candidates_token_count or 0}

    def complete(self, system, user, images=None):
        r = self.client.models.generate_content(**self._request(system, user, images))
        self._usage(r.usage_metadata)
        return r.text or ""

    def stream(self, system, user, images=None):
        for chunk in self.client.models.generate_content_stream(**self._request(system, user, images)):
            self._usage(chunk.usage_metadata)
            if chunk.text:
                yield chunk.text


def get_llm(s: Settings) -> LLM:
    providers = {"anthropic": AnthropicLLM, "openai": OpenAILLM, "gemini": GeminiLLM, "ollama": OllamaLLM}
    return providers[s.llm_provider](s)


def caption_image(llm: LLM, path: str) -> str:
    return llm.complete("You write precise image descriptions.", CAPTION_PROMPT, images=[path]).strip()
