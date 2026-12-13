"""Multimodal retrieval -> grounded generation with numbered citations."""
import re
from dataclasses import dataclass

from .config import Settings
from .fusion import reciprocal_rank_fusion
from .llm import LLM
from .store import VectorStore

SYSTEM = (
    "You are an enterprise knowledge assistant. Answer ONLY from the numbered context passages "
    "and the attached images (each image is identified by its passage number). "
    "Cite every claim with its passage number in square brackets, e.g. [2]. "
    "Tables are given as markdown: read numbers carefully. "
    "If the context does not contain the answer, say \"I don't know based on the provided documents.\""
)


@dataclass
class Answer:
    text: str
    citations: list[dict]
    contexts: list[dict]


def _label(c: dict) -> str:
    kind = {"table": "table", "image": "image"}.get(c.get("modality", "text"), "text")
    return f"{kind}, source: {c['source']}, page {c['page']}"


def build_prompt(question: str, contexts: list[dict], image_numbers: list[int]) -> str:
    blocks = []
    for i, c in enumerate(contexts, 1):
        body = c.get("text") or "(no caption)"
        if i in image_numbers:
            body += f"\n(The image for passage [{i}] is attached.)"
        blocks.append(f"[{i}] ({_label(c)})\n{body}")
    order = ", ".join(f"[{n}]" for n in image_numbers)
    note = f"\nAttached images, in order, correspond to passages {order}.\n" if image_numbers else ""
    return "Context:\n\n" + "\n\n".join(blocks) + f"\n{note}\nQuestion: {question}\nAnswer:"


def extract_citations(text: str, contexts: list[dict]) -> list[dict]:
    used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(contexts)})
    return [{"n": n, "source": contexts[n - 1]["source"], "page": contexts[n - 1]["page"],
             "modality": contexts[n - 1].get("modality", "text"),
             "image_path": contexts[n - 1].get("image_path")} for n in used]


class RAGPipeline:
    def __init__(self, settings: Settings, store: VectorStore, llm: LLM):
        self.s, self.store, self.llm = settings, store, llm

    def retrieve(self, question: str, k: int | None = None) -> list[dict]:
        k = k or self.s.top_k
        text_hits = self.store.search_text(question, k)
        image_hits = self.store.search_images(question, max(2, k // 2))
        return reciprocal_rank_fusion([text_hits, image_hits])[:k]

    def ask(self, question: str, k: int | None = None) -> Answer:
        contexts = self.retrieve(question, k)
        if not contexts:
            return Answer("No documents have been indexed yet.", [], [])
        image_numbers = [i for i, c in enumerate(contexts, 1)
                         if c.get("modality") == "image" and c.get("image_path")][: self.s.max_images_in_prompt]
        images = [contexts[i - 1]["image_path"] for i in image_numbers]
        text = self.llm.complete(SYSTEM, build_prompt(question, contexts, image_numbers), images=images)
        return Answer(text, extract_citations(text, contexts), contexts)
