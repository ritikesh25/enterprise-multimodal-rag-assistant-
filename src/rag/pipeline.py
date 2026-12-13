"""Retrieve -> grounded generation with numbered citations."""
import re
from dataclasses import dataclass

from .config import Settings
from .llm import LLM
from .store import VectorStore

SYSTEM = (
    "You are an enterprise knowledge assistant. Answer ONLY from the numbered context passages. "
    "Cite every claim with its passage number in square brackets, e.g. [2]. "
    "If the context does not contain the answer, say \"I don't know based on the provided documents.\""
)


@dataclass
class Answer:
    text: str
    citations: list[dict]
    contexts: list[dict]


def build_prompt(question: str, contexts: list[dict]) -> str:
    blocks = [f"[{i}] (source: {c['source']}, page {c['page']})\n{c['text']}" for i, c in enumerate(contexts, 1)]
    return "Context:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"


def extract_citations(text: str, contexts: list[dict]) -> list[dict]:
    used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(contexts)})
    return [{"n": n, "source": contexts[n - 1]["source"], "page": contexts[n - 1]["page"]} for n in used]


class RAGPipeline:
    def __init__(self, settings: Settings, store: VectorStore, llm: LLM):
        self.s, self.store, self.llm = settings, store, llm

    def ask(self, question: str, k: int | None = None) -> Answer:
        contexts = self.store.search(question, k or self.s.top_k)
        if not contexts:
            return Answer("No documents have been indexed yet.", [], [])
        text = self.llm.complete(SYSTEM, build_prompt(question, contexts))
        return Answer(text, extract_citations(text, contexts), contexts)
