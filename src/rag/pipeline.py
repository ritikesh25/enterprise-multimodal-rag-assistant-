"""Multimodal retrieval -> grounded generation with numbered citations."""
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from .config import Settings
from .embeddings import Reranker
from .fusion import reciprocal_rank_fusion
from .llm import LLM
from .store import VectorStore
from .tracing import Trace

REWRITE_SYSTEM = (
    "Rewrite the user's latest question into a single standalone search query, resolving pronouns and "
    "references using the conversation. Keep names, numbers and IDs exactly. Output only the query."
)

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
    search_query: str = ""
    trace: dict = field(default_factory=dict)


def fmt_time(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def _label(c: dict) -> str:
    kind = c.get("modality", "text")
    if kind == "audio" and "start" in c:
        return f"audio transcript, source: {c['source']}, {fmt_time(c['start'])}-{fmt_time(c['end'])}"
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
    # Accept [2], [1][2] and grouped forms like [1, 2] that some models (e.g. Gemini) prefer
    nums = [int(n) for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text) for n in re.split(r"\s*,\s*", group)]
    used = sorted({n for n in nums if 0 < n <= len(contexts)})
    return [{"n": n, "source": contexts[n - 1]["source"], "page": contexts[n - 1]["page"],
             "modality": contexts[n - 1].get("modality", "text"),
             "image_path": contexts[n - 1].get("image_path"),
             **({"start": contexts[n - 1]["start"], "end": contexts[n - 1]["end"]} if "start" in contexts[n - 1] else {})}
            for n in used]


class RAGPipeline:
    """rewrite -> hybrid (dense + BM25) + CLIP image search -> RRF -> cross-encoder rerank -> generate."""

    def __init__(self, settings: Settings, store: VectorStore, llm: LLM, reranker: Reranker | None = None):
        self.s, self.store, self.llm, self.reranker = settings, store, llm, reranker

    def rewrite(self, question: str, history: list[dict] | None) -> str:
        if not (history and self.s.rewrite_queries):
            return question
        convo = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
        out = self.llm.complete(REWRITE_SYSTEM, f"Conversation:\n{convo}\n\nLatest question: {question}\nStandalone query:")
        return out.strip().strip('"') or question

    def retrieve(self, query: str, k: int | None = None) -> list[dict]:
        k = k or self.s.top_k
        n = max(self.s.candidate_k, k) if self.reranker and self.s.use_reranker else k
        text_hits = self.store.search_hybrid(query, n) if self.s.use_hybrid else self.store.search_text(query, n)
        image_hits = self.store.search_images(query, max(2, n // 4))
        candidates = reciprocal_rank_fusion([text_hits, image_hits])
        if self.reranker and self.s.use_reranker and candidates:
            scores = self.reranker.score(query, [c.get("text") or "image" for c in candidates])
            for c, sc in zip(candidates, scores):
                c["rerank_score"] = float(sc)
            # captionless images have nothing for the cross-encoder to judge: keep their fused position
            captioned = sorted([c for c in candidates if c.get("text")], key=lambda c: c["rerank_score"], reverse=True)
            uncaptioned = [c for c in candidates if not c.get("text")]
            candidates = captioned[: k - min(len(uncaptioned), 1)] + uncaptioned[:1]
        return candidates[:k]

    def _prepare(self, question: str, k: int | None, history: list[dict] | None, trace: Trace):
        with trace.span("rewrite", history_turns=len(history or [])) as sp:
            query = self.rewrite(question, history)
            sp["query"] = query
            if query != question:
                sp["usage"] = dict(getattr(self.llm, "last_usage", {}) or {})
        with trace.span("retrieve", as_type="retriever", hybrid=self.s.use_hybrid,
                        rerank=bool(self.reranker and self.s.use_reranker)) as sp:
            contexts = self.retrieve(query, k)
            sp["hits"] = [f"{c['source']}#p{c['page']}:{c.get('modality')}" for c in contexts]
        image_numbers = [i for i, c in enumerate(contexts, 1)
                         if c.get("modality") == "image" and c.get("image_path")][: self.s.max_images_in_prompt]
        images = [contexts[i - 1]["image_path"] for i in image_numbers]
        return query, contexts, build_prompt(question, contexts, image_numbers), images

    def ask(self, question: str, k: int | None = None, history: list[dict] | None = None) -> Answer:
        trace = Trace("rag.ask", {"question": question})
        query, contexts, prompt, images = self._prepare(question, k, history, trace)
        if not contexts:
            return Answer("No documents have been indexed yet.", [], [], query, trace.end())
        with trace.span("generate", as_type="generation", model=getattr(self.llm, "model", None),
                        images=len(images)) as sp:
            text = self.llm.complete(SYSTEM, prompt, images=images)
            sp["usage"] = dict(getattr(self.llm, "last_usage", {}) or {})
            sp["output"] = text
        return Answer(text, extract_citations(text, contexts), contexts, query, trace.end({"answer": text}))

    def ask_stream(self, question: str, k: int | None = None, history: list[dict] | None = None) -> Iterator[dict]:
        """Yields {"type": "context"}, then {"type": "token"}..., then {"type": "done"} with citations and trace."""
        trace = Trace("rag.ask_stream", {"question": question})
        query, contexts, prompt, images = self._prepare(question, k, history, trace)
        yield {"type": "context", "search_query": query, "contexts": contexts}
        if not contexts:
            yield {"type": "token", "text": "No documents have been indexed yet."}
            yield {"type": "done", "citations": [], "trace": trace.end()}
            return
        parts: list[str] = []
        with trace.span("generate", as_type="generation", model=getattr(self.llm, "model", None),
                        images=len(images)) as sp:
            for tok in self.llm.stream(SYSTEM, prompt, images=images):
                parts.append(tok)
                yield {"type": "token", "text": tok}
            sp["usage"] = dict(getattr(self.llm, "last_usage", {}) or {})
        text = "".join(parts)
        yield {"type": "done", "citations": extract_citations(text, contexts), "trace": trace.end({"answer": text})}
