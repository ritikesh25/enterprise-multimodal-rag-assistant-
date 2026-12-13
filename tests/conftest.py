import hashlib
import io

import pymupdf as fitz
import pytest
from PIL import Image
from qdrant_client import QdrantClient

from rag.config import Settings
from rag.embeddings import Sparse
from rag.store import VectorStore


class FakeEmbedder:
    """Deterministic bag-of-words hashing: similar words -> similar vectors. No model download."""
    text_dim = clip_dim = 64

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * 64
        for w in text.lower().split():
            v[int(hashlib.md5(w.strip(".,|:?").encode()).hexdigest(), 16) % 64] += 1.0
        return v if any(v) else [1.0] + [0.0] * 63

    def embed_text(self, texts):
        return [self._vec(t) for t in texts]

    def embed_clip_text(self, texts):
        return [self._vec(t) for t in texts]

    def embed_clip_image(self, paths):
        return [self._vec("revenue chart") for _ in paths]

    def _sparse(self, text: str) -> Sparse:
        counts: dict[int, float] = {}
        for w in text.lower().split():
            i = int(hashlib.md5(w.strip(".,|:?").encode()).hexdigest(), 16) % 10_000
            counts[i] = counts.get(i, 0.0) + 1.0
        return Sparse(list(counts), list(counts.values()))

    def embed_sparse(self, texts):
        return [self._sparse(t) for t in texts]

    def embed_sparse_query(self, text):
        return self._sparse(text)


class FakeReranker:
    """Scores by query-term overlap, so the test can check reordering."""

    def score(self, query, documents):
        q = set(query.lower().split())
        return [len(q & set(d.lower().replace("|", " ").split())) for d in documents]


class FakeLLM:
    model = "fake-llm"

    def __init__(self):
        self.calls = []
        self.last_usage = {}

    def stream(self, system, user, images=None):
        text = self.complete(system, user, images)
        for word in text.split(" "):
            yield word + " "

    def complete(self, system, user, images=None):
        self.calls.append({"system": system, "user": user, "images": images or []})
        self.last_usage = {"input": len(user.split()), "output": 10}
        if "evaluator" in system:
            return '{"supported": 2, "total": 2, "score": 1.0, "relevant": 1, "total": 2}'
        if "Standalone query" in user:
            return "What was revenue in Q3?"
        if "Describe this image" in user:
            return "Bar chart of quarterly revenue growth"
        return "Q3 revenue was 120 [1]. The chart shows growth [2]."


@pytest.fixture
def settings(tmp_path):
    return Settings(image_dir=str(tmp_path / "images"), chunk_size=300, chunk_overlap=50, top_k=4)


@pytest.fixture
def store():
    return VectorStore(QdrantClient(":memory:"), "test", FakeEmbedder())


@pytest.fixture
def reranker():
    return FakeReranker()


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def sample_pdf(tmp_path):
    """One page with prose, a ruled table and a chart-like image."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Annual report. Revenue grew strongly in the third quarter.")
    rows = [["Quarter", "Revenue"], ["Q2", "100"], ["Q3", "120"]]
    x0, y0, w, h = 72, 120, 120, 20
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            rect = fitz.Rect(x0 + c * w, y0 + r * h, x0 + (c + 1) * w, y0 + (r + 1) * h)
            page.draw_rect(rect, color=(0, 0, 0), width=1)
            page.insert_text((rect.x0 + 4, rect.y1 - 6), cell)
    buf = io.BytesIO()
    Image.new("RGB", (200, 150), (30, 120, 200)).save(buf, format="PNG")
    page.insert_image(fitz.Rect(72, 250, 272, 400), stream=buf.getvalue())
    path = tmp_path / "report.pdf"
    doc.save(str(path))
    return path
