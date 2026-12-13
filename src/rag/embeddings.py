"""Embedding models. Text: BGE. Cross-modal: CLIP (shared text/image space)."""
from functools import cached_property
from dataclasses import dataclass
from typing import Protocol


@dataclass
class Sparse:
    indices: list[int]
    values: list[float]


class Embedder(Protocol):
    text_dim: int
    clip_dim: int

    def embed_text(self, texts: list[str]) -> list[list[float]]: ...
    def embed_clip_text(self, texts: list[str]) -> list[list[float]]: ...
    def embed_clip_image(self, paths: list[str]) -> list[list[float]]: ...
    def embed_sparse(self, texts: list[str]) -> list[Sparse]: ...
    def embed_sparse_query(self, text: str) -> Sparse: ...


class Reranker(Protocol):
    def score(self, query: str, documents: list[str]) -> list[float]: ...


class FastEmbedder:
    """CPU-friendly ONNX models via FastEmbed, loaded lazily on first use."""

    def __init__(self, text_model: str, clip_text_model: str, clip_image_model: str, sparse_model: str = "Qdrant/bm25"):
        self.text_model, self.clip_text_model, self.clip_image_model = text_model, clip_text_model, clip_image_model
        self.sparse_model = sparse_model

    @cached_property
    def _sparse(self):
        from fastembed import SparseTextEmbedding
        return SparseTextEmbedding(self.sparse_model)

    @cached_property
    def _text(self):
        from fastembed import TextEmbedding
        return TextEmbedding(self.text_model)

    @cached_property
    def _clip_text(self):
        from fastembed import TextEmbedding
        return TextEmbedding(self.clip_text_model)

    @cached_property
    def _clip_image(self):
        from fastembed import ImageEmbedding
        return ImageEmbedding(self.clip_image_model)

    @cached_property
    def text_dim(self) -> int:
        return len(self.embed_text(["dim"])[0])

    @cached_property
    def clip_dim(self) -> int:
        return len(self.embed_clip_text(["dim"])[0])

    def embed_text(self, texts):
        return [v.tolist() for v in self._text.embed(texts)]

    def embed_clip_text(self, texts):
        return [v.tolist() for v in self._clip_text.embed(texts)]

    def embed_clip_image(self, paths):
        return [v.tolist() for v in self._clip_image.embed(paths)]

    def embed_sparse(self, texts):
        return [Sparse(e.indices.tolist(), e.values.tolist()) for e in self._sparse.embed(texts)]

    def embed_sparse_query(self, text):
        e = next(iter(self._sparse.query_embed(text)))
        return Sparse(e.indices.tolist(), e.values.tolist())


class CrossEncoderReranker:
    """Scores (query, passage) pairs jointly; far more precise than bi-encoder similarity."""

    def __init__(self, model: str):
        self.model = model

    @cached_property
    def _ce(self):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        return TextCrossEncoder(self.model)

    def score(self, query, documents):
        return list(self._ce.rerank(query, documents))
