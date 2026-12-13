"""Qdrant vector store wrapper (dense vectors via FastEmbed)."""
from qdrant_client import QdrantClient, models

from .config import Settings
from .ingest import Chunk


class VectorStore:
    def __init__(self, settings: Settings, client: QdrantClient | None = None):
        self.s = settings
        self.client = client or QdrantClient(url=settings.qdrant_url)
        self.client.set_model(settings.embed_model)

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.s.collection):
            self.client.create_collection(
                self.s.collection, vectors_config=self.client.get_fastembed_vector_params()
            )

    def add(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        self._ensure_collection()
        self.client.add(
            collection_name=self.s.collection,
            documents=[c.text for c in chunks],
            metadata=[{"source": c.source, "page": c.page, "modality": c.modality, **c.metadata} for c in chunks],
            ids=[c.id for c in chunks],
        )
        return len(chunks)

    def search(self, query: str, k: int) -> list[dict]:
        if not self.client.collection_exists(self.s.collection):
            return []
        hits = self.client.query(self.s.collection, query_text=query, limit=k)
        return [
            {"text": h.document, "score": h.score, **{x: v for x, v in h.metadata.items() if x != "document"}}
            for h in hits
        ]
