"""Qdrant store with two named vectors per point:
- "text": BGE embedding of the chunk text (prose, table markdown, or image caption)
- "clip": CLIP image embedding (image chunks only), queried with CLIP text embeddings
"""
from qdrant_client import QdrantClient, models

from .chunking import Chunk
from .embeddings import Embedder

TEXT, CLIP = "text", "clip"


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str, embedder: Embedder):
        self.client, self.collection, self.emb = client, collection, embedder

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config={
                TEXT: models.VectorParams(size=self.emb.text_dim, distance=models.Distance.COSINE),
                CLIP: models.VectorParams(size=self.emb.clip_dim, distance=models.Distance.COSINE),
            },
        )

    def add(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        self.ensure_collection()
        text_vecs = self.emb.embed_text([c.text or f"Image from {c.source}" for c in chunks])
        images = [c for c in chunks if c.modality == "image" and c.image_path]
        clip_vecs = dict(zip([c.id for c in images], self.emb.embed_clip_image([c.image_path for c in images]))) if images else {}
        points = []
        for c, tv in zip(chunks, text_vecs):
            vector = {TEXT: tv}
            if c.id in clip_vecs:
                vector[CLIP] = clip_vecs[c.id]
            points.append(models.PointStruct(id=c.id, vector=vector, payload=c.payload()))
        self.client.upsert(self.collection, points=points)
        return len(points)

    def _query(self, vector: list[float], using: str, k: int, flt: models.Filter | None = None) -> list[dict]:
        res = self.client.query_points(self.collection, query=vector, using=using, limit=k,
                                       query_filter=flt, with_payload=True)
        return [{"id": str(p.id), "score": p.score, **(p.payload or {})} for p in res.points]

    def search_text(self, query: str, k: int) -> list[dict]:
        if not self.client.collection_exists(self.collection):
            return []
        return self._query(self.emb.embed_text([query])[0], TEXT, k)

    def search_images(self, query: str, k: int) -> list[dict]:
        if not self.client.collection_exists(self.collection):
            return []
        only_images = models.Filter(must=[models.FieldCondition(key="modality", match=models.MatchValue(value="image"))])
        return self._query(self.emb.embed_clip_text([query])[0], CLIP, k, only_images)
