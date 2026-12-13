"""Qdrant store with three vectors per point:
- "text": dense BGE embedding of the chunk text (prose, table markdown, or image caption)
- "bm25": sparse BM25 vector (IDF computed by Qdrant) for exact keyword / ID / number matches
- "clip": CLIP image embedding (image chunks only), queried with CLIP text embeddings
"""
from qdrant_client import QdrantClient, models

from .chunking import Chunk
from .embeddings import Embedder

TEXT, CLIP, BM25 = "text", "clip", "bm25"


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
            sparse_vectors_config={BM25: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )

    def add(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        self.ensure_collection()
        texts = [c.text or f"Image from {c.source}" for c in chunks]
        text_vecs = self.emb.embed_text(texts)
        sparse_vecs = self.emb.embed_sparse(texts)
        images = [c for c in chunks if c.modality == "image" and c.image_path]
        clip_vecs = dict(zip([c.id for c in images], self.emb.embed_clip_image([c.image_path for c in images]))) if images else {}
        points = []
        for c, tv, sv in zip(chunks, text_vecs, sparse_vecs):
            vector = {TEXT: tv, BM25: models.SparseVector(indices=sv.indices, values=sv.values)}
            if c.id in clip_vecs:
                vector[CLIP] = clip_vecs[c.id]
            points.append(models.PointStruct(id=c.id, vector=vector, payload=c.payload()))
        self.client.upsert(self.collection, points=points)
        return len(points)

    @staticmethod
    def _hits(res) -> list[dict]:
        return [{"id": str(p.id), "score": p.score, **(p.payload or {})} for p in res.points]

    def _exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def search_text(self, query: str, k: int) -> list[dict]:
        """Dense-only search (kept for ablations)."""
        if not self._exists():
            return []
        return self._hits(self.client.query_points(
            self.collection, query=self.emb.embed_text([query])[0], using=TEXT, limit=k, with_payload=True))

    def search_sparse(self, query: str, k: int) -> list[dict]:
        if not self._exists():
            return []
        sv = self.emb.embed_sparse_query(query)
        return self._hits(self.client.query_points(
            self.collection, query=models.SparseVector(indices=sv.indices, values=sv.values),
            using=BM25, limit=k, with_payload=True))

    def search_hybrid(self, query: str, k: int) -> list[dict]:
        """Dense + BM25 in one Qdrant call, fused server-side with Reciprocal Rank Fusion."""
        if not self._exists():
            return []
        sv = self.emb.embed_sparse_query(query)
        res = self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(query=self.emb.embed_text([query])[0], using=TEXT, limit=k),
                models.Prefetch(query=models.SparseVector(indices=sv.indices, values=sv.values), using=BM25, limit=k),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=k, with_payload=True,
        )
        return self._hits(res)

    def search_images(self, query: str, k: int) -> list[dict]:
        if not self._exists():
            return []
        only_images = models.Filter(must=[models.FieldCondition(key="modality", match=models.MatchValue(value="image"))])
        return self._hits(self.client.query_points(
            self.collection, query=self.emb.embed_clip_text([query])[0], using=CLIP, limit=k,
            query_filter=only_images, with_payload=True))
