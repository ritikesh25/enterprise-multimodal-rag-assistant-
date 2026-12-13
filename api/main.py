import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from qdrant_client import QdrantClient

from rag.config import get_settings
from rag.embeddings import CrossEncoderReranker, FastEmbedder
from rag.indexer import Indexer
from rag.llm import get_llm
from rag.parsing import IMAGE_SUFFIXES
from rag.pipeline import RAGPipeline
from rag.store import VectorStore

app = FastAPI(title="Enterprise Multimodal RAG Assistant")
settings = get_settings()
embedder = FastEmbedder(settings.embed_model, settings.clip_text_model, settings.clip_image_model, settings.sparse_model)
store = VectorStore(QdrantClient(url=settings.qdrant_url), settings.collection, embedder)
llm = get_llm(settings)
indexer = Indexer(settings, store, llm)
reranker = CrossEncoderReranker(settings.rerank_model) if settings.use_reranker else None
pipeline = RAGPipeline(settings, store, llm, reranker)
SUPPORTED = {".pdf"} | IMAGE_SUFFIXES


class Message(BaseModel):
    role: str
    content: str


class Query(BaseModel):
    question: str
    top_k: int | None = None
    history: list[Message] = []


@app.get("/health")
def health():
    return {"status": "ok", "provider": settings.llm_provider, "model": settings.llm_model}


@app.post("/ingest")
async def ingest(file: UploadFile):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(400, f"Supported types: {sorted(SUPPORTED)}")
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / Path(file.filename).name
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        return indexer.index_file(dest)


@app.post("/query")
def query(q: Query):
    a = pipeline.ask(q.question, q.top_k, [m.model_dump() for m in q.history])
    return {"answer": a.text, "citations": a.citations, "contexts": a.contexts, "search_query": a.search_query}


@app.get("/images/{name}")
def image(name: str):
    root = Path(settings.image_dir).resolve()
    path = (root / name).resolve()
    if path.parent != root or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)
