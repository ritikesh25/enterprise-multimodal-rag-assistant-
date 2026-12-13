import json
import logging
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from qdrant_client import QdrantClient

from rag.config import get_settings
from rag.embeddings import CrossEncoderReranker, FastEmbedder
from rag.indexer import Indexer
from rag.llm import get_llm
from rag.parsing import AUDIO_SUFFIXES, IMAGE_SUFFIXES, whisper_transcriber
from rag.pipeline import RAGPipeline
from rag.ratelimit import RateLimiter
from rag.store import VectorStore

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("api")
settings = get_settings()
embedder = FastEmbedder(settings.embed_model, settings.clip_text_model, settings.clip_image_model, settings.sparse_model)
client = QdrantClient(path=settings.qdrant_path) if settings.qdrant_path else QdrantClient(url=settings.qdrant_url)
store = VectorStore(client, settings.collection, embedder)
llm = get_llm(settings)
transcriber = whisper_transcriber(settings.whisper_model) if settings.enable_audio and not settings.demo_mode else None
indexer = Indexer(settings, store, llm, transcriber)
reranker = CrossEncoderReranker(settings.rerank_model) if settings.use_reranker else None
pipeline = RAGPipeline(settings, store, llm, reranker)
limiter = RateLimiter(settings.rate_limit_per_ip, settings.daily_question_cap) if settings.demo_mode else None
SUPPORTED = {".pdf"} | IMAGE_SUFFIXES | (AUDIO_SUFFIXES if transcriber else set())


def preload_demo_corpus() -> list[dict]:
    """Index the generated sample corpus once, so visitors can ask questions immediately."""
    if client.collection_exists(settings.collection) and client.count(settings.collection).count > 0:
        return []
    from rag.evaluation.corpus import build_corpus

    corpus_dir = Path(settings.image_dir).parent / "demo_corpus"
    return [indexer.index_file(p) for p in build_corpus(corpus_dir)]


@asynccontextmanager
async def lifespan(_: FastAPI):
    if settings.demo_mode:
        for stats in preload_demo_corpus():
            log.info("demo preload %s", stats)
    yield


app = FastAPI(title="Enterprise Multimodal RAG Assistant", lifespan=lifespan)


class Message(BaseModel):
    role: str
    content: str


class Query(BaseModel):
    question: str
    top_k: int | None = None
    history: list[Message] = []


def guard(q: Query, request: Request) -> None:
    if len(q.question) > settings.max_question_chars:
        raise HTTPException(400, f"Questions are limited to {settings.max_question_chars} characters.")
    if limiter:
        fwd = request.headers.get("x-forwarded-for", "")
        ip = fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")
        if reason := limiter.check(ip):
            raise HTTPException(429, reason)
    q.history = q.history[-6:]


@app.get("/health")
def health():
    return {"status": "ok", "provider": settings.llm_provider, "model": settings.llm_model,
            "audio": bool(transcriber), "demo": settings.demo_mode, "supported": sorted(SUPPORTED),
            "uploads": not settings.demo_mode}


@app.post("/ingest")
async def ingest(file: UploadFile):
    if settings.demo_mode:
        raise HTTPException(403, "Uploads are disabled in the public demo. Run it locally to use your own files.")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(400, f"Supported types: {sorted(SUPPORTED)}")
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / Path(file.filename).name
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        return indexer.index_file(dest)


@app.post("/query")
def query(q: Query, request: Request):
    guard(q, request)
    a = pipeline.ask(q.question, q.top_k, [m.model_dump() for m in q.history])
    return {"answer": a.text, "citations": a.citations, "contexts": a.contexts,
            "search_query": a.search_query, "trace": a.trace}


@app.post("/query/stream")
def query_stream(q: Query, request: Request):
    """Server-sent events: one `data: {json}` line per event (context, token..., done)."""
    guard(q, request)
    events = pipeline.ask_stream(q.question, q.top_k, [m.model_dump() for m in q.history])
    return StreamingResponse((f"data: {json.dumps(e)}\n\n" for e in events), media_type="text/event-stream")


@app.get("/images/{name}")
def image(name: str):
    root = Path(settings.image_dir).resolve()
    path = (root / name).resolve()
    if path.parent != root or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)
