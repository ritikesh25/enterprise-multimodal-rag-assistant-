import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from rag.config import get_settings
from rag.ingest import load_pdf
from rag.llm import get_llm
from rag.pipeline import RAGPipeline
from rag.store import VectorStore

app = FastAPI(title="Enterprise Multimodal RAG Assistant")
settings = get_settings()
store = VectorStore(settings)
pipeline = RAGPipeline(settings, store, get_llm(settings))


class Query(BaseModel):
    question: str
    top_k: int | None = None


@app.get("/health")
def health():
    return {"status": "ok", "provider": settings.llm_provider, "model": settings.llm_model}


@app.post("/ingest")
async def ingest(file: UploadFile):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Milestone 1 supports PDF files only")
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / Path(file.filename).name
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        chunks = load_pdf(dest, settings.chunk_size, settings.chunk_overlap)
    return {"file": file.filename, "chunks_indexed": store.add(chunks)}


@app.post("/query")
def query(q: Query):
    a = pipeline.ask(q.question, q.top_k)
    return {"answer": a.text, "citations": a.citations, "contexts": a.contexts}
