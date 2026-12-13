# Enterprise Multimodal RAG Assistant

Ask questions over enterprise documents (PDFs, tables, images, and later audio) and get grounded answers with page-level citations. Provider-agnostic: run on a cloud LLM (Anthropic, OpenAI) or fully offline with Ollama.

## Architecture

```
PDF/Images/Tables ──> Parser ──> Chunker ──> Embeddings ──> Qdrant
                                                              │
User ──> Streamlit UI ──> FastAPI ──> Retriever (top-k) ──────┘
                              │
                              └──> LLM (Anthropic | OpenAI | Ollama) ──> Answer + [n] citations
```

## Quick start

```bash
cp .env.example .env          # add an API key, or set LLM_PROVIDER=ollama
docker compose up --build     # UI on :8501, API on :8000
# Fully local:
# LLM_PROVIDER=ollama LLM_MODEL=llama3.1 docker compose --profile local up --build
```

## Roadmap

- [x] M1: PDF text RAG with citations, provider switch, Docker, CI
- [ ] M2: Tables and images (Docling, vision captions, image embeddings)
- [ ] M3: Hybrid dense + sparse search, RRF, cross-encoder reranking, query rewriting
- [ ] M4: Evaluation harness (RAGAS, recall@k, MRR) in CI with ablation results
- [ ] M5: Tracing (Langfuse), audio ingestion, demo video, cloud deploy
