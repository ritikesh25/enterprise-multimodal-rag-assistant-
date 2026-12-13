# Enterprise Multimodal RAG Assistant

Ask questions over enterprise documents (PDFs, tables, images, and later audio) and get grounded answers with page-level citations. Provider-agnostic: run on a cloud LLM (Anthropic, OpenAI) or fully offline with Ollama.

## Architecture

```
                 ┌─ text ───> chunker ───────────────┐
PDF / image ──> parser ─ tables ─> markdown (row split) ─┼─> BGE text vector ─┐
 (PyMuPDF +      └─ images ─> vision-LLM caption ─────┘                      ├─> Qdrant (named vectors)
  pdfplumber)            └──> CLIP image vector ──────────────────────────────┘        │
                                                                                       │
User ─> Streamlit ─> FastAPI ─> text search (BGE) + image search (CLIP) ─> RRF fusion ─┘
                                    │
                                    └─> multimodal LLM (Anthropic | OpenAI | Ollama-vision)
                                        gets top passages + the retrieved images ─> answer + [n] citations
```

**How multimodality works**
- **Tables** are extracted as markdown (header repeated when a big table is split) so numbers stay aligned.
- **Images and charts** are indexed twice: a vision-LLM caption (searchable by meaning, with BGE) and a CLIP embedding (searchable by visual similarity in a shared text/image space).
- **Retrieval** runs both searches and merges them with Reciprocal Rank Fusion, then the actual images are sent to the multimodal LLM, so it reads the chart itself rather than only its caption.
- **Citations** carry modality, file and page; the UI renders cited images inline.

## Quick start

```bash
cp .env.example .env          # add an API key, or set LLM_PROVIDER=ollama
docker compose up --build     # UI on :8501, API on :8000
# Fully local:
# LLM_PROVIDER=ollama LLM_MODEL=qwen2.5vl docker compose --profile local up --build
```

## Roadmap

- [x] M1: PDF text RAG with citations, provider switch, Docker, CI
- [x] M2: Tables and images (table markdown, vision captions, CLIP image embeddings, multimodal answers)
- [ ] M3: Hybrid dense + sparse search, RRF, cross-encoder reranking, query rewriting
- [ ] M4: Evaluation harness (RAGAS, recall@k, MRR) in CI with ablation results
- [ ] M5: Tracing (Langfuse), audio ingestion, demo video, cloud deploy

## Tests

```bash
pip install -r requirements.txt && pytest -q
```

Tests use an in-memory Qdrant and deterministic fake embedders/LLM, so they run offline in CI in under a second, including an end-to-end test over a generated PDF with prose, a ruled table and an image.
