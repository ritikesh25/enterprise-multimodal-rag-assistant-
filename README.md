# Enterprise Multimodal RAG Assistant

Ask questions over enterprise documents (PDFs, tables, images, and later audio) and get grounded answers with page-level citations. Provider-agnostic: run on a cloud LLM (Anthropic, OpenAI) or fully offline with Ollama.

## Architecture

```
                 ┌─ text ───> chunker ───────────────┐
PDF / image ──> parser ─ tables ─> markdown (row split) ─┼─> BGE text vector ─┐
 (PyMuPDF +      └─ images ─> vision-LLM caption ─────┘                      ├─> Qdrant (named vectors)
  pdfplumber)            └──> CLIP image vector ──────────────────────────────┘        │
                                                                                       │
User ─> Streamlit ─> FastAPI ─> query rewrite ─> hybrid (BGE dense + BM25 sparse, RRF in Qdrant)
                                                   + image search (CLIP) ─> RRF ─> cross-encoder rerank ─┘
                                    │
                                    └─> multimodal LLM (Anthropic | OpenAI | Ollama-vision)
                                        gets top passages + the retrieved images ─> answer + [n] citations
```

**How multimodality works**
- **Tables** are extracted as markdown (header repeated when a big table is split) so numbers stay aligned.
- **Images and charts** are indexed twice: a vision-LLM caption (searchable by meaning, with BGE) and a CLIP embedding (searchable by visual similarity in a shared text/image space).
- **Retrieval** runs both searches and merges them with Reciprocal Rank Fusion, then the actual images are sent to the multimodal LLM, so it reads the chart itself rather than only its caption.
- **Citations** carry modality, file and page; the UI renders cited images inline.

**How retrieval works**
1. **Query rewriting:** follow-ups like "and in Q3?" are rewritten by the LLM into a standalone query using the chat history.
2. **Hybrid search:** dense BGE vectors catch meaning; BM25 sparse vectors (IDF computed by Qdrant) catch exact terms such as policy IDs, product codes and numbers. Qdrant fuses both with Reciprocal Rank Fusion in a single query.
3. **Image search:** CLIP text-to-image search runs alongside and is merged by RRF.
4. **Reranking:** the top 20 candidates are re-scored by a cross-encoder (`bge-reranker-base`) that reads query and passage together, and the best 6 go to the LLM.

Every stage has a switch (`USE_HYBRID`, `USE_RERANKER`, `REWRITE_QUERIES`) so the evaluation harness in M4 can measure each one's contribution.

> Upgrading from M2: the collection now has a BM25 sparse vector, so delete `qdrant_storage/` and re-ingest.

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
- [x] M3: Hybrid dense + sparse search, RRF, cross-encoder reranking, query rewriting
- [x] M4: Evaluation harness (retrieval metrics + LLM-judged RAGAS-style metrics) with ablations in CI
- [ ] M5: Tracing (Langfuse), audio ingestion, demo video, cloud deploy

## Evaluation

A deterministic test corpus (`src/rag/evaluation/corpus.py`) generates three enterprise PDFs with prose, ruled tables and a bar chart, and `eval/golden.jsonl` holds 15 labelled questions (answer + relevant file/page, and modality where it matters, for example a fact that only exists in the chart).

```bash
PYTHONPATH=src python -m rag.evaluation --retrieval-only   # no API key: hit@k, recall@5, MRR, nDCG@5
PYTHONPATH=src python -m rag.evaluation                    # + faithfulness, answer correctness, context relevance
```

- **Retrieval metrics:** hit@1, hit@3, recall@5, MRR, nDCG@5.
- **Generation metrics:** LLM-as-judge versions of the RAGAS metrics (faithfulness, answer correctness, context relevance). They work with any configured provider, including a local Ollama judge. Each run also writes `ragas_dataset.jsonl` in the RAGAS schema, so you can score the same answers with the `ragas` library.
- **Ablations:** every run compares `dense`, `hybrid` (dense + BM25) and `hybrid_rerank` (+ cross-encoder) and writes `eval/results/results.md`.
- **CI gate:** the `retrieval-eval` job runs the real models on every push, posts the ablation table to the job summary, and fails if recall@5 drops below 0.8.

## Tests

```bash
pip install -r requirements.txt && pytest -q
```

Tests use an in-memory Qdrant and deterministic fake embedders/LLM, so they run offline in CI in under a second, including an end-to-end test over a generated PDF with prose, a ruled table and an image.
