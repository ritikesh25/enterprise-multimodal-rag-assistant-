# Single-container public demo for Hugging Face Spaces (free CPU tier: 2 vCPU, 16 GB RAM).
# Embedded Qdrant on local disk, FastAPI on 127.0.0.1:8000, Streamlit on the public port 7860.
FROM python:3.12-slim
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    PYTHONPATH=/home/user/app/src FASTEMBED_CACHE_PATH=/home/user/models PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

ENV DEMO_MODE=true \
    LLM_PROVIDER=anthropic LLM_MODEL=claude-haiku-5-5 MAX_OUTPUT_TOKENS=600 \
    QDRANT_PATH=/home/user/app/data/qdrant IMAGE_DIR=/home/user/app/data/images \
    RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2 \
    RATE_LIMIT_PER_IP=10 DAILY_QUESTION_CAP=300 \
    API_URL=http://127.0.0.1:8000

COPY --chown=user src ./src
# Bake the embedding, BM25, CLIP and reranker models into the image so cold starts skip downloads.
RUN python -c "from rag.config import get_settings as g; from rag.embeddings import FastEmbedder, CrossEncoderReranker; \
s=g(); e=FastEmbedder(s.embed_model, s.clip_text_model, s.clip_image_model, s.sparse_model); \
e._text; e._clip_text; e._clip_image; e._sparse; CrossEncoderReranker(s.rerank_model)._ce"
COPY --chown=user api ./api
COPY --chown=user ui ./ui
COPY --chown=user deploy/space/start.sh ./start.sh

EXPOSE 7860
CMD ["bash", "start.sh"]
