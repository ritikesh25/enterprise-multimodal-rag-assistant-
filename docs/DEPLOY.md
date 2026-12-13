# Deploying

Every push to `main` publishes a Docker image to GitHub Container Registry
(`ghcr.io/ritikesh25/enterprise-multimodal-rag-assistant-`), built by `.github/workflows/docker.yml`.

## Free public demo: Hugging Face Spaces

The free CPU Space (2 vCPU, 16 GB RAM) fits the whole stack in one container: embedded Qdrant on local disk, FastAPI and Streamlit, with all models baked into the image (`deploy/space/Dockerfile`). Pushes to `main` redeploy it through `.github/workflows/deploy-space.yml`.

One-time setup:
1. Create a Hugging Face account and a **write** access token (Settings, Access Tokens).
2. In this GitHub repo, under Settings, Secrets and variables, Actions:
   - secret `HF_TOKEN` = the token
   - secret `ANTHROPIC_API_KEY` = your API key (the workflow copies it into the Space's secrets)
   - variable `HF_SPACE` = `<hf-username>/enterprise-rag-demo`
3. Run the workflow from the Actions tab (or push to `main`). The first build takes about 10 minutes.

Demo safeguards (`DEMO_MODE=true`): the sample corpus is preloaded, uploads are disabled, each visitor gets 10 questions an hour, there are 300 questions a day in total, questions are capped at 500 characters, answers at 600 tokens, and it uses a small, cheap model (`claude-haiku-5-5`). With those caps the worst case is roughly 300 questions × ~4k tokens a day; set a monthly spend limit in the Anthropic console as a hard stop. Free Spaces sleep after 48 hours without visitors and wake on the next visit.

## Option A: a single cloud VM (simplest, about $10-20/month)

Works on any VM with 4 GB RAM or more (AWS Lightsail/EC2, GCP e2-medium, Azure B2s, Hetzner CX22).

```bash
# on the VM
curl -fsSL https://get.docker.com | sh
git clone https://github.com/ritikesh25/enterprise-multimodal-rag-assistant-.git rag && cd rag
cp .env.example .env   # set LLM_PROVIDER and the API key
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d
```

The UI is then on port 8501 and the API on port 8000. Put a reverse proxy with TLS in front, for example Caddy:
`caddy reverse-proxy --from rag.example.com --to localhost:8501`.

If the GHCR package is private, run `docker login ghcr.io` with a personal access token first, or make the package public in GitHub under Packages.

## Option B: managed containers

- **Qdrant:** use Qdrant Cloud's free tier and set `QDRANT_URL` (and `QDRANT_API_KEY` if you add one to the client).
- **API:** deploy the image to Render, Railway, Fly.io or Google Cloud Run with the command
  `uvicorn api.main:app --host 0.0.0.0 --port $PORT` and the variables from `.env.example`.
- **UI:** a second service from the same image with
  `streamlit run ui/app.py --server.port $PORT --server.address 0.0.0.0` and `API_URL` pointing to the API.

Mount a persistent disk at `/app/data` so extracted images survive restarts, and at `/root/.cache` so models are not downloaded again.

## Observability

Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` (Langfuse Cloud or self-hosted) to send a trace for every question: query rewrite, retrieval hits, and the generation with model and token usage. Without these keys, the same stage timings and token counts are returned in each API response (`trace`) and logged as JSON lines.
