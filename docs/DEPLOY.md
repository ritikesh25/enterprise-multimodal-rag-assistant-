# Deploying

Every push to `main` publishes a Docker image to GitHub Container Registry
(`ghcr.io/ritikesh25/enterprise-multimodal-rag-assistant`), built by `.github/workflows/docker.yml`.

## Free public demo: Google Cloud Run + Gemini free tier

The demo image (`deploy/space/Dockerfile`) runs everything in one container: embedded Qdrant on local disk, FastAPI and Streamlit, with all models baked in. It uses Google's free Gemini API (`gemini-3.5-flash-lite`, multimodal). `.github/workflows/deploy-cloudrun.yml` builds it and deploys it to Cloud Run on every push to `main`.

Cloud Run scales to zero, so you pay nothing while nobody is using it. The free tier covers 180,000 vCPU-seconds and 360,000 GiB-seconds a month, about 25 hours of active use at 2 vCPU / 4 GiB. Image storage in Artifact Registry costs about $0.25 a month beyond the free 0.5 GB. Set a budget alert in Google Cloud Billing.

One-time setup (keyless: no service account key, so it works with the "Secure by Default" policy that blocks key creation):
1. **Gemini key:** create one at https://aistudio.google.com/apikey and add it as the repository **secret** `GEMINI_API_KEY`. Free-tier prompts may be used by Google to improve its products, which is fine for the public sample documents.
2. **Google Cloud:** create a project at https://console.cloud.google.com, open Cloud Shell (the `>_` icon), and run
   `PROJECT_ID=<your-project-id> bash <(curl -sL https://raw.githubusercontent.com/ritikesh25/enterprise-multimodal-rag-assistant-/main/deploy/cloudrun/setup-gcp.sh)`.
   It enables the APIs, grants the deploy roles, sets up Workload Identity Federation limited to this repository, and prints three values.
3. **GitHub repository variables:** add `GCP_PROJECT`, `GCP_WIF_PROVIDER` and `GCP_SERVICE_ACCOUNT` with the printed values.
4. Run "Deploy demo to Google Cloud Run" from the Actions tab. The URL appears in the run summary.

The service is made public with `--no-invoker-iam-check`, which works even where domain-restricted sharing blocks `allUsers`.

Demo safeguards (`DEMO_MODE=true`): the sample corpus is preloaded, uploads are disabled, each visitor gets 10 questions an hour, there are 300 a day in total, questions are capped at 500 characters and answers at 600 tokens, and Cloud Run runs at most one instance. These limits keep the demo inside Gemini's free quota.

Hugging Face Spaces is still supported by `.github/workflows/deploy-space.yml` (secret `HF_TOKEN`, `GEMINI_API_KEY`, variable `HF_SPACE`), but since 2026 Docker Spaces need a Hugging Face PRO plan.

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
