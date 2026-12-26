#!/usr/bin/env bash
# One-time Google Cloud setup for the Cloud Run demo, using keyless GitHub sign-in
# (Workload Identity Federation). Paste into Cloud Shell. Safe to run more than once.
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-project-f07df041-20e7-462b-b20}"
REPO="ritikesh25/enterprise-multimodal-rag-assistant-"   # the only repo allowed to deploy
REGION="${REGION:-us-central1}"
SA_NAME="github-deployer"
POOL="github"
PROVIDER="github-repo"

SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
gcloud config set project "$PROJECT_ID" --quiet >/dev/null
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"

echo "1/6 Enabling APIs (takes a minute the first time)..."
gcloud services enable iam.googleapis.com iamcredentials.googleapis.com sts.googleapis.com \
  run.googleapis.com artifactregistry.googleapis.com cloudresourcemanager.googleapis.com --quiet

echo "2/6 Service account ${SA_EMAIL}..."
gcloud iam service-accounts describe "$SA_EMAIL" >/dev/null 2>&1 || \
  gcloud iam service-accounts create "$SA_NAME" --display-name="GitHub deployer" --quiet

echo "3/6 Granting deploy roles..."
for ROLE in roles/run.admin roles/artifactregistry.admin roles/serviceusage.serviceUsageAdmin roles/iam.serviceAccountUser; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:${SA_EMAIL}" \
    --role="$ROLE" --condition=None --quiet >/dev/null
done
# Remove a role that is not needed, if it was picked by mistake.
gcloud projects remove-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/cloudprofiler.admin" --condition=None --quiet >/dev/null 2>&1 || true

echo "4/6 Workload Identity pool and GitHub provider..."
gcloud iam workload-identity-pools describe "$POOL" --location=global >/dev/null 2>&1 || \
  gcloud iam workload-identity-pools create "$POOL" --location=global --display-name="GitHub Actions" --quiet
gcloud iam workload-identity-pools providers describe "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" >/dev/null 2>&1 || \
  gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" --display-name="GitHub repo" \
    --issuer-uri="https://token.actions.githubusercontent.com" \
    --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository" \
    --attribute-condition="assertion.repository=='${REPO}'" --quiet

echo "5/6 Letting only ${REPO} act as the service account..."
gcloud iam service-accounts add-iam-policy-binding "$SA_EMAIL" --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/attribute.repository/${REPO}" \
  --quiet >/dev/null

echo "6/6 Image repository..."
gcloud artifacts repositories describe rag --location="$REGION" >/dev/null 2>&1 || \
  gcloud artifacts repositories create rag --repository-format=docker --location="$REGION" --quiet

cat <<OUT

Done. Add these three VARIABLES in GitHub (repo Settings > Secrets and variables > Actions > Variables tab):

  GCP_PROJECT          ${PROJECT_ID}
  GCP_WIF_PROVIDER     projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/providers/${PROVIDER}
  GCP_SERVICE_ACCOUNT  ${SA_EMAIL}

(GEMINI_API_KEY stays a SECRET. No service account key is needed.)
OUT
