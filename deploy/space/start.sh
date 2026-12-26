#!/usr/bin/env bash
set -e
mkdir -p data
uvicorn api.main:app --host 127.0.0.1 --port 8000 &
exec streamlit run ui/app.py --server.port "${PORT:-7860}" --server.address 0.0.0.0 --server.headless true \
  --browser.gatherUsageStats false
