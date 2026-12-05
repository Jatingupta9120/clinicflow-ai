#!/usr/bin/env bash
# Local app and database, hosted models (fast). Needs GROQ_API_KEY and GEMINI_API_KEY in .env.free.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a
source .env
source <(grep -E '^(GROQ_API_KEY|GEMINI_API_KEY)=' .env.free)
set +a
export LLM_PROVIDER=groq EMBEDDING_PROVIDER=gemini DATABASE_URL=postgresql://clinic:clinic@localhost:5433/clinic_groq
cd backend
../.venv/bin/python -m app.ingest ../sample_docs
exec ../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
