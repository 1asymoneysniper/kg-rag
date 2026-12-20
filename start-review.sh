#!/bin/sh
set -eu
cd "$(dirname "$0")"
python_bin=${KG_RAG_PYTHON:-/opt/miniconda3/envs/langchain1.2/bin/python}
if [ ! -x "$python_bin" ]; then python_bin=python3; fi
exec "$python_bin" -m uvicorn modules.api.main:review_app --env-file .env --host 127.0.0.1 --port "${REVIEW_PORT:-8012}"
