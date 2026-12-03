#!/usr/bin/env bash
# APEX install — deps, schema, optional playwright/ollama setup.
# Idempotent; safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"

echo "== APEX install =="
python3 -m venv .venv 2>/dev/null || true
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q

# DB schema
mkdir -p data
.venv/bin/python -m apex init-db

# Optional: browser collection (spec §8). Uncomment on the laptop:
# playwright install chromium

# Optional: local AI. Install ollama separately, then:
# ollama pull qwen2.5:3b-instruct
# ollama pull nomic-embed-text

# Optional: config
if [ ! -f .env ]; then
  cp apex/deploy/apex.env.example .env
  echo "Created .env from template — edit credentials there."
fi

echo "Done. Start with: apex/deploy/start.sh"
