#!/usr/bin/env bash
# APEX quick install for a Linux laptop.
# Usage: bash deploy/install.sh
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install fastapi uvicorn httpx sqlalchemy alembic feedparser 2>/dev/null || true

# Optional: Ollama for local AI
if command -v ollama >/dev/null; then
  echo "Ollama found. Pull the small model:"
  echo "  ollama pull qwen2.5:3b-instruct"
else
  echo "Ollama not found — APEX still runs deterministic-only."
  echo "  Install: https://ollama.com  (then: ollama pull qwen2.5:3b-instruct)"
fi

# Optional: Playwright browser collection
read -rp "Install Playwright/Chromium for browser collection? [y/N] " pw
if [[ "$pw" =~ ^[Yy]$ ]]; then
  pip install playwright
  playwright install chromium
fi

python -m apex init-db

# systemd user units (optional)
if command -v systemctl >/dev/null; then
  mkdir -p ~/.config/systemd/user
  sed "s|/home/YOU/global-market-scanners|$PWD|g" deploy/apex-scheduler.service > ~/.config/systemd/user/apex-scheduler.service
  sed "s|/home/YOU/global-market-scanners|$PWD|g" deploy/apex-api.service > ~/.config/systemd/user/apex-api.service
  systemctl --user daemon-reload
  echo "Enable with: systemctl --user enable --now apex-scheduler apex-api"
  echo "And: loginctl enable-linger $USER"
fi

echo "Done. Try: python -m apex workers && python -m apex run"
