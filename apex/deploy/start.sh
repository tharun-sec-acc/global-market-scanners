#!/usr/bin/env bash
# Start APEX scheduler (all workers) + API. Foreground-friendly via systemd;
# standalone use: nohup apex/deploy/start.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"
PIDDIR="$ROOT/data/run"
mkdir -p "$PIDDIR"

if [ -f "$PIDDIR/scheduler.pid" ] && kill -0 "$(cat "$PIDDIR/scheduler.pid")" 2>/dev/null; then
  echo "scheduler already running (pid $(cat "$PIDDIR/scheduler.pid"))"
else
  nohup .venv/bin/python -m apex run >> data/apex-scheduler.log 2>&1 &
  echo $! > "$PIDDIR/scheduler.pid"
  echo "scheduler started (pid $!)"
fi

if [ -f "$PIDDIR/api.pid" ] && kill -0 "$(cat "$PIDDIR/api.pid")" 2>/dev/null; then
  echo "api already running (pid $(cat "$PIDDIR/api.pid"))"
else
  nohup .venv/bin/python -m apex api --host 127.0.0.1 --port 8700 \
    >> data/apex-api.log 2>&1 &
  echo $! > "$PIDDIR/api.pid"
  echo "api started (pid $!) — http://127.0.0.1:8700"
fi
