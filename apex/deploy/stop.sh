#!/usr/bin/env bash
# Graceful APEX stop — SIGTERM lets workers checkpoint before exit.
set -euo pipefail
cd "$(dirname "$0")/../.."
PIDDIR="data/run"
for name in scheduler api; do
  pidfile="$PIDDIR/$name.pid"
  if [ -f "$pidfile" ]; then
    pid="$(cat "$pidfile")"
    if kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid"
      echo "sent SIGTERM to $name (pid $pid)"
    fi
    rm -f "$pidfile"
  fi
done
