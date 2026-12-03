#!/usr/bin/env bash
# APEX status — pids + worker health report.
set -uo pipefail
cd "$(dirname "$0")/../.."
for name in scheduler api; do
  pidfile="data/run/$name.pid"
  if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "$name: running (pid $(cat "$pidfile"))"
  else
    echo "$name: stopped"
  fi
done
.venv/bin/python -m apex status 2>/dev/null || true
