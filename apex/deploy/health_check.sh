#!/usr/bin/env bash
# APEX health check — exit 0 if ok, 1 if degraded. For cron/monitoring.
set -uo pipefail
cd "$(dirname "$0")/../.."
.venv/bin/python - <<'PY'
import sys
sys.path.insert(0, ".")
from apex.workers.health import health_report
r = health_report()
stale = [w["worker"] for w in r["workers"] if w["stale"]]
print(f"ok={r['ok']} workers={len(r['workers'])} stale={stale} "
      f"failures24h={r['unresolved_failures_24h']} "
      f"open_alerts={r['open_alerts']} unprocessed_news={r['unprocessed_news']}")
sys.exit(0 if r["ok"] else 1)
PY
