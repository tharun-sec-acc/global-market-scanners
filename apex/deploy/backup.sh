#!/usr/bin/env bash
# APEX backup — consistent SQLite snapshot + data dir archive.
# Usage: apex/deploy/backup.sh [dest_dir]
set -euo pipefail
cd "$(dirname "$0")/../.."
DEST="${1:-backups/apex-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$DEST"

echo "== APEX backup -> $DEST =="
# SQLite online backup (safe while workers run)
.venv/bin/python - <<PY
import sqlite3
src = sqlite3.connect("data/apex.db")
dst = sqlite3.connect("$DEST/apex.db")
src.backup(dst)
dst.close(); src.close()
print("db snapshot ok")
PY

# Parquet/news/documents payloads (append-only, safe to copy live)
for d in prices news documents; do
  [ -d "data/$d" ] && cp -r "data/$d" "$DEST/$d"
done
tar -czf "$DEST/data.tar.gz" -C data prices news documents 2>/dev/null || true
echo "backup complete: $DEST"
