#!/usr/bin/env bash
# APEX restore — restore a backup created by backup.sh.
# Usage: apex/deploy/restore.sh <backup_dir>
# DESTRUCTIVE: overwrites data/apex.db and data/{prices,news,documents}.
set -euo pipefail
cd "$(dirname "$0")/../.."
SRC="${1:?usage: restore.sh <backup_dir>}"
[ -f "$SRC/apex.db" ] || { echo "no apex.db in $SRC"; exit 1; }

echo "== APEX restore from $SRC =="
echo "This overwrites data/apex.db and data/{prices,news,documents}."
read -r -p "type RESTORE to continue: " confirm
[ "$confirm" = "RESTORE" ] || { echo "aborted"; exit 1; }

apex/deploy/stop.sh || true
cp "$SRC/apex.db" data/apex.db
for d in prices news documents; do
  [ -d "$SRC/$d" ] && rm -rf "data/$d" && cp -r "$SRC/$d" "data/$d"
done
apex/deploy/start.sh
echo "restore complete"
