#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
apex/deploy/stop.sh
sleep 2
apex/deploy/start.sh
