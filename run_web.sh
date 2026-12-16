#!/bin/bash
# ellipsofit web app, desktop version (Linux / WSL / macOS)
# Usage: bash run_web.sh [--port 8765] [--no-browser] [--data-dir DIR] [--idle-exit SEC]
# Fit records: ~/.ellipsofit/records.json   Stop: Ctrl-C
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
PY=python3; command -v python3 >/dev/null || PY=python
exec "$PY" webapp/desktop.py "$@"
