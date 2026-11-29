#!/bin/bash
# Double-click (macOS) to start the manual test for a phone: the page opens with a QR code to scan.
cd "$(dirname "$0")" || exit 1
PY="${CS230_PYTHON:-}"
[ -z "$PY" ] && [ -x ../cs230-venv/env/bin/python ] && PY=../cs230-venv/env/bin/python
[ -z "$PY" ] && [ -x .venv/bin/python ] && PY=.venv/bin/python
[ -z "$PY" ] && PY=python3
echo "Starting the manual test server (keep this window open; close it to stop)..."
"$PY" -u eagle_manual.py --phone
echo
echo "The server stopped. The messages above say why."
read -r -p "Press Enter to close."
