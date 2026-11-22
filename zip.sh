#!/bin/sh
# Zip the Second Brain folder for download: everything in it, git history and
# videos included, minus the Python environment and cached files.
# Run from anywhere:  sh ~/second-brain/zip.sh
# Writes ~/second-brain-<date>.zip and prints its path and size.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
NAME="$(basename "$HERE")"
OUT="$HOME/$NAME-$(date +%Y-%m-%d-%H%M).zip"
cd "$(dirname "$HERE")"
rm -f "$OUT"
zip -rq "$OUT" "$NAME" -x "$NAME/.venv/*" "*/__pycache__/*" "*.pyc" "$NAME/.pytest_cache/*"
ls -lh "$OUT" | awk '{print $NF " (" $5 ")"}'
