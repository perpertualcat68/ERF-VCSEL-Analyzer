#!/usr/bin/env bash
# Unix launcher for the Cursor CLI status line.
# Copy this file and statusline.py to ~/.cursor/ (or point cli-config.json here).
set -u
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PY="$ROOT/statusline.py"

if command -v python3 >/dev/null 2>&1; then
  exec python3 "$PY"
fi
if command -v python >/dev/null 2>&1; then
  exec python "$PY"
fi
printf 'statusline: python not found\n' >&2
exit 1
