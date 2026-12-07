#!/usr/bin/env bash
# One-time setup: creates .venv in this folder and installs everything in requirements.txt.
set -euo pipefail
cd "$(dirname "$0")"

# Pick a Python 3.10+ (Homebrew first, then whatever python3 is on PATH)
PY=""
for cand in /opt/homebrew/bin/python3 python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    PY="$cand"; break
  fi
done
if [ -z "$PY" ]; then
  echo "ERROR: no Python 3.10+ found. Install it with:  brew install python"; exit 1
fi
echo ">> Using $("$PY" --version) at $(command -v "$PY")"

if [ ! -x .venv/bin/python ]; then
  echo ">> Creating virtual environment in .venv"
  "$PY" -m venv .venv
fi

echo ">> Installing packages (this takes a minute or two)"
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

echo ">> Checking the installation"
.venv/bin/python check_setup.py
