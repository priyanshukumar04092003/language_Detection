#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -f ".venv/bin/activate" ]; then
  echo "Virtual environment not found. Create it with: python3.11 -m venv .venv"
  exit 1
fi
source .venv/bin/activate
python -m streamlit run app.py
