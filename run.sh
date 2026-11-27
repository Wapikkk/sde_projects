#!/usr/bin/env sh
# Pasang (sekali) lalu jalankan aplikasi di Linux / macOS.
set -e
cd "$(dirname "$0")"

if [ ! -f .venv/.installed ]; then
    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    touch .venv/.installed
fi

.venv/bin/python -m streamlit run app.py
