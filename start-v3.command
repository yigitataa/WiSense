#!/bin/zsh
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/opt/node@22/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export WISENSE_VERSION=3
if [[ ! -f data/processed/v3/models/best.keras ]]; then
    .venv/bin/python -m scripts.import_v3 "$HOME/Downloads/WiSense_v3_export.zip"
fi
if [[ ! -d frontend/node_modules ]]; then
    (cd frontend && npm ci)
fi
npm --prefix frontend run build
echo "WiSense V3 · http://127.0.0.1:8003"
address="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)"
if [[ -n "$address" ]]; then
    echo "Telefon · http://$address:8003"
fi
exec .venv/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8003
