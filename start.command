#!/bin/zsh
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/opt/node@22/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if [[ ! -x .venv/bin/python ]]; then
    echo 'Python ortamı bulunamadı. README kurulum adımını uygulayın.'
    exit 1
fi
if [[ ! -f frontend/dist/index.html ]]; then
    (cd frontend && npm ci && npm run build)
fi
address="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)"
echo "WiSense · http://127.0.0.1:8000"
if [[ -n "$address" ]]; then
    echo "Telefon · http://$address:8000"
fi
if curl -fsS --max-time 2 http://127.0.0.1:8000/api/health 2>/dev/null | grep -q '"environment":"classroom"'; then
    echo 'WiSense zaten çalışıyor.'
    exit 0
fi
exec .venv/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
