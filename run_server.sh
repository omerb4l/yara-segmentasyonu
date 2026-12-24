#!/bin/sh
# Mobil uygulamanın bağlanacağı sunucuyu yerel ağda başlatır.
cd "$(dirname "$0")" || exit 1
exec .venv/bin/uvicorn server.app:app --host 0.0.0.0 --port 8000
