#!/usr/bin/env bash
# Sobe a API de reconhecimento (precisa de models/pokemon.tflite + models/class_names.json).
#   bash rodar_api.sh            # porta 8000
#   PORT=9000 MIN_CONFIDENCE=0.3 bash rodar_api.sh
cd "$(dirname "$0")" || exit 1
source venv/bin/activate || exit 1
echo ">> IP(s) deste PC (use no EXPO_PUBLIC_API_URL do app):"
ip -4 -o addr show scope global 2>/dev/null | awk '{print "   " $4}'
cd src && exec uvicorn app:app --host 0.0.0.0 --port "${PORT:-8000}"
