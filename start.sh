#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "============================================================"
echo "  مِداد - Arabic GPT Studio"
echo "  https://github.com/Al-Nahari/Arabic-GPT"
echo "============================================================"

if [[ ! -f "models/model_final_main.pt" ]]; then
  echo "[خطأ] ملف الأوزان models/model_final_main.pt غير موجود."
  echo "       راجع models/README.md لمعرفة طريقة الحصول عليه."
  exit 1
fi

if [[ ! -f "models/tokenizer.json" ]]; then
  echo "[تنبيه] models/tokenizer.json غير موجود بعد."
fi

PYTHON="${PYTHON:-python3}"
if ! "$PYTHON" -c "import flask, torch, tokenizers" >/dev/null 2>&1; then
  echo "[تجهيز] تثبيت المتطلبات لأول مرة..."
  "$PYTHON" -m pip install -r requirements.txt
fi

exec "$PYTHON" app/app.py "$@"
