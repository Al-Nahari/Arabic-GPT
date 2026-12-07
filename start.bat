@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo   مِداد - Arabic GPT Studio
echo   https://github.com/Al-Nahari/Arabic-GPT
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo [خطأ] لم يُعثر على python في PATH. ثبّت Python 3.10+ أولًا.
  pause
  exit /b 1
)

if not exist "models\model_final_main.pt" (
  echo [خطأ] ملف الأوزان models\model_final_main.pt غير موجود.
  echo        راجع models\README.md لمعرفة طريقة الحصول عليه.
  pause
  exit /b 1
)

if not exist "models\tokenizer.json" (
  echo [تنبيه] models\tokenizer.json غير موجود بعد.
  echo         ستفتح الواجهة لوحة إضافة المُرمِّز تلقائيًا.
  echo.
)

python -c "import flask, torch, tokenizers" >nul 2>nul
if errorlevel 1 (
  echo [تجهيز] تثبيت المتطلبات لأول مرة...
  python -m pip install -r requirements.txt
  if errorlevel 1 (
    echo [خطأ] فشل تثبيت المتطلبات.
    pause
    exit /b 1
  )
)

python app\app.py %*
if errorlevel 1 pause
