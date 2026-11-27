@echo off
rem Pasang (sekali) lalu jalankan aplikasi di Windows.
cd /d "%~dp0"

if not exist .venv\.installed (
    python -m venv .venv || goto :error
    .venv\Scripts\python -m pip install -r requirements.txt || goto :error
    type nul > .venv\.installed
)

.venv\Scripts\python -m streamlit run app.py
goto :eof

:error
echo Pemasangan gagal. Pastikan Python 3.10 atau lebih baru sudah terpasang.
pause
exit /b 1
