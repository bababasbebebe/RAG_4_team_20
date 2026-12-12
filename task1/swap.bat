@echo off
REM пример: swap.bat C:\path\to\Dataset_B\documents
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if "%~1"=="" (
    echo использование: swap.bat ^<папка с документами^>
    exit /b 2
)
if not exist "%~1" (
    echo папка не найдена: %~1
    exit /b 2
)
if not exist ".venv\Scripts\python.exe" (
    echo .venv не найден - сначала запустите setup.bat
    exit /b 1
)
set PYTHONPATH=%CD%\src
set PYTHONUTF8=1

".venv\Scripts\python.exe" scripts\ingest_cli.py build --data-dir "%~1" --out out\swapped --quiet || exit /b 1
".venv\Scripts\python.exe" scripts\ingest_cli.py validate --report out\swapped\ingest_report.json || exit /b 1

echo.
echo фрагменты для индекса: out\swapped\index\chunks.jsonl
echo отчёт для проверки:  out\swapped\ingest_report.md
exit /b 0
