@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo .venv не найден - сначала запустите setup.bat
    pause
    exit /b 1
)
set PYTHONPATH=%CD%\src
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

echo.
echo 1. тесты и синтетический корпус
".venv\Scripts\python.exe" -m pytest -q --no-header -p no:cacheprovider
if errorlevel 1 goto :error
".venv\Scripts\python.exe" scripts\ingest_cli.py smoke
if errorlevel 1 goto :error

echo.
echo 2. индексация Dataset A и отчёт о качестве
".venv\Scripts\python.exe" scripts\ingest_cli.py build --out out\dataset_a --quiet
if errorlevel 1 goto :error
".venv\Scripts\python.exe" scripts\ingest_cli.py validate --report out\dataset_a\ingest_report.json
if errorlevel 1 goto :error

echo.
echo 3. демонстрация
".venv\Scripts\python.exe" scripts\demo.py %*
if errorlevel 1 goto :error

echo.
echo готово. отчёт сформирован: out\dataset_a\ingest_report.md
exit /b 0

:error
echo.
echo ОШИБКА - смотрите вывод выше
if /I "%~1"=="--nopause" exit /b 1
if /I "%~2"=="--nopause" exit /b 1
if /I "%~3"=="--nopause" exit /b 1
pause
exit /b 1
