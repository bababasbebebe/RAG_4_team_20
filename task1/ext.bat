@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo .venv не найден - сначала запустите setup.bat
    exit /b 1
)

set "QUESTION=%~1"
if "%QUESTION%"=="" set /p "QUESTION=Вопрос для Википедии: "
if "%QUESTION%"=="" (
    echo Вопрос не введён. Примеры:
    echo    ext.bat "Что такое OpenVPN?"
    echo    ext.bat "Что такое OpenVPN?" http://127.0.0.1:1
    exit /b 2
)

set PYTHONPATH=%CD%\src
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

if "%~2"=="" (
    ".venv\Scripts\python.exe" scripts\ingest_cli.py external "%QUESTION%" --k 2
) else (
    ".venv\Scripts\python.exe" scripts\ingest_cli.py external "%QUESTION%" --k 2 --base-url "%~2"
)
exit /b %errorlevel%
