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

REM Без вопроса скрипт переходит в режим подряд идущих вопросов.
".venv\Scripts\python.exe" scripts\check_question.py %*
set RC=%errorlevel%

echo.
if not "%~1"=="" exit /b %RC%
pause
exit /b %RC%
