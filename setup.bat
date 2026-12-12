@echo off
setlocal
chcp 65001 >nul

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] создаю .venv ...
    py -3.12 -m venv .venv || python -m venv .venv || goto :error
)

echo [2/2] устанавливаем библиотеки ...
REM pytest нужен demo.bat: первым шагом он прогоняет тесты.
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt pytest==9.2.0 || goto :error

echo.
echo готово. дальше: demo.bat
exit /b 0

:error
echo.
echo НЕ УДАЛОСЬ. нужен Python 3.12+: https://www.python.org/downloads/
exit /b 1
