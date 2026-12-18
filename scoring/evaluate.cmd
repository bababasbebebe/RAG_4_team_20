@echo off
setlocal
pushd "%~dp0.." || exit /b 1
if not exist "task4\compat\task2\search.py" goto missing
if not exist "task1\eval\questions_manual.json" goto missing
if not exist "task2\evaluate.py" goto missing
if not defined RAG_CACHE_DIR set "RAG_CACHE_DIR=%LOCALAPPDATA%\LocalRAG"
set "UV_CACHE_DIR=%RAG_CACHE_DIR%\uv-cache"
set "UV_PYTHON_INSTALL_DIR=%RAG_CACHE_DIR%\python"
set "UV_PYTHON_INSTALL_REGISTRY=false"
set "RAG_UV_EXE=%RAG_CACHE_DIR%\uv-0.13.13.exe"
set "MODULE=scoring.evaluate"
if /I "%~1"=="replay" set "MODULE=scoring.replay"
if /I "%~1"=="contract" set "MODULE=scoring.contract"
if /I "%~1"=="agent" set "MODULE=scoring.evaluate agent --split both"
if /I "%~1"=="benchmark" set "MODULE=scoring.benchmark --repeat 10"
if /I "%~1"=="verify" set "MODULE=scoring.verify_sources"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -B -X utf8 -m %MODULE%
  goto done
)
if not exist "%RAG_UV_EXE%" goto env
"%RAG_UV_EXE%" --no-config run --no-project --python 3.12 --managed-python --with-requirements requirements.txt --offline python -B -X utf8 -m %MODULE%
:done
if errorlevel 1 goto failed
echo Done.
popd
if not defined RAG_NO_PAUSE pause
exit /b 0
:env
echo Run start.cmd once or prepare .venv as described in README.md.
goto failed
:missing
echo Extract all four project folders first.
:failed
echo Evaluation failed. See README.md.
popd
if not defined RAG_NO_PAUSE pause
exit /b 1
