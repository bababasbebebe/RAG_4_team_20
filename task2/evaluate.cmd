@echo off
setlocal
pushd "%~dp0.." || exit /b 1
if not exist "task2\search.py" goto missing
if not exist "task1\eval\questions_manual.json" goto missing
if not defined RAG_CACHE_DIR set "RAG_CACHE_DIR=%LOCALAPPDATA%\LocalRAG"
set "UV_CACHE_DIR=%RAG_CACHE_DIR%\uv-cache"
set "UV_PYTHON_INSTALL_DIR=%RAG_CACHE_DIR%\python"
set "UV_PYTHON_INSTALL_REGISTRY=false"
set "RAG_UV_EXE=%RAG_CACHE_DIR%\uv-0.13.13.exe"
set "MODULE=task2.evaluate"
if /I "%~1"=="agent" set "MODULE=task2.check_agent --split both"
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
pause
exit /b 0
:env
echo Run start.cmd once or prepare .venv as described in task2/README.md.
goto failed
:missing
echo Extract task2 into the project folder next to task1, task3 and task4.
:failed
echo Evaluation failed. See task2/README.md.
popd
pause
exit /b 1
