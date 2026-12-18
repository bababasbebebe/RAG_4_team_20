@echo off
setlocal EnableExtensions DisableDelayedExpansion

if /i not "%PROCESSOR_ARCHITECTURE%"=="AMD64" if /i not "%PROCESSOR_ARCHITEW6432%"=="AMD64" (
    echo This launcher requires 64-bit Windows on an x64 PC.
    goto :failed
)

pushd "%~dp0" || goto :failed
if not defined RAG_LOG_DIR set "RAG_LOG_DIR=%CD%\log"
for %%I in ("%RAG_LOG_DIR%") do set "RAG_LOG_DIR=%%~fI"
set "RAG_LAUNCH_STEP=archive"
call :begin_log
if errorlevel 1 goto :project_failed
if not exist "task1\requirements.txt" (
    echo Extract the entire ZIP into a folder, then run start.cmd there.
    goto :project_failed
)

if not defined RAG_CACHE_DIR set "RAG_CACHE_DIR=%LOCALAPPDATA%\LocalRAG"
for %%I in ("%RAG_CACHE_DIR%") do set "RAG_CACHE_DIR=%%~fI"
set "UV_CACHE_DIR=%RAG_CACHE_DIR%\uv-cache"
set "UV_PYTHON_INSTALL_DIR=%RAG_CACHE_DIR%\python"
set "UV_PYTHON_INSTALL_REGISTRY=false"
set "PYTHONDONTWRITEBYTECODE=1"
set "RAG_UV_EXE=%RAG_CACHE_DIR%\uv-0.13.13.exe"

set "RAG_LAUNCH_STEP=uv"
if not exist "%RAG_UV_EXE%" (
    call :get_uv
    if errorlevel 1 goto :project_failed
)

echo Preparing the Python environment...
set "RAG_LAUNCH_STEP=app"
set "RAG_UV_RUN=--no-config run --no-project --python 3.12 --managed-python --with-requirements requirements.txt"
rem If the packages are cached, start without contacting the package index.
if exist "%UV_PYTHON_INSTALL_DIR%" (
    "%RAG_UV_EXE%" %RAG_UV_RUN% --offline python -B -E -c "pass" >nul 2>&1
    if not errorlevel 1 set "UV_OFFLINE=true"
)
"%RAG_UV_EXE%" %RAG_UV_RUN% python -B -E -X utf8 -m task4.launch
if errorlevel 1 goto :project_failed
popd
exit /b 0

:begin_log
set "RAG_LOG_NAME="
for /f "usebackq delims=" %%L in (`powershell.exe -NoProfile -NonInteractive -Command ^
    "$ErrorActionPreference = 'Stop'; $now = [DateTimeOffset]::Now;" ^
    "$dir = $env:RAG_LOG_DIR; [void][IO.Directory]::CreateDirectory($dir);" ^
    "$stamp = $now.ToString('yyyy-MM-dd_HH-mm-ss');" ^
    "for ($i = 1; ; $i++) {" ^
    "    $suffix = if ($i -eq 1) { '' } else { '-' + $i };" ^
    "    $name = $stamp + $suffix + '.jsonl'; $path = Join-Path $dir $name;" ^
    "    try { $file = [IO.File]::Open($path, [IO.FileMode]::CreateNew); break }" ^
    "    catch [IO.IOException] { if (![IO.File]::Exists($path)) { throw } };" ^
    "};" ^
    "$writer = [IO.StreamWriter]::new($file);" ^
    "$writer.WriteLine((ConvertTo-Json -Compress -InputObject @{ timestamp = $now.ToString('o'); event = 'bootstrap'; status = 'started' }));" ^
    "$writer.Dispose(); Write-Output $name"`) do set "RAG_LOG_NAME=%%L"
if not defined RAG_LOG_NAME exit /b 1
exit /b 0

:get_uv
echo Downloading the uv launcher...
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command ^
    "$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue';" ^
    "$dir = Split-Path -Parent $env:RAG_UV_EXE; [void][IO.Directory]::CreateDirectory($dir);" ^
    "$zip = Join-Path $dir ([guid]::NewGuid().ToString() + '.zip'); $stage = $zip + '.exe';" ^
    "$url = 'https://github.com/astral-sh/uv/releases/download/0.13.13/uv-x86_64-pc-windows-msvc.zip?download=1';" ^
    "try {" ^
    "    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12;" ^
    "    try { Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip -TimeoutSec 120 } catch {" ^
    "        if (!(Get-Command python.exe -ErrorAction SilentlyContinue)) { throw };" ^
    "        Write-Host 'Windows HTTPS failed. Trying the existing Python as a download client.';" ^
    "        python.exe -I -c 'from sys import argv; from urllib.request import urlretrieve; urlretrieve(argv[1], argv[2])' $url $zip;" ^
    "        if ($LASTEXITCODE -ne 0) { throw 'uv download failed.' };" ^
    "    };" ^
    "    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne 'b656d0fee47bfac6d2656743c74131b248aaadcfa7359fa0b0c05b07d8ed576a') { throw 'uv checksum mismatch.' };" ^
    "    Add-Type -AssemblyName System.IO.Compression.FileSystem;" ^
    "    $archive = [IO.Compression.ZipFile]::OpenRead($zip);" ^
    "    try { [IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry('uv.exe'), $stage) } finally { $archive.Dispose() };" ^
    "    try { [IO.File]::Move($stage, $env:RAG_UV_EXE) } catch [IO.IOException] { if (![IO.File]::Exists($env:RAG_UV_EXE)) { throw } };" ^
    "} finally { [IO.File]::Delete($zip); [IO.File]::Delete($stage) }"
exit /b %errorlevel%

:project_failed
if defined RAG_LOG_NAME powershell.exe -NoProfile -NonInteractive -Command ^
    "$row = @{ timestamp = [DateTimeOffset]::Now.ToString('o'); event = 'launcher_failed'; status = 'error'; stage = $env:RAG_LAUNCH_STEP };" ^
    "[IO.File]::AppendAllText((Join-Path $env:RAG_LOG_DIR $env:RAG_LOG_NAME), (ConvertTo-Json -Compress -InputObject $row) + [Environment]::NewLine)"
popd
:failed
echo.
echo RAG could not start. See the error above.
pause
exit /b 1
