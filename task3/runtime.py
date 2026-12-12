"""Подготовка локальных весов и запуск llama.cpp на CPU."""

import hashlib
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.request import urlopen
from zipfile import ZipFile

import httpx


HOST = "127.0.0.1"
LLAMA_RELEASE = "b13146"
LLAMA_ZIP = f"llama-{LLAMA_RELEASE}-bin-win-cpu-x64.zip"
LLAMA_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE}/{LLAMA_ZIP}"
LLAMA_SHA = "8664888616ebdfbccf2c0bc0f41506631c36eaff766e220deaf40a5d8a28cdc8"
CRT_URL = (
    "https://download.microsoft.com/download/4/7/c/47c6134b-d61f-4024-83bd-b9c9ea951c25/"
    "Microsoft.VCLibs.x64.14.00.Desktop.appx"
)
CRT_SHA = "b56a9101f706f9d95f815f5b7fa6efbac972e86573d378b96a07cff5540c5961"
MODEL = "Qwen3.5-2B-Q3_K_M.gguf"
MODEL_REVISION = "f6d5376be1edb4d416d56da11e5397a961aca8ae"
MODEL_URL = f"https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/{MODEL_REVISION}/{MODEL}?download=true"
MODEL_SHA = "8b049f98461020b7e15797e13413fc63b9b500ffa883c74618b618ecbc2bfccf"
MODEL_BYTES = 1107149056
MIB = 1024 * 1024


def download(url: str, target: Path, checksum: str) -> None:
    print(f"Скачиваю {target.name}…", flush=True)
    digest = hashlib.sha256()
    downloaded = 0
    next_report = 128 * MIB
    with urlopen(url, timeout=60) as response, target.open("wb") as file:
        while block := response.read(4 * MIB):
            file.write(block)
            digest.update(block)
            downloaded += len(block)
            if downloaded >= next_report:
                print(f"  Скачано {downloaded // MIB} МиБ", flush=True)
                next_report += 128 * MIB
    if digest.hexdigest() != checksum:
        raise RuntimeError(f"Не совпала контрольная сумма {target.name}.")


def prepare_model(cache: Path) -> tuple[Path, Path]:
    cache.mkdir(parents=True, exist_ok=True)
    runner = cache / f"llama-{LLAMA_RELEASE}" / "llama-server.exe"
    if not runner.is_file():
        with TemporaryDirectory(dir=cache) as temporary:
            temp = Path(temporary)
            unpacked = temp / "llama"
            archive = temp / LLAMA_ZIP
            download(LLAMA_URL, archive, LLAMA_SHA)
            with ZipFile(archive) as source:
                source.extractall(unpacked)

            # DLL лежат рядом с exe, поэтому системная установка Visual C++ не нужна.
            runtime = temp / "Microsoft.VCLibs.x64.14.00.Desktop.appx"
            download(CRT_URL, runtime, CRT_SHA)
            with ZipFile(runtime) as source:
                for name in source.namelist():
                    if name.startswith(("msvcp140", "vcruntime140")) and name.endswith(".dll"):
                        source.extract(name, unpacked)
            try:
                unpacked.rename(runner.parent)
            except FileExistsError:
                if not runner.is_file():
                    raise

    weights = cache / MODEL_REVISION[:12] / MODEL
    if not weights.is_file() or weights.stat().st_size != MODEL_BYTES:
        weights.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=weights.parent) as temporary:
            part = Path(temporary) / MODEL
            download(MODEL_URL, part, MODEL_SHA)
            try:
                part.replace(weights)
            except PermissionError:
                if not weights.is_file() or weights.stat().st_size != MODEL_BYTES:
                    raise
    return runner, weights


def local_socket(port: int) -> socket.socket:
    sock = socket.socket()
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((HOST, port))
        except OSError as error:
            if error.winerror not in (10013, 10048):
                raise
            sock.bind((HOST, 0))
    except OSError:
        sock.close()
        raise
    return sock


def wait_for_model(model: subprocess.Popen, port: int) -> None:
    deadline = monotonic() + 120
    with httpx.Client(timeout=1, trust_env=False) as client:
        while monotonic() < deadline and model.poll() is None:
            try:
                response = client.get(f"http://{HOST}:{port}/health")
                if response.status_code == 200 and model.poll() is None:
                    return
            except httpx.RequestError:
                pass
            sleep(0.25)
    raise RuntimeError(f"Сервер модели не запустился. Код процесса: {model.poll()}.")


def model_command(runner: Path, weights: Path, port: int, alias: str) -> list[str]:
    return [
        str(runner), "--model", str(weights), "--alias", alias,
        "--host", HOST, "--port", str(port), "--ctx-size", "3072",
        "--parallel", "1", "--threads", "4", "--batch-size", "256", "--ubatch-size", "128",
        "--cache-ram", "0", "--no-cache-idle-slots", "--n-gpu-layers", "0", "--reasoning", "off", "--no-warmup",
        "--no-webui", "--cors-origins", "localhost", "--offline", "--log-verbosity", "2",
    ]
