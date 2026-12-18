"""Запускает локальный сервис и открывает страницу в браузере."""

import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
from time import monotonic
import webbrowser

import uvicorn

from task4.builder import load_env
from task4.generation import ModelSettings
from task3.agent import elapsed_ms
from task3.runtime import HOST, local_socket, model_command, prepare_model, wait_for_model
from task4.app import create_app
from task4.journal import RunLog


def open_when_ready(server: uvicorn.Server, url: str, stopped: Event, journal: RunLog) -> None:
    while not stopped.wait(0.1):
        if server.started:
            journal.write("listening", status="ok", url=url, latency_ms=elapsed_ms(journal.started))
            print(f"RAG запущен • {url}\nДля остановки нажмите Ctrl+C.", flush=True)
            if os.getenv("RAG_OPEN_BROWSER", "true").lower() in {"false", "0"}:
                return
            try:
                webbrowser.open(url)
            except webbrowser.Error:
                pass  # Адрес уже напечатан, его можно открыть вручную.
            return


def main(journal: RunLog) -> None:
    load_env()
    model = None
    try:
        use_llm = os.getenv("RAG_LLM", "0").lower() in {"auto", "1", "on", "true", "yes"}
        if use_llm and not os.getenv("LLM_BASE_URL"):
            started = monotonic()
            cache = Path(os.getenv("MODELS_DIR") or os.getenv("RAG_CACHE_DIR", ".models")).resolve()
            runner, weights = prepare_model(cache)
            journal.write("model_prepared", status="ok", latency_ms=elapsed_ms(started))
            with local_socket(8081) as model_socket:
                model_port = model_socket.getsockname()[1]
            alias = os.getenv("LLM_MODEL") or ModelSettings().llm_model
            command = model_command(runner, weights, model_port, alias)
            print("Загружаю модель на CPU…", flush=True)
            started = monotonic()
            model = subprocess.Popen(command, cwd=runner.parent)
            wait_for_model(model, model_port)
            journal.write("model_ready", status="ok", model=alias, latency_ms=elapsed_ms(started))
            os.environ["LLM_BASE_URL"] = f"http://{HOST}:{model_port}/v1"
            os.environ["LLM_MODEL"] = alias
        with local_socket(int(os.getenv("PORT", "8000"))) as website:
            port = website.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(create_app(journal=journal), host=HOST, port=port, access_log=False))
            stopped = Event()
            Thread(target=open_when_ready, args=(server, f"http://{HOST}:{port}/", stopped, journal), daemon=True).start()
            try:
                server.run(sockets=[website])
                if not server.started:
                    raise RuntimeError("Веб-интерфейс не запустился.")
            finally:
                stopped.set()
    finally:
        if model is not None and model.poll() is None:
            model.terminate()
            model.wait()


if __name__ == "__main__":
    load_env()
    journal = RunLog()
    try:
        main(journal)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as error:
        journal.write("launcher_error", status="error", error_message=str(error), latency_ms=elapsed_ms(journal.started))
        sys.exit(f"Ошибка запуска: {error}")
