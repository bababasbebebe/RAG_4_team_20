"""Запускает локальный сервис и открывает страницу в браузере."""

import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
from time import monotonic
import webbrowser

import uvicorn

from task3.agent import Settings, elapsed_ms
from task3.runtime import HOST, local_socket, model_command, prepare_model, wait_for_model
from task4.app import create_app
from task4.journal import RunLog


def open_when_ready(server: uvicorn.Server, url: str, stopped: Event, journal: RunLog) -> None:
    while not stopped.wait(0.1):
        if server.started:
            journal.write("listening", status="ok", url=url, latency_ms=elapsed_ms(journal.started))
            print(f"RAG запущен • {url}\nДля остановки нажмите Ctrl+C.", flush=True)
            try:
                webbrowser.open(url)
            except webbrowser.Error:
                pass  # Адрес уже напечатан, его можно открыть вручную.
            return


def main(journal: RunLog) -> None:
    started = monotonic()
    runner, weights = prepare_model(Path(os.environ["RAG_CACHE_DIR"]).resolve())
    journal.write("model_prepared", status="ok", latency_ms=elapsed_ms(started))
    with local_socket(8081) as model_socket:
        model_port = model_socket.getsockname()[1]

    alias = Settings().llm_model
    command = model_command(runner, weights, model_port, alias)
    print("Загружаю модель на CPU…", flush=True)
    started = monotonic()
    model = subprocess.Popen(command, cwd=runner.parent)
    try:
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
        if model.poll() is None:
            model.terminate()
            model.wait()


if __name__ == "__main__":
    journal = RunLog()
    try:
        main(journal)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as error:
        journal.write("launcher_error", status="error", error_message=str(error), latency_ms=elapsed_ms(journal.started))
        sys.exit(f"Ошибка запуска: {error}")
