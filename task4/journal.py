"""Один локальный JSONL-журнал на запуск."""

from datetime import datetime
import json
import logging
import os
from pathlib import Path
import re
from threading import Lock
from time import monotonic


ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger(__name__)


class RunLog:
    def __init__(self) -> None:
        self.started = monotonic()
        self.lock = Lock()
        directory = (ROOT / os.getenv("RAG_LOG_DIR", "log")).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        filename = os.getenv("RAG_LOG_NAME")
        if filename and re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(?:-\d+)?\.jsonl", filename):
            self.path = directory / filename
        else:
            stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S")
            number = 1
            while True:
                suffix = "" if number == 1 else f"-{number}"
                self.path = directory / f"{stamp}{suffix}.jsonl"
                try:
                    self.path.touch(exist_ok=False)
                    break
                except FileExistsError:
                    number += 1
        self.write("start", status="started")
        print(f"Журнал запуска • {self.path}", flush=True)

    def write(self, event: str, **fields) -> None:
        row = {"timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
               "event": event, **fields}
        line = json.dumps(row, ensure_ascii=False)
        try:
            with self.lock, self.path.open("a", encoding="utf-8", newline="\n") as file:
                file.write(line + "\n")
        except OSError:
            LOG.exception("Не удалось записать журнал %s", self.path)
