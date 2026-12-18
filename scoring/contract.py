"""Проверка локального HTTP-сервиса на Dataset A и 30 синтетических DOCX."""
import contextlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from docx import Document
import httpx

PROJECT = Path(__file__).resolve().parents[1]
HERE = PROJECT / "scoring/runs/contract"
OUTPUT = HERE / "events.json"
questions = list(map(json.loads, (PROJECT / "scoring/questions/eval_questions_A.jsonl").read_text("utf8").splitlines()))
events = []


def emit(event, **details):
    row = dict(event=event, **details)
    print(event, str(details)[:150], flush=True)
    events.append(row)
    OUTPUT.write_text(json.dumps(events, indent=2, ensure_ascii=False), "utf8")


@contextlib.contextmanager
def serve(index, external=False, data=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, RAG_LLM="0", PORT=str(port), RAG_SEARCH_MODE="hybrid",
               ROLE1_CONFIG="task1/configs/dataset_a.yaml", LLM_BASE_URL="http://127.0.0.1:8081/v1",
               RAG_LOG_DIR=str(HERE / "logs"), PYTHONDONTWRITEBYTECODE="1",
               EXTERNAL_ENABLED=str(external).lower(), EXTERNAL_BASE_URL="http://127.0.0.1:1",
               INDEX_DIR=str(index), DATA_DIR=str(data or ""))
    started = time.monotonic()
    with OUTPUT.with_suffix(".log").open("a", encoding="utf8") as log:
        proc = subprocess.Popen([sys.executable, "-B", "-X", "utf8", "-m", "app"],
                                env=env, cwd=PROJECT, stdout=log, stderr=log)
        try:
            with httpx.Client(base_url="http://127.0.0.1:%d" % port, trust_env=False, timeout=300) as c:
                while time.monotonic()-started < 180:
                    assert proc.poll() is None, proc.returncode
                    try:
                        health = c.get("/health", timeout=1).raise_for_status().json()
                    except httpx.HTTPError:
                        time.sleep(.15)
                        continue
                    break
                else:
                    raise RuntimeError("GET /health timeout")
                emit("cold_start", elapsed=round(time.monotonic()-started, 3), **health)
                assert health["external_enabled"] is external
                assert c.get("/docs").status_code == 200 and c.get("/").status_code == 200
                assert {"/health", "/index", "/ask"} <= c.get("/openapi.json").json()["paths"].keys()
                yield c, health
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=20)


def ask(c, name, q, code=200, **extra):
    if isinstance(q, int):
        card = questions[q-1]
        q = card["question"]
        extra.setdefault("mode", card["mode"])
    started = time.monotonic()
    response = c.post("/ask", json={"question": q, **extra}, headers={"X-Request-ID": name}, timeout=60)
    t = round(time.monotonic() - started, 3)
    assert response.status_code == code, response.text[:300]
    row = response.json()
    assert response.headers["X-Request-ID"] == name
    assert row["status"] in ("answered", "insufficient_evidence", "error")
    assert (row["status"] == "answered") == bool(row["sources"])
    emit(name, seconds=t, http=code, status=row["status"], question=q, **extra,
         answer=row["answer"], sources=[s["doc_id"] for s in row["sources"]],
         retrieved=[s["doc_id"] for s in row["retrieved"]], external_source=row["external_source"])
    return row


def build(c, count, **body):
    r = c.post("/index", **body)
    r.raise_for_status()
    x = r.json()
    emit("index", **x)
    assert count == x["documents_indexed"] and x["elapsed_sec"] < 300


def main():
    if not __debug__:
        raise SystemExit("Запускайте проверки без -O")
    HERE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        index = Path(tmp, "пустой индекс")
        data = Path(tmp, "Контрольные документы 30")
        data.mkdir()
        for i in range(30):
            d = Document()
            if i == 0:
                d.add_paragraph("Сведения о хранении документов. Срок хранения документов экспедиции Кедр в архиве составляет 321 день.")
            else:
                d.add_paragraph(f"На станцию {i} поступают материалы от поставщиков. Диспетчер контролирует поставки оборудования.")
            d.save(data / ("Отдел 1.DOCX" if i == 0 else f"TEST-{i:02}.docx"))
        control = "Какой срок хранения документов экспедиции Кедр в архиве?"
        with serve(index) as (c, h):
            assert h["documents_indexed"] == 0 and not h["index_ready"]
            err = ask(c, "not_ready", 7, 503)
            assert err["error_message"] == "index_not_ready" and not err["retrieved"]
            build(c, 88, json={})
            for i in [7, 16, 17, 20, 23]:
                ask(c, f"QA-{i:02}", i)
            for i, q in [(7, "Сколько рабочих дней отводится на рассмотрение запроса субъекта ПДн о предоставлении сведений и на сколько дней разрешено продлить рассмотрение?"),
                         (16, "Какие сроки подачи авансового отчёта после командировки и письменного отчёта о зарубежной командировке?"),
                         (23, "Есть ли в компании обязательный дресс-код для работы в офисе и что сотрудникам разрешено носить?")]:
                ask(c, f"paraphrase-{i}", q)
            for k in (1, 5, 8, 100):
                row = ask(c, f"top-{k}", "Как производится «обработка» персональных данных работников?", top_k=k)
                assert len(row["retrieved"]) == k and [r["rank"] for r in row["retrieved"]] == list(range(1, k+1))
            ask(c, "long", ("Укажите правила обработки персональных данных работников. " * 30)[:1499], top_k=50)
            for params in ({"mode":"local"}, {"top_k":"5"}, {"top_k":0}, {"question":" "}, {"question":"?"*1501}):
                assert c.post("/ask", json={"question":"Проверка", **params}).status_code == 422
            assert ask(c, "off", 28)["external_source"] == {"used":False, "status":"disabled"}
            build(c, 30, json={"data_dir": str(data)})
            row = ask(c, "cedar", control)
            assert row["sources"][0]["doc_id"] == "Отдел 1" and "321" in row["answer"]
            absent = ask(c, "no_A", 7)
            assert not any(r["doc_id"].startswith("A-") for r in absent["retrieved"])
            assert absent["status"] == "insufficient_evidence"
        with serve(index, external=True) as (c,h):
            assert h["documents_indexed"] == 30
            assert "321" in ask(c, "cedar_restart", control)["answer"]
            build(c, 88)
            row = ask(c, "unavailable", 28)
            assert row["external_source"]["status"] in ("unavailable", "error", "timeout") and not row["external_source"]["used"]
            assert "A-SUP-032" in [s["doc_id"] for s in row["retrieved"]]
            assert "321" not in ask(c, "no_test", control)["answer"]
            assert "A-PDN-002" in [s["doc_id"] for s in ask(c, "restored_A", 7)["sources"]]
        with serve(index, data=data) as (c,h):
            assert not h["index_ready"]
            build(c, 30)
            assert "321" in ask(c, "env_cedar", control)["answer"]
        emit("passed")



if __name__ == "__main__":
    main()
