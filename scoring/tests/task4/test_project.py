"""Проверки на искусственном корпусе. Не требуют весов, ключей или интернета."""
from dataclasses import replace
import json
from pathlib import Path
import time

from docx import Document
from fastapi.testclient import TestClient
import httpx
import pytest

from task4.generation import ModelSettings
from task4.answers import public_query
from task4.app import create_app
from task4.builder import ROOT, Settings, WikiLookup, Project
from scoring.benchmark import metrics

QUESTION = "За сколько дней подать заявление об увольнении по собственному желанию?"


def write(folder, name, text):
    folder.mkdir(exist_ok=True, parents=True)
    doc = Document()
    doc.add_paragraph(text)
    doc.save(folder / (name + ".docx"))


def corpus(folder, days, count=1):
    write(folder, "A-HR-009", "Заявление об увольнении по собственному желанию работник обязан "
          f"направить в отдел кадров за {days} календарных дней до даты увольнения.")
    for i in range(1, count):
        write(folder, f"OTHER-{i}", f"Маршрут поставки товаров {i}. Машины отправляются со склада "
              "каждый понедельник после полудня. Диспетчер контролирует отгрузку.")
    return folder


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("EXTERNAL_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("EXTERNAL_TIMEOUT_SEC", "0.5")
    return Settings(data_dir=corpus(tmp_path / "источник 1", 37), index_dir=tmp_path / "index")


def ask(client, question=QUESTION, **options):
    return client.post("/ask", json={"question": question, **options}, headers={"X-Request-ID": "test-42"})


def assert_days(client, days):
    response = ask(client)
    assert response.status_code == 200 and response.headers["X-Request-ID"] == "test-42"
    result = response.json()
    assert result["status"] == "answered" and f"{days} календарных" in result["answer"]
    assert result["sources"][0]["doc_id"] == "A-HR-009"
    assert result["sources"][0]["excerpt"] in result["retrieved"][0]["excerpt"]
    assert result["external_source"] == {"used": False, "status": "disabled"}


def test_corpus_swap_restart_and_rejection(settings, tmp_path):
    with TestClient(create_app(settings)) as client:
        assert client.get("/").status_code == 200
        assert not client.get("/health").json()["index_ready"]
        error = ask(client)
        assert error.status_code == 503 and error.json()["error_message"] == "index_not_ready"
        assert client.post("/index").json()["documents_indexed"] == 1
        assert_days(client, 37)
        new = corpus(tmp_path / "другой корпус", 48, 30)
        r = client.post("/index", json={"data_dir": str(new)}).json()
        assert r["documents_indexed"] == r["chunks_indexed"] == 30
        assert r["elapsed_sec"] < 300
        assert_days(client, 48)
        meta = (settings.index_dir / "current.json").read_bytes()
        path = settings.index_dir / json.loads(meta)["generation"]
        assert (path / "chunks.jsonl").is_file() and (path / "report.json").is_file()
        empty = tmp_path / "empty"
        empty.mkdir()
        assert client.post("/index", json={"data_dir": str(empty)}).status_code == 400
        assert (settings.index_dir / "current.json").read_bytes() == meta
        assert_days(client, 48)
    with TestClient(create_app(replace(settings, data_dir=new))) as client:
        assert client.get("/health").json()["documents_indexed"] == 30
        assert_days(client, 48)
    assert not Project(settings).initial().count()
    (path / "chunks.jsonl").write_text("{}", encoding="utf8")
    assert not Project(replace(settings, data_dir=new)).initial().count()


def test_expired_index_and_bad_docx(settings):
    project = Project(settings)
    with pytest.raises(TimeoutError):
        project.rebuild(settings.data_dir, 0)
    assert not project.pointer.exists()
    (settings.data_dir / "bad.docx").write_bytes(b"not a zip")
    prepared, report = project.rebuild(settings.data_dir, time.monotonic() + 100)
    assert prepared.count() == 1 and len(report["load_errors"]) == 1


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "2"])
def test_input_validation(settings, top_k):
    with TestClient(create_app(settings)) as client:
        assert ask(client, top_k=top_k).status_code == 422
        assert ask(client, " ").status_code == 422
        assert ask(client, mode="remote").status_code == 422


def test_retrieved_on_refusal_and_top_k(settings):
    corpus(settings.data_dir, 37, 8)
    with TestClient(create_app(settings)) as client:
        assert client.post("/index", json={}).status_code == 200
        q = "Какие правила поставки товаров при телепортации?"
        row = ask(client, q).json()
        assert row["status"] == "insufficient_evidence" and not row["sources"]
        assert [x["rank"] for x in row["retrieved"]] == [1, 2, 3, 4, 5]
        assert len(ask(client, q, top_k=2).json()["retrieved"]) == 2


def test_degradation_and_private_queries(settings, monkeypatch):
    assert public_query("Алиса из отдела Олимп, секрет Orion, alice@tcp.org, https://x.org/TCP") == ""
    assert public_query("Закрытый проект Orion-73. Что такое TCP и UDP?") == "TCP UDP"
    assert public_query("Поясните 152-ФЗ") == "152-ФЗ"
    q = QUESTION + " Что такое TCP?"
    with TestClient(create_app(settings)) as client:
        client.post("/index")
        off = ask(client, q, mode="local_plus_external")
        assert off.status_code == 200 and off.json()["external_source"]["status"] == "disabled"
    with TestClient(create_app(replace(settings, external_enabled=True))) as client:
        assert_days(client, 37)
        started = time.monotonic()
        down = ask(client, q, mode="local_plus_external")
        assert time.monotonic() - started < 5
        assert down.status_code == 200
        row = down.json()
        assert row["external_source"]["status"] in {"unavailable", "timeout", "error"}
        assert row["status"] == off.json()["status"] and row["retrieved"] == off.json()["retrieved"]
        calls = []
        def slow(query):
            calls.append(query)
            time.sleep(.25)
            return "ok", []
        wiki = client.app.state.agent.wiki
        monkeypatch.setattr(wiki, "timeout", .05)
        monkeypatch.setattr(wiki, "lookup", slow)
        assert ask(client, q).json()["external_source"]["status"] == "disabled"
        assert ask(client, "Секрет Orion-73", mode="local_plus_external").json()["external_source"]["status"] == "disabled"
        assert ask(client, q, mode="local_plus_external").json()["external_source"]["status"] == "timeout"
        assert calls == ["TCP"]


def test_wiki_citation(settings, monkeypatch):
    from task4.search import Retrieved
    def article(self, query):
        assert query == "OpenVPN"
        return "ok", [Retrieved(source_type="external", doc_id="OpenVPN", rank=1, score=1,
                                excerpt="OpenVPN — свободная реализация виртуальной частной сети с открытым кодом.",
                                url="https://ru.wikipedia.org/wiki/OpenVPN")]
    monkeypatch.setattr(WikiLookup, "lookup", article)
    with TestClient(create_app(replace(settings, external_enabled=True))) as client:
        client.post("/index")
        row = ask(client, "Что такое OpenVPN?", mode="local_plus_external").json()
        assert row["external_source"] == {"status": "ok", "used": True}
        assert row["sources"][0]["url"].endswith("/OpenVPN")


@pytest.mark.parametrize("code", [503, 200])
def test_llm_failure_is_not_an_evidence_refusal(settings, code):
    cfg = replace(settings, model=ModelSettings(llm_mode="llm"))
    transport = httpx.MockTransport(lambda req: httpx.Response(code, json={}))
    with TestClient(create_app(cfg, transport)) as client:
        client.post("/index")
        response = ask(client)
        row = response.json()
        assert response.status_code == 503 and row["status"] == "error"
        assert row["retrieved"] and row["error_message"] in {"llm_unavailable", "invalid_llm_output"}


def test_llm_quote(settings):
    def generate(req):
        assert req.headers["authorization"] == "Bearer test-key"
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ids":["L1"]}'}}]})
    cfg = replace(settings, model=ModelSettings(llm_mode="llm", llm_api_key="test-key"))
    with TestClient(create_app(cfg, httpx.MockTransport(generate))) as client:
        client.post("/index")
        assert_days(client, 37)


def test_metrics_deduplicate_only_within_top_five():
    row = dict(id="1", status="insufficient_evidence", sources=[], latency_ms=7, external_source={"used": False},
               retrieved=[{"doc_id": key, "source_type": "local"} for key in "AAAACB"])
    result = metrics([row], [dict(id="1", expected_doc_ids=["A", "B"], expected_status="answered")])
    assert result["hit_rate@5"] == 1 and result["recall@5"] == .5
    assert result["false_refusals"] == ["1"]


def test_participant_bindings():
    import task2.confidence
    import task2.search
    import task3.agent
    import task4.answers
    import task4.search
    import ragkb
    assert Path(task2.search.__file__).resolve().is_relative_to(ROOT / "task4")
    assert task2.confidence.Corpus is task3.agent.Corpus is task4.search.Corpus
    assert task4.answers.build_evidence is task3.agent.build_evidence
    assert Path(ragkb.__file__).resolve().is_relative_to(ROOT / "task1")
    assert Path(task2.confidence.__file__).resolve().is_relative_to(ROOT / "task2")
    assert Path(task3.agent.__file__).resolve().is_relative_to(ROOT / "task3")
