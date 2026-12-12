"""Регрессии на дефектах ревью: до правок падали все, после — проходят."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ragkb.chunking import _split_long_text, chunk_document
from ragkb.config import ChunkingConfig, ExternalConfig
from ragkb.contracts import Block, Document
from ragkb.external.wiki import WikiSource
from ragkb.normalize import clean_text, junk_ratio

HANG_TIMEOUT_S = 5
LOCAL_API = "http://localhost/w/api.php"


def _doc(blocks: list[Block]) -> Document:
    """Документ без файла: чанкингу нужны только блоки."""
    return Document(doc_id="X", title="T", text="", path="x.docx", blocks=blocks)


class _Resp:
    """Минимальная замена requests.Response."""

    def __init__(self, code: int, payload: dict | None = None) -> None:
        self.status_code, self._payload, self.text = code, payload, ""

    def json(self) -> dict | None:
        return self._payload


class _OkSession:
    """MediaWiki, которая всегда находит статью OpenVPN."""

    def get(self, url: str, params: dict | None = None, **kwargs: object) -> _Resp:
        if (params or {}).get("list") == "search":
            return _Resp(200, {"query": {"search": [{"title": "OpenVPN"}]}})
        return _Resp(200, {"query": {"pages": {"1": {
            "title": "OpenVPN", "extract": "OpenVPN — свободная реализация VPN."}}}})


class _SlowServerError:
    """Сервер тратит 90% таймаута на попытку и отвечает 503."""

    def get(self, url: str, params: dict | None = None, timeout: float = 1.0, **kwargs: object) -> _Resp:
        time.sleep(timeout * 0.9)
        return _Resp(503)


class _BadRequest:
    """Сервер отвергает любой запрос кодом 400: это ошибка запроса, а не недоступность."""

    def get(self, *args: object, **kwargs: object) -> _Resp:
        return _Resp(400)


def test_split_long_text_keeps_sentence_order() -> None:
    """Короткое предложение перед сверхдлинным должно остаться первым (R1)."""
    cfg = ChunkingConfig(target_chars=80, min_chars=20, max_chars=100, overlap_chars=0)
    text = "Первое короткое предложение. Второе " + "слово " * 40 + "конец."
    pieces = _split_long_text(text, cfg)
    assert pieces[0].startswith("Первое"), [piece[:20] for piece in pieces]


def test_chunk_never_exceeds_max_chars_with_many_small_blocks() -> None:
    """Переводы строк между блоками входят в max_chars (R2, продакшн-конфиг)."""
    cfg = ChunkingConfig()
    chunks = chunk_document(_doc([Block(kind="paragraph", text="я") for _ in range(900)]), cfg)
    assert all(chunk.n_chars <= cfg.max_chars for chunk in chunks), [c.n_chars for c in chunks]


def test_chunk_respects_max_when_target_equals_max() -> None:
    """target_chars == max_chars — законный конфиг, и 1401 символа быть не должно (R2)."""
    cfg = ChunkingConfig(target_chars=1400, min_chars=10, max_chars=1400, overlap_chars=0)
    chunks = chunk_document(_doc([Block("paragraph", "А" * 700), Block("paragraph", "Б" * 700)]), cfg)
    assert all(chunk.n_chars <= cfg.max_chars for chunk in chunks), [c.n_chars for c in chunks]


def test_split_long_text_terminates_on_zero_max_chars() -> None:
    """max_chars=0 должен давать ошибку, а не зависание (R3)."""
    code = textwrap.dedent(f"""
        import sys; sys.path.insert(0, {str(ROOT / "src")!r})
        from ragkb.config import ChunkingConfig
        try:
            ChunkingConfig(target_chars=0, min_chars=0, max_chars=0)
        except ValueError:
            raise SystemExit(0)
        raise SystemExit(1)
    """)
    try:
        result = subprocess.run([sys.executable, "-c", code], timeout=HANG_TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired:
        raise AssertionError(f"ChunkingConfig(max_chars=0) зависает дольше {HANG_TIMEOUT_S} с") from None
    assert result.returncode == 0, "конфиг с нулевыми размерами должен быть отклонён"


def test_clean_text_keeps_numero_sign() -> None:
    """NFKC превращает № в No и цитаты перестают совпадать с источником (R4)."""
    assert "№" in clean_text("Приказ № 5")
    assert clean_text("Приказ № 5") == "Приказ № 5"


def test_cached_answer_is_not_mutated_by_caller() -> None:
    """Очистка passages первого ответа не должна опустошать кэш (R5)."""
    source = WikiSource(ExternalConfig(base_url=LOCAL_API, min_relevance=0.0), session=_OkSession())
    source.search("Что такое OpenVPN?").passages.clear()
    assert source.search("Что такое OpenVPN?").passages, "кэш испорчен через алиасинг"


def test_server_errors_do_not_overrun_the_deadline() -> None:
    """Пауза после 5xx уважает тот же дедлайн, что и после ошибок соединения (R6)."""
    source = WikiSource(ExternalConfig(base_url=LOCAL_API, timeout_s=1.0, retries=2, cache_ttl_s=0),
                        session=_SlowServerError())
    started = time.perf_counter()
    status = source.search("Что такое OpenVPN?")
    elapsed = time.perf_counter() - started
    assert status.status == "unavailable"
    assert elapsed <= 1.2, f"{elapsed:.2f} с при лимите 1.0 с"


def test_http_400_does_not_open_the_breaker() -> None:
    """Ошибка клиента — плохой запрос, а не отказ источника: breaker остаётся закрыт (R7)."""
    source = WikiSource(ExternalConfig(base_url=LOCAL_API, retries=0, breaker_failures=3),
                        session=_BadRequest())
    for number in range(3):
        source.search(f"вопрос {number} OpenVPN")
    assert not source.breaker.is_open(60.0)


def test_search_none_query_returns_status() -> None:
    """Контракт «наружу без исключений»: None даёт статус, а не AttributeError (R8)."""
    source = WikiSource(ExternalConfig(base_url=LOCAL_API), session=_OkSession())
    assert source.search(None).status == "empty"  # type: ignore[arg-type]


def test_shorten_respects_limit_including_spaces() -> None:
    """_shorten забывал про пробелы между предложениями и вылезал за лимит (R9)."""
    limit = 120
    assert len(WikiSource._shorten("Аб. " * 100, limit_chars=limit)) <= limit


def test_validate_accepts_stem_with_dots(tmp_path: Path) -> None:
    """'Приказ от 01.02.2020.docx' даёт законный doc_id, validate не должен его браковать (R11)."""
    from ingest_cli import _checks

    chunks = [{"doc_id": "Приказ от 01.02.2020", "chunk_id": "Приказ от 01.02.2020::c0000",
               "breadcrumb": "x"}]
    report = {"n_documents": 1, "quality": {"junk_ratio_all": 0.0}, "n_files_found": 1,
              "duplicates": [], "load_errors": [], "unsupported_files": []}
    checks = {name: ok for name, ok, _ in _checks(report, chunks)}
    assert checks["doc_id_is_bare_stem"]


class _ApiError:
    """MediaWiki сообщает об ошибке кодом 200 с полем error, как настоящий API."""

    def __init__(self) -> None:
        self.calls = 0

    def get(self, *args: object, **kwargs: object) -> _Resp:
        self.calls += 1
        return _Resp(200, {"error": {"code": "internal_api_error", "info": "boom"}})


def test_mediawiki_error_payload_is_not_cached_as_empty() -> None:
    """Ошибка API не должна превращаться в «пустой ответ», закэшированный на 900 с (R13)."""
    session = _ApiError()
    source = WikiSource(ExternalConfig(base_url=LOCAL_API, retries=0), session=session)
    first = source.search("Что такое OpenVPN?")
    source.search("Что такое OpenVPN?")
    assert first.status == "unavailable", first.status
    assert session.calls == 2, "ошибка закэширована"


def test_tail_is_not_merged_into_another_section_with_the_same_name() -> None:
    """Два раздела «Общие положения» в разных главах остаются раздельными (R12)."""
    cfg = ChunkingConfig(target_chars=300, min_chars=100, max_chars=1400, overlap_chars=0)
    chunks = chunk_document(_doc([
        Block("heading", "Глава 1", 1), Block("heading", "Общие положения", 2),
        Block("paragraph", "Первая глава. " * 25),
        Block("heading", "Глава 2", 1), Block("heading", "Общие положения", 2),
        Block("paragraph", "Вторая глава."),
    ]), cfg)
    owners = [chunk for chunk in chunks if "Вторая глава" in chunk.text]
    assert owners and all("Глава 2" in chunk.breadcrumb for chunk in owners), \
        [(chunk.breadcrumb, chunk.text[:15]) for chunk in chunks]


def test_junk_ratio_does_not_count_table_separator() -> None:
    """Разделитель таблицы — не мусор: иначе корпус с таблицами не пройдёт приёмку."""
    assert junk_ratio("Срок | 30 дней") == 0.0
    row = "Параметр | Значение | Комментарий"
    assert junk_ratio(row) <= 0.05, junk_ratio(row)


def test_external_config_reads_the_env_contract(tmp_path, monkeypatch) -> None:
    """EXTERNAL_* из окружения действительно доходят до адаптера (A1)."""
    from ragkb.external.settings import external_config

    monkeypatch.setenv("EXTERNAL_ENABLED", "false")
    monkeypatch.setenv("EXTERNAL_TIMEOUT_SEC", "3")
    cfg = external_config(tmp_path / "нет_такого.yaml")
    assert cfg.enabled is False and cfg.timeout_s == 3.0


def test_empty_env_var_does_not_kill_the_default(tmp_path, monkeypatch) -> None:
    """EXTERNAL_ENABLED= (пустая) не должна молча выключать источник (A5)."""
    from ragkb.external.settings import external_config

    monkeypatch.setenv("EXTERNAL_ENABLED", "")
    assert external_config(tmp_path / "нет_такого.yaml").enabled is True


def test_cache_is_checked_before_the_breaker() -> None:
    """Готовый ответ в кэше отдаётся, даже если предохранитель открыт (A7)."""
    source = WikiSource(ExternalConfig(base_url=LOCAL_API, min_relevance=0.0, retries=0),
                        session=_OkSession())
    assert source.search("Что такое OpenVPN?").status == "ok"
    source.breaker.record_failure(1)
    assert source.breaker.is_open(60.0)
    assert source.search("Что такое OpenVPN?").status == "ok"


def test_identical_copies_are_deduplicated_before_collision_check(tmp_path) -> None:
    """Две байт-в-байт копии одного файла — дубликат, а не ошибка конфигурации (A2)."""
    import docx

    from ragkb.config import AppConfig, DatasetConfig, IngestConfig
    from ragkb.ingest.pipeline import ingest_dataset

    corpus = tmp_path / "corpus"
    (corpus / "a").mkdir(parents=True)
    (corpus / "b").mkdir(parents=True)
    for folder in ("a", "b"):
        document = docx.Document()
        document.add_paragraph("Одинаковая политика подразделения " * 5)
        document.save(str(corpus / folder / "policy.docx"))
    result = ingest_dataset(AppConfig(dataset=DatasetConfig(name="t", documents_path=corpus),
                                      ingest=IngestConfig(boilerplate_doc_ratio=0.0)),
                            verbose=False)
    assert result.report["n_documents"] == 1
    assert len(result.report["duplicates"]) == 1
    assert result.report["load_errors"] == [], "дубликат — не ошибка загрузки"


def test_manifest_row_that_is_not_an_object_does_not_crash(tmp_path) -> None:
    """Строка манифеста вида [1, 2] попадает в отчёт, а не роняет прогон (A3)."""
    import json

    import docx

    from ragkb.config import AppConfig, DatasetConfig, IngestConfig
    from ragkb.ingest.pipeline import ingest_dataset

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    document = docx.Document()
    document.add_paragraph("Документ с длинным текстом " * 10)
    document.save(str(corpus / "doc.docx"))
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps([[1, 2]]) + "\n" + json.dumps({"id": "doc"}) + "\n", encoding="utf-8")
    result = ingest_dataset(AppConfig(
        dataset=DatasetConfig(name="t", documents_path=corpus, manifest_path=manifest),
        ingest=IngestConfig(boilerplate_doc_ratio=0.0)), verbose=False)
    assert result.report["n_documents"] == 1, "битая строка манифеста уронила документ"
    manifest_errors = [row for row in result.report["load_errors"] if row.get("stage") == "manifest"]
    assert len(manifest_errors) == 1, result.report["load_errors"]
    assert manifest_errors[0]["line"] == 1, "номер строки манифеста потерян"


def test_empty_dataset_section_is_a_config_error(tmp_path) -> None:
    """Пустая секция dataset: даёт понятную ошибку конфига, а не TypeError (A4)."""
    import pytest

    from ragkb.config import load_config

    path = tmp_path / "c.yaml"
    path.write_text("dataset:\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dataset"):
        load_config(path)
