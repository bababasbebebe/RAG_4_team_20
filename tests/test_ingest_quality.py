"""Регрессии на дефектах загрузки, найденных на Dataset A."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from ragkb.chunking import chunk_document
from ragkb.config import AppConfig, ChunkingConfig, DatasetConfig, ExternalConfig, IngestConfig
from ragkb.external.wiki import _BreakerState
from ragkb.ingest.loaders import load_docx
from ragkb.ingest.pipeline import ingest_dataset


@pytest.fixture()
def docx_writer():
    """Пишет .docx из списка абзацев."""
    def write(path, paragraphs):
        import docx

        path.parent.mkdir(parents=True, exist_ok=True)
        document = docx.Document()
        for text in paragraphs:
            document.add_paragraph(text)
        document.save(str(path))
        return path

    return write


def _config(tmp_path, documents, **dataset_overrides) -> AppConfig:
    """Минимальный конфиг, указывающий на временный корпус."""
    overrides = {"formats": ("docx", "txt"), **dataset_overrides}
    return AppConfig(
        dataset=DatasetConfig(name="t", documents_path=documents, manifest_path=None, **overrides),
        ingest=IngestConfig(boilerplate_doc_ratio=0.0, min_document_chars=80),
        chunking=ChunkingConfig(target_chars=900, min_chars=10, max_chars=1400, overlap_chars=0),
    )


def test_docx_page_markers_set_page_and_are_not_indexed(tmp_path, docx_writer):
    """`[страница N]` — разметка страницы, а не предложение документа."""
    _title, blocks = load_docx(docx_writer(tmp_path / "doc.docx", [
        "Приказ об утверждении положения", "[страница 1]", "Первый абзац на первой странице.",
        "[страница 2]", "Второй абзац уже на второй странице.",
    ]))
    assert all("страница" not in block.text for block in blocks)
    assert [block.page for block in blocks] == [None, 1, 2]


def test_chunk_page_is_the_page_of_its_first_block(tmp_path, docx_writer):
    """Фрагмент, переходящий со страницы на страницу, отдаёт страницу своего первого блока."""
    from ragkb.contracts import Document

    path = docx_writer(tmp_path / "doc.docx", [
        "Раздел", "[страница 1]", "А" * 700, "[страница 7]", "Б" * 700, "[страница 8]", "В" * 700,
    ])
    title, blocks = load_docx(path)
    document = Document(doc_id="doc", title=title, text="", path=str(path), blocks=blocks)
    chunks = chunk_document(document, ChunkingConfig(target_chars=900, min_chars=10,
                                                     max_chars=1400, overlap_chars=0))
    pages = [chunk.page for chunk in chunks]
    assert pages[0] == 1 and 7 in pages, pages


def test_table_keeps_its_position_and_page(tmp_path):
    """Таблица между страницами 1 и 9 не должна уезжать в конец и получать стр. 9."""
    import docx

    path = tmp_path / "doc.docx"
    document = docx.Document()
    document.add_paragraph("Текст до таблицы.")
    document.add_paragraph("[страница 9]")
    document.add_paragraph("Текст после таблицы.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Срок", "Значение"
    table.cell(1, 0).text, table.cell(1, 1).text = "Хранение", "30 дней"
    document.save(str(path))

    _title, blocks = load_docx(path)
    kinds = [block.kind for block in blocks]
    assert kinds == ["paragraph", "paragraph", "table"], kinds
    # Таблица стоит после «[страница 9]», значит её страница именно 9.
    assert blocks[-1].page == 9


def test_id_from_relpath_keeps_same_named_files_apart(tmp_path, docx_writer):
    """Два policy.docx в разных папках не должны слипнуться в один документ."""
    corpus = tmp_path / "corpus"
    docx_writer(corpus / "a" / "policy.docx", ["Политика подразделения А"])
    docx_writer(corpus / "b" / "policy.docx", ["Политика подразделения Б"])
    result = ingest_dataset(_config(tmp_path, corpus, id_from="relpath"), verbose=False)
    assert sorted(document.doc_id for document in result.documents) == ["a__policy", "b__policy"]


def test_id_from_relpath_beats_manifest_lookup_by_stem(tmp_path, docx_writer):
    """Манифест по имени файла не должен склеивать два разных policy.docx."""
    corpus = tmp_path / "corpus"
    docx_writer(corpus / "a" / "policy.docx", ["Политика подразделения А"])
    docx_writer(corpus / "b" / "policy.docx", ["Политика подразделения Б"])
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"id": "policy", "title": "Общая политика"}) + "\n",
                        encoding="utf-8")
    cfg = _config(tmp_path, corpus, id_from="relpath")
    cfg.dataset.manifest_path = manifest
    result = ingest_dataset(cfg, verbose=False)
    assert sorted(document.doc_id for document in result.documents) == ["a__policy", "b__policy"]


def test_same_level_collision_is_reported_not_silent(tmp_path, docx_writer):
    """Одинаковые имена без id_from=relpath — это ошибка конфигурации, а не тихая потеря файла."""
    corpus = tmp_path / "corpus"
    docx_writer(corpus / "one" / "policy.docx", ["Первая политика подразделения"])
    docx_writer(corpus / "two" / "policy.docx", ["Вторая политика подразделения"])
    with pytest.raises(RuntimeError, match="doc_id collision"):
        ingest_dataset(_config(tmp_path, corpus), verbose=False)


def test_id_from_stem_is_the_contract_default(tmp_path, docx_writer):
    """Контракт требует имя файла без расширения, и это поведение по умолчанию."""
    corpus = tmp_path / "corpus"
    docx_writer(corpus / "A-HR-001.docx", ["Правило о пропускном режиме " * 10])
    result = ingest_dataset(_config(tmp_path, corpus), verbose=False)
    assert [document.doc_id for document in result.documents] == ["A-HR-001"]


def test_broken_and_stub_documents_are_reported(tmp_path, docx_writer):
    """Битый файл и документ-заглушка попадают в отчёт, но не роняют прогон."""
    corpus = tmp_path / "corpus"
    docx_writer(corpus / "good.docx", ["Рабочий документ с достаточным объёмом текста " * 5])
    (corpus / "stub.txt").write_text("Заголовок", encoding="utf-8")
    (corpus / "broken.docx").write_bytes(b"PK\x03\x04 not really a docx")
    report = ingest_dataset(_config(tmp_path, corpus), verbose=False).report
    assert [row["file"] for row in report["load_errors"]] == ["broken.docx"]
    assert [row["doc_id"] for row in report["short_documents"]] == ["stub"]
    assert report["n_documents"] == 2, "битый файл не должен убирать читаемые"


def test_report_is_json_serialisable(tmp_path, docx_writer):
    """Отчёт пишется на диск, значит обязан пережить json.dumps."""
    corpus = tmp_path / "corpus"
    docx_writer(corpus / "doc.docx", ["Содержательный документ " * 20])
    (corpus / "stub.txt").write_text("x", encoding="utf-8")
    payload = json.dumps(ingest_dataset(_config(tmp_path, corpus), verbose=False).report,
                         ensure_ascii=False)
    assert "short_documents" in payload


def _cache_source(clock, cfg):
    """WikiSource с подменённой сетью: одна релевантная статья."""
    from ragkb.external.wiki import WikiSource

    source = WikiSource(cfg)
    source.article_base_url = "https://example.invalid/wiki"
    source.breaker = _BreakerState()

    def fake_get(params, deadline=None):
        clock["calls"] += 1
        if params.get("list") == "search":
            return {"query": {"search": [{"title": "OpenVPN"}]}}
        return {"query": {"pages": {"1": {"title": "OpenVPN",
                                          "extract": "OpenVPN — свободная реализация VPN."}}}}

    source._get = fake_get
    return source


def test_external_lookup_is_cached_and_not_repeated():
    """Повторный вопрос в пределах TTL не должен идти в сеть."""
    clock = {"calls": 0}
    source = _cache_source(clock, ExternalConfig(enabled=True, cache_ttl_s=900.0,
                                                 min_relevance=0.0, retries=0, timeout_s=1.0))
    first = source.search("Что такое OpenVPN?", k=1)
    second = source.search("Что такое OpenVPN?", k=1)
    assert first.status == second.status == "ok"
    assert clock["calls"] == 2, "один поиск и один запрос текста на первое обращение"
    assert second.detail.startswith("cached")


def test_external_cache_expires():
    """После истечения TTL запрос снова уходит в сеть."""
    clock = {"calls": 0}
    source = _cache_source(clock, ExternalConfig(enabled=True, cache_ttl_s=0.01,
                                                 min_relevance=0.0, retries=0, timeout_s=1.0))
    source.search("Что такое OpenVPN?", k=1)
    time.sleep(0.05)
    source.search("Что такое OpenVPN?", k=1)
    assert clock["calls"] == 4


def test_external_failure_is_never_cached():
    """Сбой нельзя запоминать как постоянный ответ."""
    source = _cache_source({"calls": 0}, ExternalConfig(enabled=True, cache_ttl_s=900.0,
                                                        retries=0, timeout_s=0.1))

    def broken(params, deadline=None):
        raise RuntimeError("network down")

    source._get = broken
    assert source.search("Что такое OpenVPN?", k=1).status == "unavailable"
    assert source.search("Что такое OpenVPN?", k=1).status == "unavailable"
    assert not source._cache, "сбой не должен попадать в кэш"


def test_max_passage_chars_and_max_results_are_honoured():
    """`max_passage_chars` и `max_results` читаются из конфига, а не зашиты константами."""
    source = _cache_source({"calls": 0}, ExternalConfig(enabled=True, cache_ttl_s=0.0,
                                                        min_relevance=0.0, retries=0,
                                                        timeout_s=1.0, max_passage_chars=120,
                                                        max_results=1))
    long_text = "OpenVPN это свободная реализация VPN. " * 40

    def fake_get(params, deadline=None):
        if params.get("list") == "search":
            return {"query": {"search": [{"title": "OpenVPN"}, {"title": "OpenVPN (статья)"}]}}
        return {"query": {"pages": {
            "1": {"title": "OpenVPN", "extract": long_text},
            "2": {"title": "OpenVPN (статья)", "extract": long_text},
        }}}

    source._get = fake_get
    status = source.search("Что такое OpenVPN?", k=5)
    assert status.status == "ok"
    assert len(status.passages) == 1, status.passages
    assert len(status.passages[0].text) <= 160


def test_error_message_names_the_real_reason(tmp_path, docx_writer):
    """Причина в отчёте должна позволять отличить битый файл от пустого."""
    corpus = tmp_path / "corpus"
    corpus.mkdir(parents=True)
    docx_writer(corpus / "good.docx", ["Документ с достаточным объёмом текста " * 10])
    (corpus / "empty.txt").write_text("  \n\n ", encoding="utf-8")
    (corpus / "broken.docx").write_bytes(b"PK\x03\x04 not really a docx")
    report = ingest_dataset(_config(tmp_path, corpus), verbose=False).report
    reasons = {row["file"]: row["error"] for row in report["load_errors"]}
    assert "текста в нём нет" in reasons["empty.txt"]
    assert ".docx" in reasons["broken.docx"] and "поврежд" in reasons["broken.docx"]


def test_unsupported_format_is_reported_not_dropped(tmp_path, docx_writer):
    """Файл незнакомого формата попадает в отчёт, но не считается сбоем чтения."""
    corpus = tmp_path / "corpus"
    docx_writer(corpus / "doc.docx", ["Содержательный документ " * 20])
    (corpus / "table.xlsx").write_bytes(b"PK\x03\x04")
    report = ingest_dataset(_config(tmp_path, corpus), verbose=False).report
    assert [row["file"] for row in report["unsupported_files"]] == ["table.xlsx"]
    assert report["load_errors"] == [], "неподдерживаемый формат — не ошибка чтения"


def test_every_file_is_accounted_for(tmp_path, docx_writer):
    """файлов найдено = документы + дубликаты + ошибки + неподдерживаемые, иначе файл потерян."""
    corpus = tmp_path / "corpus"
    docx_writer(corpus / "a.docx", ["Одинаковый текст про пропускной режим " * 10])
    docx_writer(corpus / "a_copy.docx", ["Одинаковый текст про пропускной режим " * 10])
    (corpus / "broken.docx").write_bytes(b"PK\x03\x04 nope")
    (corpus / "table.xlsx").write_bytes(b"PK\x03\x04")
    report = ingest_dataset(_config(tmp_path, corpus), verbose=False).report
    total = (report["n_documents"] + len(report["duplicates"]) + len(report["load_errors"])
             + len(report["unsupported_files"]))
    assert report["n_files_found"] == 4
    assert total == report["n_files_found"], (total, report["n_files_found"])


def test_artifacts_are_written_once_under_index(tmp_path, docx_writer):
    """Фрагменты пишутся только в index/: две копии одного файла могли разойтись."""
    from ragkb.ingest.pipeline import save_artifacts

    corpus = tmp_path / "corpus"
    docx_writer(corpus / "doc.docx", ["Содержательный документ " * 20])
    result = ingest_dataset(_config(tmp_path, corpus), verbose=False)
    paths = save_artifacts(result, tmp_path / "out")
    assert paths["chunks"].endswith(str(Path("index") / "chunks.jsonl"))
    assert not (tmp_path / "out" / "chunks.jsonl").exists()



def test_page_zero_stamp_is_kept(tmp_path, docx_writer):
    """`[страница 0]` — валидный маркер, `or` не должен его терять."""
    _title, blocks = load_docx(docx_writer(tmp_path / "zero.docx", [
        "Титульный лист", "[страница 0]", "Текст титульной страницы.",
    ]))
    assert blocks[1].page == 0


def test_table_chunks_are_counted_by_block_kind(tmp_path, docx_writer):
    """Документ с одной таблицей даёт ровно один табличный фрагмент, а не ноль."""
    import docx

    corpus = tmp_path / "corpus"
    path = docx_writer(corpus / "doc.docx", ["Раздел о сроках хранения документов."])
    document = docx.Document(str(path))
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Срок", "Значение"
    table.cell(1, 0).text, table.cell(1, 1).text = "Хранение", "30 дней"
    document.save(str(path))

    report = ingest_dataset(_config(tmp_path, corpus), verbose=False).report
    assert report["quality"]["chunks_with_table_row"] == 1, report["chunks"]
    assert report["n_chunks"] == 1


def test_page_stamp_without_brackets_stays_text(tmp_path, docx_writer):
    """Обычная строка «страница 12» — это текст, а не маркер страницы."""
    _title, blocks = load_docx(docx_writer(tmp_path / "doc.docx", [
        "Раздел", "страница 12", "Текст раздела про пропускной режим.",
    ]))
    assert all(block.page is None for block in blocks)
    assert blocks[1].text == "страница 12"


def test_txt_hash_is_not_a_markdown_heading(tmp_path):
    """В .txt символ # — часть текста, заголовок он только в markdown."""
    from ragkb.ingest.loaders import load_text

    plain = tmp_path / "notes.txt"
    plain.write_text("#1 срок хранения документов\nТекст записки.\n", encoding="utf-8")
    _title, blocks = load_text(plain)
    assert blocks[0].kind == "paragraph" and blocks[0].text.startswith("#1")

    markdown = tmp_path / "notes.md"
    markdown.write_text("# Срок хранения документов\nТекст записки.\n", encoding="utf-8")
    _title, blocks = load_text(markdown)
    assert blocks[0].kind == "heading" and blocks[0].text == "Срок хранения документов"
