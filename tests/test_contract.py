"""Контракт передачи: файл фрагментов и просмотр корпуса без ранжирования."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import docx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ragkb.config import AppConfig, DatasetConfig, IngestConfig  # noqa: E402
from ragkb.contracts import CHUNK_FIELDS, check_chunks, read_jsonl  # noqa: E402
from ragkb.ingest.pipeline import ingest_dataset, save_artifacts  # noqa: E402


def _write_docx(path: Path, paragraphs: list[str]) -> Path:
    """Минимальный .docx с заданными абзацами."""
    path.parent.mkdir(parents=True, exist_ok=True)
    document = docx.Document()
    for text in paragraphs:
        document.add_paragraph(text)
    document.save(str(path))
    return path


def _corpus(tmp_path: Path) -> Path:
    """Корпус из двух документов, пригодный для проверки контракта."""
    corpus = tmp_path / "documents"
    _write_docx(corpus / "policy.docx",
                ["[страница 1]", "Политика парольной защиты",
                 "Пароль должен содержать не менее 12 символов.",
                 "Смена пароля выполняется не реже одного раза в 90 дней."])
    _write_docx(corpus / "nested" / "pass.docx",
                ["[страница 1]", "Пропускной режим",
                 "Пропуск оформляется за два рабочих дня до визита."])
    return corpus


def _build(corpus: Path, out: Path) -> list[dict]:
    """Собирает корпус и возвращает строки файла фрагментов."""
    result = ingest_dataset(AppConfig(dataset=DatasetConfig(name="t", documents_path=corpus),
                                      ingest=IngestConfig(boilerplate_doc_ratio=0.0)),
                            verbose=False)
    save_artifacts(result, out)
    return read_jsonl(out / "index" / "chunks.jsonl")


def test_chunks_file_has_exactly_the_declared_fields(tmp_path: Path) -> None:
    """Состав полей фиксирован: лишнее поле — уже другая версия контракта."""
    rows = _build(_corpus(tmp_path), tmp_path / "out")
    assert rows, "фрагменты не собраны"
    assert all(tuple(row) == CHUNK_FIELDS for row in rows), [tuple(row) for row in rows[:3]]


def test_check_chunks_passes_on_a_real_corpus(tmp_path: Path) -> None:
    """На настоящем корпусе все проверки контракта проходят."""
    rows = _build(_corpus(tmp_path), tmp_path / "out")
    failed = [name for name, passed, _ in check_chunks(rows) if not passed]
    assert failed == [], failed


def test_check_chunks_catches_extra_field(tmp_path: Path) -> None:
    """Лишнее поле ловится, а не прощается."""
    rows = _build(_corpus(tmp_path), tmp_path / "out")
    rows[0]["debug"] = "x"
    checks = {name: passed for name, passed, _ in check_chunks(rows)}
    assert checks["fields_exactly"] is False


def test_check_chunks_catches_broken_n_chars(tmp_path: Path) -> None:
    """n_chars должен совпадать с длиной текста: иначе поиск считает не то."""
    rows = _build(_corpus(tmp_path), tmp_path / "out")
    rows[0]["n_chars"] = 999999
    checks = {name: passed for name, passed, _ in check_chunks(rows)}
    assert checks["n_chars_matches_text"] is False


def test_check_chunks_catches_duplicate_chunk_id(tmp_path: Path) -> None:
    """Повтор chunk_id означает, что два фрагмента неразличимы для ссылки."""
    rows = _build(_corpus(tmp_path), tmp_path / "out")
    rows[1]["chunk_id"] = rows[0]["chunk_id"]
    checks = {name: passed for name, passed, _ in check_chunks(rows)}
    assert checks["chunk_id_unique"] is False


def test_page_marker_becomes_int_not_text(tmp_path: Path) -> None:
    """Маркер страницы задаёт поле page, а в текст не попадает."""
    rows = _build(_corpus(tmp_path), tmp_path / "out")
    assert all("страница 1" not in row["text"].lower() for row in rows)
    assert [row["page"] for row in rows] == [1, 1]


def _inspect(*args: str, out: Path) -> subprocess.CompletedProcess:
    """Запускает просмотр корпуса как отдельный процесс, как это делает батник."""
    env = dict(__import__("os").environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
    # Потомок пишет в utf-8: читаем так же, иначе кириллица ломается на cp1251-локали.
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "inspect_cli.py"), *args,
                           "--out", str(out)], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env, timeout=120, check=False)


def test_inspect_lists_documents_without_ranking(tmp_path: Path) -> None:
    """Просмотр показывает документы корпуса: это вход для любого вопроса."""
    out = tmp_path / "out"
    _build(_corpus(tmp_path), out)
    result = _inspect("docs", out=out)
    assert result.returncode == 0, result.stderr
    assert "policy" in result.stdout and "pass" in result.stdout


def test_inspect_find_is_a_scan_not_a_search(tmp_path: Path) -> None:
    """Подстрока ищется по файлу: нет весов, нет ранжирования, порядок — файловый."""
    out = tmp_path / "out"
    _build(_corpus(tmp_path), out)
    found = _inspect("find", "пароль", out=out)
    assert found.returncode == 0, found.stderr
    assert "policy" in found.stdout
    missing = _inspect("find", "квантовая хромодинамика", out=out)
    assert missing.returncode == 1


def test_inspect_show_and_chunk(tmp_path: Path) -> None:
    """Фрагменты документа по порядку и полный текст одного фрагмента."""
    out = tmp_path / "out"
    rows = _build(_corpus(tmp_path), out)
    own = next(row for row in rows if row["doc_id"] == "policy")
    doc = _inspect("show", "policy", out=out)
    assert doc.returncode == 0 and own["chunk_id"] in doc.stdout
    chunk = _inspect("chunk", own["chunk_id"], out=out)
    assert chunk.returncode == 0 and own["text"][:40] in chunk.stdout


def test_inspect_check_reports_the_same_as_the_library(tmp_path: Path) -> None:
    """CLI-проверка контракта совпадает с результатом библиотеки."""
    out = tmp_path / "out"
    _build(_corpus(tmp_path), out)
    result = _inspect("check", out=out)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout


def test_inspect_rejects_bad_limit(tmp_path: Path) -> None:
    """Неверный ввод — код 2, как обещает докстринг."""
    out = tmp_path / "out"
    _build(_corpus(tmp_path), out)
    assert _inspect("docs", "--limit", "0", out=out).returncode == 2


def test_inspect_hints_how_to_build_a_missing_corpus(tmp_path: Path) -> None:
    """Нет индекса — код 1 и подсказка с командой сборки, а не трейсбек."""
    result = _inspect("stats", out=tmp_path / "empty")
    assert result.returncode == 1
    assert "ingest_cli.py build" in result.stdout + result.stderr
