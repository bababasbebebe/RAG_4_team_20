"""Регрессии по аудиту: каждый тест падает на коде до правки и закрепляет контракт."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import docx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ragkb.chunking import _split_long_text
from ragkb.config import (AppConfig, ChunkingConfig, DatasetConfig,
                          ExternalConfig, IngestConfig)
from ragkb.external.query import entities
from ragkb.external.wiki import WikiSource
from ragkb.ingest.loaders import load_docx
from ragkb.ingest.pipeline import ingest_dataset
from ragkb.normalize import clean_text, find_boilerplate

LOCAL_API = "http://localhost/w/api.php"
HOSTILE_LEN = 20_000
LINEAR_BUDGET_S = 0.5


def _write_docx(path: Path, paragraphs: list[str]) -> Path:
    """Минимальный .docx с заданными абзацами."""
    path.parent.mkdir(parents=True, exist_ok=True)
    document = docx.Document()
    for text in paragraphs:
        document.add_paragraph(text)
    document.save(str(path))
    return path


def _ingest(corpus: Path, manifest: Path | None = None, **dataset: object) -> dict:
    """Прогон пайплайна без чистки шаблонов: отчёт нужен в чистом виде."""
    cfg = AppConfig(dataset=DatasetConfig(name="t", documents_path=corpus, manifest_path=manifest,
                                          **dataset),
                    ingest=IngestConfig(boilerplate_doc_ratio=0.0))
    return ingest_dataset(cfg, verbose=False).report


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


# манифест


def test_manifest_with_utf8_bom_is_read(tmp_path: Path) -> None:
    """Манифест из Блокнота начинается с BOM и не должен ронять build."""
    _write_docx(tmp_path / "c" / "doc.docx", ["Документ с длинным текстом " * 10])
    manifest = tmp_path / "m.jsonl"
    manifest.write_bytes(b"\xef\xbb\xbf" + json.dumps({"id": "doc", "topic": "T"}).encode() + b"\n")
    assert _ingest(tmp_path / "c", manifest)["topics"] == {"T": 1}


def test_manifest_invalid_json_line_goes_to_report(tmp_path: Path) -> None:
    """Битая строка манифеста — строка отчёта, а не падение прогона."""
    _write_docx(tmp_path / "c" / "doc.docx", ["Документ с длинным текстом " * 10])
    manifest = tmp_path / "m.jsonl"
    manifest.write_text('{"id": "doc"}\n{broken\n', encoding="utf-8")
    report = _ingest(tmp_path / "c", manifest)
    assert report["n_documents"] == 1
    rows = [row for row in report["load_errors"] if row.get("stage") == "manifest"]
    assert [row["line"] for row in rows] == [2]


def test_manifest_error_does_not_break_file_accounting(tmp_path: Path) -> None:
    """Строка манифеста — не файл: баланс файлов не уходит в минус."""
    from ragkb.reporting import accounting

    _write_docx(tmp_path / "c" / "doc.docx", ["Документ с длинным текстом " * 10])
    manifest = tmp_path / "m.jsonl"
    manifest.write_text('[1, 2]\n{"id": "doc"}\n', encoding="utf-8")
    assert accounting(_ingest(tmp_path / "c", manifest))["lost"] == 0


def test_configured_format_without_loader_is_unsupported(tmp_path: Path) -> None:
    """Формат из formats без загрузчика — «не поддерживается», а не «битый файл»."""
    _write_docx(tmp_path / "c" / "a.docx", ["Текст " * 30])
    (tmp_path / "c" / "scan.pdf").write_bytes(b"%PDF-1.4")
    report = _ingest(tmp_path / "c", formats=("docx", "pdf"))
    assert [row["file"] for row in report["unsupported_files"]] == ["scan.pdf"]
    assert report["load_errors"] == []


# загрузчик


def test_merged_table_cell_is_not_repeated(tmp_path: Path) -> None:
    """Объединённая на три колонки шапка встречается в тексте один раз."""
    path = tmp_path / "merged.docx"
    document = docx.Document()
    table = document.add_table(rows=2, cols=3)
    table.cell(0, 0).merge(table.cell(0, 2)).text = "Срок хранения документов"
    for col, text in enumerate(("Приказ", "5 лет", "ст. 12")):
        table.cell(1, col).text = text
    document.save(str(path))
    assert load_docx(path)[1][0].text.count("Срок хранения документов") == 1


def test_paragraph_inside_content_control_is_loaded(tmp_path: Path) -> None:
    """Текст внутри w:sdt (элемент управления содержимым) виден в Word и должен попасть в индекс."""
    from docx.oxml import OxmlElement

    path = tmp_path / "sdt.docx"
    document = docx.Document()
    document.add_paragraph("Видимый абзац до контрола.")
    inner = document.add_paragraph("Срок действия пропуска 30 дней.")
    sdt, content = OxmlElement("w:sdt"), OxmlElement("w:sdtContent")
    inner._p.getparent().remove(inner._p)
    content.append(inner._p)
    sdt.append(content)
    document.element.body.insert(1, sdt)
    document.save(str(path))
    assert any("Срок действия" in block.text for block in load_docx(path)[1])


# нормализация


def test_clean_text_composes_letters_even_when_numero_present() -> None:
    """Рядом с «№» разложенная «й» должна собираться в один символ."""
    assert clean_text("Приказ № 5 о мои\u0306ке") == "Приказ № 5 о мойке"


def test_clean_text_keeps_numero_sign() -> None:
    """«№» не превращается в «No»: иначе цитата расходится с документом."""
    assert clean_text("Приказ № 5") == "Приказ № 5"


def test_boilerplate_uses_ceil_and_needs_enough_documents() -> None:
    """2 из 3 документов при doc_ratio=0.8 — не шаблон; на двух документах правило не работает."""
    texts = ["Срок хранения составляет три года. Уникальный текст один.",
             "Срок хранения составляет три года. Уникальный текст два.",
             "Совсем другой документ про пропуска."]
    assert find_boilerplate(texts, doc_ratio=0.8) == set()
    assert find_boilerplate(texts[:2], doc_ratio=0.8) == set()


# чанкинг и размеры


def test_overlap_close_to_max_chars_is_rejected_or_bounded() -> None:
    """Перекрытие больше половины фрагмента отклоняется конфигом, а не урезается молча."""
    with pytest.raises(ValueError, match="overlap_chars"):
        ChunkingConfig(target_chars=100, min_chars=10, max_chars=100, overlap_chars=60)
    cfg = ChunkingConfig(target_chars=100, min_chars=10, max_chars=100, overlap_chars=40)
    text = " ".join(f"Предложение номер {i} содержит ровно столько слов." for i in range(12))
    assert max(len(piece) for piece in _split_long_text(text, cfg)) <= cfg.max_chars


def test_invalid_chunking_sizes_are_rejected() -> None:
    """Бессмысленные размеры — ValueError, а не зависание."""
    for kwargs in ({"max_chars": 0}, {"target_chars": 0}, {"overlap_chars": -1},
                   {"min_chars": 5000}):
        with pytest.raises(ValueError):
            ChunkingConfig(**kwargs)  # type: ignore[arg-type]


# внешний источник


def test_cache_max_entries_zero_does_not_turn_success_into_unavailable() -> None:
    """cache_max_entries=0 выключает кэш, а не превращает удачный ответ в сбой."""
    source = WikiSource(ExternalConfig(base_url=LOCAL_API, cache_max_entries=0), session=_OkSession())
    status = source.search("Что такое OpenVPN?")
    assert status.status == "ok", status.detail
    assert source.breaker.failures == 0


def test_external_config_rejects_unusable_policy() -> None:
    """timeout_s=0 делает источник всегда недоступным, отрицательные retries бессмысленны."""
    for kwargs in ({"timeout_s": 0}, {"timeout_s": -5}, {"retries": -1},
                   {"breaker_failures": 0}, {"min_relevance": 2.0}):
        with pytest.raises(ValueError):
            ExternalConfig(**kwargs)  # type: ignore[arg-type]


def test_cli_external_respects_env_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """EXTERNAL_TIMEOUT_SEC — контракт; дефолт флага --timeout не должен его перекрывать."""
    import ingest_cli
    import ragkb.external.wiki as wiki

    captured: dict[str, ExternalConfig] = {}

    class _Spy:
        def __init__(self, cfg: ExternalConfig, session: object = None) -> None:
            captured["cfg"] = cfg

        def search(self, query: str, k: int = 2) -> object:
            from ragkb.external.base import ExternalStatus
            return ExternalStatus(status="disabled")

    monkeypatch.setattr(wiki, "WikiSource", _Spy)
    monkeypatch.setenv("EXTERNAL_TIMEOUT_SEC", "1.5")
    with contextlib.redirect_stdout(io.StringIO()):
        ingest_cli.main(["external", "Что такое OpenVPN?"])
    assert captured["cfg"].timeout_s == 1.5


def test_entities_is_linear_on_long_input() -> None:
    """20 тысяч символов одного слова: квадратичная регулярка даёт секунды."""
    started = time.perf_counter()
    entities("а" * HOSTILE_LEN)
    assert time.perf_counter() - started < LINEAR_BUDGET_S


# скрипты


def test_demo_runs_without_pythonpath() -> None:
    """scripts/demo.py импортирует ragkb до sys.path, если импорт стоит выше вставки путей."""
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "demo.py"), "--help"],
                            capture_output=True, text=True, env=env, timeout=60, check=False)
    assert result.returncode == 0, result.stderr.strip().splitlines()[-1:]


def test_ingest_cli_exits_2_without_traceback_on_bad_sizes(tmp_path: Path) -> None:
    """Неверные размеры: код 2 из докстринга, без трейсбека."""
    (tmp_path / "docs").mkdir()
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "ingest_cli.py"), "build",
                             "--data-dir", str(tmp_path / "docs"), "--max-chars", "0",
                             "--out", str(tmp_path / "o")],
                            capture_output=True, text=True, timeout=120, check=False,
                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert result.returncode == 2 and "Traceback" not in result.stderr, (result.returncode,
                                                                        result.stderr[-300:])
