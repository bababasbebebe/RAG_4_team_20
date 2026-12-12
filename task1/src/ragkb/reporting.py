"""Конфиг по папке, баланс файлов и отчёт о качестве — общее для CLI и демонстрации."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

# Пороги приёмки - доли.
MAX_JUNK_RATIO = 0.05
MAX_NO_BREADCRUMB_SHARE = 0.25
# Расширения загрузчиков: по ним проверяется, что doc_id - имя файла без расширения.
LOADER_SUFFIXES = (".docx", ".txt", ".md", ".markdown")


def default_corpus() -> Path:
    """Корпус по умолчанию: DATA_DIR из контракта или папка Dataset_A рядом с проектом."""
    if os.environ.get("DATA_DIR"):
        return Path(os.environ["DATA_DIR"])
    for relative in ("Dataset_A/documents", "../Dataset_A/documents",
                     "../rag_system/Dataset_A/documents"):
        if (REPO_ROOT / relative).is_dir():
            return REPO_ROOT / relative
    raise SystemExit(f"корпус не найден: укажите --data-dir или положите Dataset_A в {REPO_ROOT}")


def default_manifest(data_dir: Path) -> Path | None:
    """manifest.jsonl рядом с корпусом или на уровень выше, если он вообще есть."""
    for candidate in (data_dir / "manifest.jsonl", data_dir.parent / "manifest.jsonl"):
        if candidate.is_file():
            return candidate
    return None


def build_config(data_dir: Path, manifest: Path | None, chunk_chars: tuple[int, int, int],
                 overlap: int, keep_boilerplate: bool,
                 formats: tuple[str, ...] = ("docx",), snap_sentences: bool = True) -> Any:
    """Собирает конфиг под конкретную папку, не читая YAML проекта."""
    from ragkb.config import AppConfig, ChunkingConfig, DatasetConfig, IngestConfig

    if not data_dir.is_dir():
        raise FileNotFoundError(f"папка с документами не найдена: {data_dir.resolve()}")
    target, minimum, maximum = chunk_chars
    return AppConfig(
        dataset=DatasetConfig(
            name=data_dir.parent.name or data_dir.name,
            documents_path=data_dir.resolve(),
            manifest_path=manifest.resolve() if manifest else default_manifest(data_dir),
            formats=formats,
        ),
        # 0 отключает выброс шаблонных фраз: в корпусе из одного файла шаблоном окажется всё.
        ingest=IngestConfig(boilerplate_doc_ratio=0.0 if keep_boilerplate else 0.8),
        chunking=ChunkingConfig(target_chars=target, min_chars=minimum, max_chars=maximum,
                                overlap_chars=overlap, snap_sentences=snap_sentences),
    )


def accounting(report: dict[str, Any]) -> dict[str, int]:
    """Сколько файлов нашлось и как они разошлись по документам, дубликатам и ошибкам."""
    documents = int(report.get("n_documents", 0))
    duplicates = len(report.get("duplicates") or [])
    # Строка манифеста - не файл корпуса: в баланс файлов она не входит.
    errors = sum(1 for row in report.get("load_errors") or [] if row.get("stage") != "manifest")
    unsupported = len(report.get("unsupported_files") or [])
    found = int(report.get("n_files_found", documents + duplicates + errors + unsupported))
    return {"found": found, "documents": documents, "duplicates": duplicates,
            "errors": errors, "unsupported": unsupported,
            "lost": found - documents - duplicates - errors - unsupported}


def summary(report: dict[str, Any]) -> dict[str, Any]:
    """Числа, на которые оператор смотрит в первую очередь."""
    quality = report["quality"]
    files = accounting(report)
    return {
        "files_found": files["found"],
        "documents": report["n_documents"],
        "chunks": report["n_chunks"],
        "chars": report["n_chars_total"],
        "chunk_chars": report["chunk_chars"],
        "load_errors": len(report["load_errors"]),
        "unsupported_files": len(report.get("unsupported_files") or []),
        "empty_documents": len(report["empty_documents"]),
        "short_documents": len(report["short_documents"]),
        "duplicates": len(report["duplicates"]),
        "near_duplicates": len(report["near_duplicates"]),
        "files_lost": files["lost"],
        "junk_ratio_all": quality["junk_ratio_all"],
        "chunks_without_breadcrumb": quality["chunks_without_breadcrumb"],
        "no_breadcrumb_share": round(quality["chunks_without_breadcrumb"] / max(1, report["n_chunks"]), 4),
        "chunks_with_page": quality["chunks_with_page"],
        "distinct_pages": quality["distinct_pages"],
        "elapsed_s": report["elapsed_s"],
    }


def checks(report: dict[str, Any], chunks: list[dict[str, Any]]) -> list[tuple[str, bool, str]]:
    """Проверки отчёта, не зависящие от конкретного корпуса."""
    doc_ids = sorted({str(chunk.get("doc_id", "")) for chunk in chunks})
    # Точка в имени законна («Приказ от 01.02.2020»): проверяем только расширение загрузчика.
    bad_ids = [doc_id for doc_id in doc_ids
               if not doc_id or "/" in doc_id or "\\" in doc_id
               or doc_id.lower().endswith(LOADER_SUFFIXES)]
    chunk_ids = [str(chunk.get("chunk_id", "")) for chunk in chunks]
    no_breadcrumb = sum(1 for chunk in chunks if not chunk.get("breadcrumb"))
    junk = float(report["quality"]["junk_ratio_all"])
    files = accounting(report)
    return [
        ("documents_loaded", report.get("n_documents", 0) >= 1, f"{report.get('n_documents', 0)} документов"),
        ("chunks_produced", len(chunks) >= 1, f"{len(chunks)} фрагментов"),
        ("doc_id_is_bare_stem", not bad_ids,
         "контракт требует имя файла без расширения" if bad_ids else "все id — имена файлов"),
        ("chunk_id_is_unique", len(set(chunk_ids)) == len(chunk_ids),
         f"{len(set(chunk_ids))} уникальных из {len(chunk_ids)}"),
        ("junk_ratio_within_limit", junk <= MAX_JUNK_RATIO, f"{junk} <= {MAX_JUNK_RATIO}"),
        ("breadcrumb_coverage", no_breadcrumb / max(1, len(chunks)) <= MAX_NO_BREADCRUMB_SHARE,
         f"{no_breadcrumb / max(1, len(chunks)):.1%} без заголовочного пути"),
        # Ни один файл не должен исчезнуть молча: учтены документы, дубликаты, сбои и форматы.
        ("files_are_accounted", files["lost"] == 0,
         f"найдено {files['found']} = документов {files['documents']} + дубликатов "
         f"{files['duplicates']} + ошибок {files['errors']} + неподдерживаемых {files['unsupported']}"),
    ]


def report_markdown(report: dict[str, Any], numbers: dict[str, Any]) -> str:
    """Тот же отчёт, но одной страницей для человека."""
    def listing(rows: list[str]) -> str:
        """Перечисление через запятую или прочерк, если перечислять нечего."""
        return ", ".join(rows) or "—"

    # Списки в отчёте разделены: неподдерживаемый формат не считается сбоем чтения.
    broken = list(report["load_errors"])
    rows = [
        "| файлов найдено | %s | поддерживаемых %s |" % (
            numbers["files_found"], numbers["files_found"] - numbers["unsupported_files"]),
        "| неподдерживаемый формат | %s | %s |" % (
            numbers["unsupported_files"],
            listing(["`%s`" % row["file"] for row in report.get("unsupported_files") or []])),
        "| нечитаемых файлов | %s | %s |" % (
            len(broken),
            listing(["`%s` — %s" % (row["file"], row.get("reason") or row["error"])
                     for row in broken])),
        "| документов без текста | %s | %s |" % (
            len(report["empty_documents"]), listing(["`%s`" % doc for doc in report["empty_documents"]])),
        "| подозрительно коротких | %s | %s |" % (
            len(report["short_documents"]),
            listing(["`%s` (%d симв.)" % (row["doc_id"], row["n_chars"])
                     for row in report["short_documents"]])),
        "| точных дубликатов | %s | %s |" % (
            numbers["duplicates"],
            listing(["`%s` = `%s`" % (row["doc_id"], row["duplicate_of"])
                     for row in report["duplicates"]])),
        "| почти дубликатов | %s | %s |" % (
            numbers["near_duplicates"],
            listing(["`%s` ~ `%s` (%s)" % (row["doc_a"], row["doc_b"], row["jaccard"])
                     for row in report["near_duplicates"][:10]])),
    ]
    topics = ["| %s | %d |" % (topic or "unknown", count)
              for topic, count in sorted(report["topics"].items(), key=lambda item: -item[1])]
    return "\n".join([
        "# Отчёт о загрузке — %s" % report["dataset"],
        "",
        "Корпус: `%s`  " % report["documents_path"],
        "Манифест использован: %s" % ("да" if report["manifest_used"] else "нет (doc_id из имени файла)"),
        "",
        "## Объём",
        "",
        "| файлов найдено | %s |" % numbers["files_found"],
        "| документов | %s |" % numbers["documents"],
        "| фрагментов | %s |" % numbers["chunks"],
        "| символов | %s |" % numbers["chars"],
        "| размер фрагмента (сред./мин/макс) | %s / %s / %s |" % (
            numbers["chunk_chars"]["mean"], numbers["chunk_chars"]["min"],
            numbers["chunk_chars"]["max"]),
        "| время сборки | %s с |" % numbers["elapsed_s"],
        "",
        "## Найденные проблемы",
        "",
        *rows,
        "| фрагментов без заголовочного пути | %s | %.1f%% от всех |" % (
            numbers["chunks_without_breadcrumb"], numbers["no_breadcrumb_share"] * 100),
        "| мусорных символов (в среднем) | %s | в OCR-фрагментах: %s |" % (
            numbers["junk_ratio_all"], report["quality"]["junk_ratio_ocr"]),
        "",
        "## Страницы",
        "",
        "%s фрагментов знают номер страницы, различных страниц: %s. "
        "Без маркеров `[страница N]` номера страниц взять неоткуда — это не ошибка."
        % (numbers["chunks_with_page"], numbers["distinct_pages"]),
        "",
        "## Темы",
        "",
        "| тема | документов |",
        "|---|---|",
        *topics,
        "",
        "## Шаблонные фразы",
        "",
        "Найдено %d предложений, повторяющихся в ≥80%% документов. %s" % (
            report["boilerplate_sentences"],
            "Они удалены до чанкинга." if report["boilerplate_sentences"] else "Удалять было нечего."),
        "",
    ])


def synthetic_corpus(root: Path) -> list[str]:
    """Пишет маленький Dataset B с битыми файлами и возвращает ожидаемые doc_id."""
    import docx

    def write(relative: str, paragraphs: list[str]) -> None:
        """Пишет .docx из абзацев, создавая вложенные папки."""
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        document = docx.Document()
        for text in paragraphs:
            document.add_paragraph(text)
        document.save(str(path))

    write("Правила пропускного режима.docx",
          ["[страница 1]", "Правила пропускного режима",
           "Пропуск на территорию оформляется за 2 рабочих дня до визита.",
           "Временный пропуск выдаётся на срок не более 30 календарных дней."])
    write("nested/Реестр контрагентов.docx",
          ["[страница 1]", "Реестр контрагентов",
           "Проверка контрагента занимает не более 7 рабочих дней."])
    write("nested/deeper/Памятка по госзакупкам.docx",
          ["[страница 1]", "Памятка по госзакупкам",
           "Закупка малого объёма проводится до 600 тысяч рублей."])
    (root / "notes.txt").write_text("Служебная записка\nДоступ к системе выдаётся по заявке.\n",
                                    encoding="utf-8")
    # Намеренно битые входные файлы: должны попасть в отчёт и не уронить прогон.
    (root / "broken.docx").write_bytes(b"PK\x03\x04 this is not a docx archive")
    (root / "empty.txt").write_text("   \n\n  ", encoding="utf-8")
    (root / "scan.xlsx").write_bytes(b"PK\x03\x04 xlsx is not supported")
    return ["Правила пропускного режима", "Реестр контрагентов", "Памятка по госзакупкам", "notes"]
