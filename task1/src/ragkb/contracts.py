"""Структуры данных и контракт файла фрагментов, по которому строится поиск."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

BlockKind = Literal["heading", "paragraph", "table", "toc"]

# Состав полей chunks.jsonl фиксирован: по ним строятся индекс, цитаты и ссылки.
CHUNK_FIELDS: tuple[str, ...] = (
    "chunk_id", "doc_id", "title", "topic", "section",
    "page", "order", "n_chars", "breadcrumb", "text",
)
_FIELD_TYPES: dict[str, type | tuple[type, ...]] = {
    "chunk_id": str, "doc_id": str, "title": str, "topic": str, "section": str,
    "page": (int, type(None)), "order": int, "n_chars": int, "breadcrumb": str, "text": str,
}


@dataclass(slots=True)
class Block:
    """Один структурный элемент документа (заголовок, абзац, строка таблицы)."""

    kind: BlockKind
    text: str
    level: int = 0
    page: int | None = None


@dataclass(slots=True)
class Document:
    """Загруженный и нормализованный документ."""

    doc_id: str
    title: str
    text: str
    path: str
    topic: str = ""
    source_format: str = ""
    ocr: bool = False
    sha256: str = ""
    blocks: list[Block] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Краткая строка для documents.jsonl (без блоков)."""
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "topic": self.topic,
            "path": self.path,
            "source_format": self.source_format,
            "ocr": self.ocr,
            "sha256": self.sha256,
            "n_chars": len(self.text),
            "n_blocks": len(self.blocks),
        }


@dataclass(slots=True)
class Chunk:
    """Фрагмент документа — единица поиска, цитаты и ссылки на источник."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    topic: str = ""
    # Страница первого блока фрагмента: фрагмент может занимать несколько страниц.
    page: int | None = None
    order: int = 0
    n_chars: int = 0
    breadcrumb: str = ""
    # Признак «во фрагмент попала строка таблицы»: нужен отчёту, в chunks.jsonl не идёт.
    has_table: bool = False
    # Номер раздела в документе: им проверяется склейка хвостов, в chunks.jsonl не идёт.
    section_index: int = 0

    def to_dict(self) -> dict:
        """Формат chunks.jsonl: ровно CHUNK_FIELDS, ни полем больше."""
        return {name: getattr(self, name) for name in CHUNK_FIELDS}


def check_chunks(rows: list[dict[str, Any]]) -> list[tuple[str, bool, str]]:
    """Проверяет файл фрагментов на соответствие контракту, без знания о корпусе."""
    def problem(predicate: Any, limit: int = 3) -> str:
        """Первые несколько нарушителей в читаемом виде."""
        bad = [str(index) for index, row in enumerate(rows) if not predicate(row)]
        return ", ".join(bad[:limit]) + (" ..." if len(bad) > limit else "")

    missing = problem(lambda row: set(row) == set(CHUNK_FIELDS))
    wrong_type = problem(lambda row: all(isinstance(row.get(name), _FIELD_TYPES[name])
                                        for name in CHUNK_FIELDS))
    ids = [row.get("chunk_id") for row in rows]
    page_bad = problem(lambda row: row.get("page") is None or
                       (isinstance(row.get("page"), int) and row["page"] >= 0))
    ordered = True
    for doc_id in {row.get("doc_id") for row in rows}:
        orders = [row.get("order") for row in rows if row.get("doc_id") == doc_id]
        # Строка без order или с order не того типа - нарушение, а не TypeError в sorted.
        if (any(type(order) is not int for order in orders)
                or orders != sorted(orders) or len(set(orders)) != len(orders)):
            ordered = False
    return [
        ("chunks_present", bool(rows), f"{len(rows)} фрагментов"),
        ("fields_exactly", not missing,
         f"состав полей = {len(CHUNK_FIELDS)}" if not missing else f"нарушено в строках {missing}"),
        ("field_types", not wrong_type,
         "типы совпадают" if not wrong_type else f"не тот тип в строках {wrong_type}"),
        ("chunk_id_unique", len(set(ids)) == len(ids), f"{len(set(ids))} уникальных из {len(ids)}"),
        ("n_chars_matches_text",
         problem(lambda row: row.get("n_chars") == len(str(row.get("text", "")))) == "",
         "n_chars = длина текста"),
        ("text_not_empty", problem(lambda row: bool(str(row.get("text", "")).strip())) == "",
         "пустых фрагментов нет"),
        ("page_is_int_or_null", not page_bad,
         "page — целое или null" if not page_bad else f"не то в строках {page_bad}"),
        ("order_is_monotonic", ordered, "order растёт внутри документа"),
    ]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    """Записывает строки в JSON Lines (UTF-8, без экранирования кириллицы)."""
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    """Читает JSON Lines в список словарей и падает с номером строки при ошибке."""
    rows: list[dict] = []
    # utf-8-sig: манифест, сохранённый Блокнотом, начинается с BOM.
    with open(path, encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows
