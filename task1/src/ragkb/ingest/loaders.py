# src/ragkb/ingest/loaders.py
"""Загрузчики форматов: docx — основной, txt/md — для тестового корпуса."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Iterator

from ragkb.contracts import Block, Document
from ragkb.normalize import clean_text, is_dot_leader, is_page_stamp, one_line, page_of_stamp


def sha256_of(path: Path) -> str:
    """Контрольная сумма файла, по ней ловятся точные дубликаты."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for piece in iter(lambda: handle.read(1 << 20), b""):
            digest.update(piece)
    return digest.hexdigest()


def _table_block(table: object, page: int | None) -> Block | None:
    """Строки таблицы как текст через `|`; пустая таблица не нужна вообще."""
    rows: list[str] = []
    for row in table.rows:
        # Объединённая ячейка возвращается для каждой колонки, которую занимает.
        cells: list[str] = []
        previous = None
        for cell in row.cells:
            if cell._tc is previous:
                continue
            previous = cell._tc
            cells.append(one_line(cell.text))
        if any(cells):
            rows.append(" | ".join(cells))
    return Block(kind="table", text="\n".join(rows), page=page) if rows else None


def _body_items(container: object) -> Iterator[object]:
    """Дочерние элементы тела; содержимое контролов w:sdt раскрывается на месте."""
    for child in container.iterchildren():
        if child.tag.endswith("}sdt"):
            for content in child.iterchildren():
                if content.tag.endswith("}sdtContent"):
                    yield from _body_items(content)
            continue
        yield child


def load_docx(path: Path) -> tuple[str, list[Block]]:
    """Читает .docx в блоки в порядке тела; маркер '[страница N]' задаёт страницу."""
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        document = docx.Document(str(path))
    except Exception as exc:  # noqa: BLE001 — любая причина означает один и тот же вывод
        raise ValueError(f"файл повреждён или это не .docx ({type(exc).__name__})") from exc

    blocks: list[Block] = []
    page: int | None = None
    # Таблицы раньше уезжали в конец документа и получали страницу последнего маркера.
    for child in _body_items(document.element.body):
        if child.tag.endswith("}tbl"):
            block = _table_block(Table(child, document), page)
            if block is not None:
                blocks.append(block)
            continue
        if not child.tag.endswith("}p"):
            continue
        paragraph = Paragraph(child, document)
        text = clean_text(paragraph.text)
        if not text:
            continue
        if is_page_stamp(text):
            # `or` потерял бы страницу 0: проверяем именно None.
            stamp = page_of_stamp(text)
            page = stamp if stamp is not None else page
            continue
        style = getattr(getattr(paragraph, "style", None), "name", "") or ""
        style = style.lower()
        if style.startswith("heading"):
            digits = "".join(ch for ch in style if ch.isdigit())
            blocks.append(Block(kind="heading", text=text, level=max(1, int(digits)) if digits else 1,
                                page=page))
        elif is_dot_leader(text):
            blocks.append(Block(kind="toc", text=text, page=page))
        else:
            blocks.append(Block(kind="paragraph", text=text, page=page))
    if not blocks:
        raise ValueError("в .docx нет текста (пустой документ)")
    title = next((block.text for block in blocks if block.kind == "heading"), "")
    return title, blocks


def load_text(path: Path) -> tuple[str, list[Block]]:
    """Читает .txt/.md; страницы — по маркерам OCR, заголовки по `#` только в markdown."""
    markdown = path.suffix.lower() in {".md", ".markdown"}
    raw = path.read_text(encoding="utf-8", errors="replace")
    blocks: list[Block] = []
    page: int | None = None
    for line in clean_text(raw).split("\n"):
        if is_page_stamp(line):
            page = page_of_stamp(line)
            continue
        if not line.strip():
            continue
        if markdown and line.lstrip().startswith("#"):
            blocks.append(Block(kind="heading", text=line.lstrip("# ").strip(), level=1, page=page))
        elif is_dot_leader(line):
            blocks.append(Block(kind="toc", text=line, page=page))
        else:
            blocks.append(Block(kind="paragraph", text=line, page=page))
    if not blocks:
        raise ValueError("файл прочитан, но текста в нём нет")
    return "", blocks


LOADERS: dict[str, Callable[[Path], tuple[str, list[Block]]]] = {
    "docx": load_docx,
    "txt": load_text,
    "md": load_text,
    "markdown": load_text,
}


def load_document(path: Path, doc_id: str, max_file_mb: float = 50.0,
                  meta: dict | None = None) -> Document:
    """Загружает один файл в Document; на неподдерживаемом или битом файле бросает ValueError."""
    suffix = path.suffix.lower().lstrip(".")
    loader = LOADERS.get(suffix)
    if loader is None:
        raise ValueError(f"формат '.{suffix}' не поддерживается (есть: {sorted(LOADERS)})")
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > max_file_mb:
        raise ValueError(f"файл слишком большой: {size_mb:.1f} МБ > {max_file_mb} МБ")

    title, blocks = loader(path)
    if not blocks:
        raise ValueError(f"загрузчик '.{suffix}' не вернул блоков")

    meta = dict(meta or {})
    if not title:
        title = meta.get("title") or path.stem
    return Document(
        doc_id=doc_id,
        title=one_line(title),
        text="\n".join(block.text for block in blocks),
        path=str(path),
        topic=str(meta.get("topic", "")),
        source_format=str(meta.get("source_format", suffix)),
        ocr=bool(meta.get("ocr", False)),
        sha256=sha256_of(path),
        blocks=blocks,
    )
