"""Инварианты чанкинга."""

from __future__ import annotations

import random

from ragkb.chunking import _split_long_text, chunk_document
from ragkb.config import ChunkingConfig
from ragkb.contracts import Block, Document
from ragkb.normalize import normalize_key


def _doc(blocks: list[Block]) -> Document:
    """Документ без файла — чанкингу нужны только блоки."""
    return Document(doc_id="X", title="Документ", text="", path="x.docx", blocks=blocks)


def test_chunks_respect_size_bounds() -> None:
    cfg = ChunkingConfig(target_chars=300, min_chars=80, max_chars=500, overlap_chars=40)
    blocks = [Block(kind="heading", text="Раздел", level=1)]
    blocks += [Block(kind="paragraph", text=f"Предложение номер {i} с достаточным количеством слов для проверки.")
               for i in range(40)]
    chunks = chunk_document(_doc(blocks), cfg)
    assert chunks and all(chunk.n_chars <= cfg.max_chars for chunk in chunks)


def test_chunks_do_not_cross_sections() -> None:
    cfg = ChunkingConfig(target_chars=1000, min_chars=50, max_chars=2000, overlap_chars=0)
    chunks = chunk_document(_doc([
        Block(kind="heading", text="Раздел A", level=1),
        Block(kind="paragraph", text="Текст первого раздела достаточно длинный."),
        Block(kind="heading", text="Раздел B", level=1),
        Block(kind="paragraph", text="Текст второго раздела достаточно длинный."),
    ]), cfg)
    assert {chunk.section for chunk in chunks} == {"Раздел A", "Раздел B"}


def test_breadcrumb_contains_title_and_section() -> None:
    chunk = chunk_document(_doc([
        Block(kind="heading", text="Порядок работы", level=1),
        Block(kind="paragraph", text="Текст раздела с правилами."),
    ]), ChunkingConfig(breadcrumb=True))[0]
    assert "Документ" in chunk.breadcrumb and "Порядок работы" in chunk.breadcrumb


def test_toc_lines_are_dropped() -> None:
    chunk = chunk_document(_doc([
        Block(kind="toc", text="Раздел 1. Общие положения……………………………….3"),
        Block(kind="heading", text="Раздел 1", level=1),
        Block(kind="paragraph", text="Содержательный текст раздела."),
    ]), ChunkingConfig())[0]
    assert "…………" not in chunk.text


def test_chunk_ids_are_unique() -> None:
    cfg = ChunkingConfig(target_chars=200, min_chars=50, max_chars=400)
    chunks = chunk_document(_doc([Block(kind="paragraph", text="Одинаковый текст предложения.")] * 10), cfg)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)


def test_boilerplate_is_removed_from_paragraphs() -> None:
    """Шаблонное предложение не должно оставаться в тексте фрагмента."""
    template = "Учебный документ"
    chunks = chunk_document(_doc([
        Block(kind="heading", text="Раздел", level=1),
        Block(kind="paragraph", text=f"{template}. Настоящий текст раздела."),
    ]), ChunkingConfig(), drop_boilerplate={normalize_key(template)})
    assert all(template.lower() not in chunk.text.lower() for chunk in chunks)
    assert any("настоящий текст" in chunk.text.lower() for chunk in chunks)


def test_boilerplate_sentence_inside_a_paragraph_is_removed() -> None:
    """Фраза-шаблон стоит в начале абзаца вместе с настоящим текстом."""
    template = "Все реальные данные заменены"
    chunks = chunk_document(_doc([
        Block(kind="heading", text="Раздел", level=1),
        Block(kind="paragraph", text=f"{template}. Порядок выдачи пропусков описан ниже."),
    ]), ChunkingConfig(), drop_boilerplate={normalize_key(template)})
    text = "\n".join(chunk.text for chunk in chunks)
    assert template.lower() not in text.lower() and "порядок выдачи" in text.lower()


def test_boilerplate_is_removed_from_table_rows() -> None:
    """Строки таблицы чистятся так же: раньше они обходили фильтр стороной."""
    template = "Параметр | Значение"
    chunks = chunk_document(_doc([
        Block(kind="heading", text="Раздел", level=1),
        Block(kind="table", text=f"{template}\nСрок | 30 дней"),
    ]), ChunkingConfig(), drop_boilerplate={normalize_key(template)})
    text = "\n".join(chunk.text for chunk in chunks)
    assert "Параметр | Значение" not in text and "30 дней" in text


def test_overlap_never_pushes_piece_over_max_chars() -> None:
    """Перекрытие не должно выталкивать фрагмент за max_chars, в том числе при overlap=0."""
    for overlap in (0, 40, 150):
        for sentence_chars in (120, 480, 1300):
            cfg = ChunkingConfig(target_chars=300, min_chars=80, max_chars=500, overlap_chars=overlap)
            cfg.max_chars = max(500, sentence_chars + overlap + 1)
            text = " ".join("Й" * sentence_chars + "." for _ in range(3))
            pieces = _split_long_text(text, cfg)
            assert pieces, f"overlap={overlap}: пусто"
            assert all(len(piece) <= cfg.max_chars for piece in pieces), \
                f"overlap={overlap} sentence={sentence_chars}: {[len(p) for p in pieces]}"


def test_production_config_keeps_size_invariant() -> None:
    """Продакшн-конфиг 900/250/1400/150 обязан держать размер фрагмента."""
    cfg = ChunkingConfig(target_chars=900, min_chars=250, max_chars=1400, overlap_chars=150)
    text = " ".join("Й" * 1300 + "." for _ in range(3))
    document = _doc([Block(kind="paragraph", text=text, page=1)])
    over = [(chunk.order, chunk.n_chars) for chunk in chunk_document(document, cfg)
            if chunk.n_chars > cfg.max_chars]
    assert not over, over


def test_merge_of_tail_keeps_size_limit() -> None:
    """Склейка хвоста идёт через перевод строки, поэтому сумма ровно max_chars уже переполняет."""
    cfg = ChunkingConfig(target_chars=300, min_chars=100, max_chars=500, overlap_chars=40)
    for body, tail in ((440, 59), (441, 59), (441, 60)):
        document = _doc([
            Block(kind="heading", text="Раздел", level=1, page=5),
            Block(kind="paragraph", text="С" * body, page=5),
            Block(kind="paragraph", text="Х" * tail, page=6),
        ])
        chunks = chunk_document(document, cfg)
        assert all(chunk.n_chars <= cfg.max_chars for chunk in chunks), (body, tail, [c.n_chars for c in chunks])


def test_merged_tail_keeps_page_of_first_block() -> None:
    """Страница фрагмента — страница его первого блока, даже если в конце приклеен хвост."""
    cfg = ChunkingConfig(target_chars=300, min_chars=100, max_chars=500, overlap_chars=40)
    document = _doc([
        Block(kind="heading", text="Отпуск", level=1, page=5),
        Block(kind="paragraph", text="Основной текст раздела про отпуск. " * 10, page=5),
        Block(kind="paragraph", text="Хвост. Отпуск переносится по заявке.", page=6),
    ])
    chunks = chunk_document(document, cfg)
    assert "переносится" in chunks[0].text
    assert chunks[0].page == 5


def test_random_text_never_exceeds_max_chars() -> None:
    """Случайный текст и любые overlap: размер фрагмента держится в границах max_chars."""
    rng = random.Random(7)
    for _ in range(300):
        max_chars = rng.choice([200, 500, 900, 1400])
        overlap = rng.choice([0, 40, 150, 300])
        try:
            cfg = ChunkingConfig(target_chars=max_chars - 100, min_chars=min(80, max_chars // 3),
                                 max_chars=max_chars, overlap_chars=overlap)
        except ValueError as exc:
            # Перекрытие больше половины фрагмента отклоняется конфигом, а не молча урезается.
            assert "overlap_chars" in str(exc), exc
            continue
        blocks = [Block(kind="heading", text="Раздел", level=1, page=1)]
        for step in range(rng.randint(1, 6)):
            word = "я" * rng.randint(1, 30)
            count = rng.randint(2, max(3, max_chars // len(word) + 1))
            blocks.append(Block(kind="paragraph", text=" ".join([word] * count) + ".",
                                page=1 + step))
        chunks = chunk_document(_doc(blocks), cfg)
        over = [(chunk.order, chunk.n_chars) for chunk in chunks if chunk.n_chars > max_chars]
        assert not over, (max_chars, overlap, over)
        assert all(chunk.text.strip() for chunk in chunks), (max_chars, overlap)
