"""Структурный чанкинг: заголовки задают разделы, абзацы наполняют фрагменты."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ragkb.config import ChunkingConfig
from ragkb.contracts import Block, Chunk, Document
from ragkb.normalize import clean_text, normalize_key, split_sentences

logger = logging.getLogger(__name__)

BREADCRUMB_SEP = " \u203a "  # разделитель «›» в заголовочном пути
# Разделитель склейки блоков: он тоже занимает место в лимите размера фрагмента.
JOIN_SEP = "\n"
# Абзац .docx из PDF — это строка вёрстки: знака конца в нём обычно нет.
TERMINAL = ".!?;:"


def join_wrapped(text: str) -> str:
    """Склеивает строки вёрстки в предложения: так граница фрагмента не рвёт фразу.

    Строка приклеивается к предыдущей, если та не кончается знаком конца, а сама строка
    начинается со строчной буквы: это продолжение фразы, а не новый пункт.
    """
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if len(lines) < 2:
        return "\n".join(lines)
    merged: list[str] = [lines[0]]
    for line in lines[1:]:
        previous = merged[-1]
        continues = previous[-1] not in TERMINAL and line[:1].islower()
        if continues:
            merged[-1] = f"{previous} {line}"
        else:
            merged.append(line)
    return "\n".join(merged)


@dataclass(slots=True)
class _Section:
    """Раздел документа: номер нужен, чтобы не склеивать одноимённые разделы разных глав."""

    index: int
    path: list[str]
    blocks: list[Block]


@dataclass(slots=True)
class _State:
    """Накопитель текущего фрагмента; page — страница его первого блока."""

    texts: list[str]
    length: int
    page: int | None
    has_table: bool

    @classmethod
    def empty(cls) -> "_State":
        """Пустой накопитель перед началом фрагмента."""
        return cls(texts=[], length=0, page=None, has_table=False)

    def fits(self, piece: str, cfg: ChunkingConfig) -> bool:
        """Влезает ли кусок по целевому размеру и не превысит ли жёсткий лимит."""
        joined = self.length + len(piece) + (len(JOIN_SEP) if self.texts else 0)
        return not self.texts or (self.length + len(piece) <= cfg.target_chars
                                 and joined <= cfg.max_chars)

    def add(self, piece: str, block: Block) -> None:
        """Добавляет кусок и запоминает страницу первого блока и признак таблицы."""
        if self.page is None and block.page is not None:
            self.page = block.page
        if block.kind == "table":
            self.has_table = True
        self.length += len(piece) + (len(JOIN_SEP) if self.texts else 0)
        self.texts.append(piece)


def _drop_sentences(text: str, boilerplate: set[str]) -> str:
    """Убирает шаблонные предложения из обычного текста."""
    return " ".join(sentence for sentence in split_sentences(text)
                    if normalize_key(sentence) not in boilerplate).strip()


def _drop_rows(text: str, boilerplate: set[str]) -> str:
    """Убирает шаблонные строки таблицы: у них граница — перевод строки, а не точка."""
    return "\n".join(line for line in text.split("\n")
                     if normalize_key(line) not in boilerplate).strip()


def _join_wrapped_blocks(blocks: list[Block]) -> list[Block]:
    """Склеивает соседние абзацы, разорванные вёрсткой: иначе фрагмент кончается на полуслове."""
    merged: list[Block] = []
    for block in blocks:
        previous = merged[-1] if merged else None
        continues = (previous is not None and previous.kind == "paragraph"
                     and block.kind == "paragraph"
                     and previous.text.rstrip()[-1:] not in TERMINAL
                     and block.text[:1].islower())
        if continues:
            previous.text = f"{previous.text.rstrip()} {block.text.lstrip()}"
            continue
        merged.append(block)
    return merged


def _block_texts(blocks: list[Block], drop_boilerplate: set[str] | None) -> list[Block]:
    """Убирает шаблонные предложения и строки таблиц, пустые блоки отбрасывает."""
    if not drop_boilerplate:
        return blocks
    kept: list[Block] = []
    for block in blocks:
        if block.kind == "heading":
            kept.append(block)
            continue
        # Таблицы чистятся так же, как текст
        text = (_drop_rows(block.text, drop_boilerplate) if block.kind == "table"
                else _drop_sentences(block.text, boilerplate=drop_boilerplate))
        if text:
            kept.append(Block(kind=block.kind, text=text, level=block.level, page=block.page))
    return kept


def _split_long_text(text: str, cfg: ChunkingConfig) -> list[str]:
    """Режет слишком длинный блок по границам предложений с небольшим перекрытием."""
    if len(text) <= cfg.max_chars:
        return [text]
    pieces: list[str] = []
    buffer = ""
    pending = split_sentences(text) or [text]
    while pending:
        sentence = pending.pop(0)
        if len(sentence) > cfg.max_chars:
            # Накопленное отдаётся первым, иначе куски длинного предложения обгоняют его.
            if buffer:
                pieces.append(buffer.strip())
                buffer = ""
            cut = sentence.rfind(" ", 0, cfg.max_chars)
            cut = cut if cut > cfg.min_chars // 2 else cfg.max_chars
            pieces.append(sentence[:cut].strip())
            pending.insert(0, sentence[cut:].strip())
            continue
        candidate = f"{buffer} {sentence}".strip() if buffer else sentence
        if len(candidate) > cfg.max_chars and buffer:
            pieces.append(buffer.strip())
            overlap = buffer[-cfg.overlap_chars:].strip() if cfg.overlap_chars else ""
            # Место под предложение считается с перекрытием: иначе кусок вылезает за лимит.
            room = cfg.max_chars - len(overlap) - 1 if overlap else cfg.max_chars
            if len(sentence) > room > 0:
                buffer = f"{overlap} {sentence[:room].strip()}".strip() if overlap else sentence[:room].strip()
                pending.insert(0, sentence[room:].strip())
                continue
            buffer = f"{overlap} {sentence}".strip() if overlap else sentence
        else:
            buffer = candidate
    if buffer.strip():
        pieces.append(buffer.strip())
    return pieces


def _sections_of(blocks: list[Block]) -> list[_Section]:
    """Группирует блоки в разделы по заголовкам, оглавление отбрасывает."""
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []
    current = _Section(index=0, path=[], blocks=[])

    for block in blocks:
        if block.kind == "toc":
            continue
        if block.kind == "heading":
            if current.blocks:
                current.path = [name for _, name in stack]
                sections.append(current)
            level = block.level or 1
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, block.text))
            current = _Section(index=len(sections), path=[name for _, name in stack], blocks=[])
            continue
        current.blocks.append(block)

    if current.blocks:
        current.path = [name for _, name in stack]
        sections.append(current)
    return sections


def _make_chunk(document: Document, section: _Section, state: _State, order: int,
                cfg: ChunkingConfig) -> Chunk | None:
    """Собирает фрагмент из накопителя; пустой текст после чистки отбрасывается."""
    text = clean_text(JOIN_SEP.join(state.texts))
    if not text:
        return None
    breadcrumb = BREADCRUMB_SEP.join([document.title, *section.path]) if cfg.breadcrumb else ""
    return Chunk(
        chunk_id=f"{document.doc_id}::c{order:04d}",
        doc_id=document.doc_id,
        title=document.title,
        topic=document.topic,
        section=section.path[-1] if section.path else "",
        page=state.page,
        order=order,
        text=text,
        n_chars=len(text),
        breadcrumb=breadcrumb,
        has_table=state.has_table,
        section_index=section.index,
    )


def _merge_tails(chunks: list[Chunk], cfg: ChunkingConfig) -> list[Chunk]:
    """Приклеивает короткие хвосты к предыдущему фрагменту того же раздела."""
    merged: list[Chunk] = []
    for chunk in chunks:
        # Сравниваем номер раздела, а не его имя: «Общие положения» есть в каждой главе.
        if (merged and chunk.n_chars < cfg.min_chars
                and merged[-1].section_index == chunk.section_index
                and merged[-1].n_chars + len(JOIN_SEP) + chunk.n_chars <= cfg.max_chars):
            previous = merged[-1]
            previous.text = f"{previous.text}{JOIN_SEP}{chunk.text}"
            previous.n_chars = len(previous.text)
            previous.has_table = previous.has_table or chunk.has_table
            continue
        merged.append(chunk)
    for position, chunk in enumerate(merged):
        chunk.order = position
        chunk.chunk_id = f"{chunk.doc_id}::c{position:04d}"
    return merged


def chunk_document(document: Document, cfg: ChunkingConfig,
                   drop_boilerplate: set[str] | None = None) -> list[Chunk]:
    """Превращает документ в фрагменты по разделам; page — страница первого блока фрагмента."""
    blocks = _block_texts(document.blocks, drop_boilerplate)
    if cfg.snap_sentences:
        # Границы фрагментов ставятся по границам предложений, а не по строкам вёрстки.
        blocks = _join_wrapped_blocks(blocks)
    if not blocks:
        logger.warning("%s: no content after boilerplate removal", document.doc_id)
        return []
    chunks: list[Chunk] = []
    for section in _sections_of(blocks):
        state = _State.empty()
        for block in section.blocks:
            for piece in _split_long_text(block.text, cfg):
                if not state.fits(piece, cfg):
                    chunk = _make_chunk(document, section, state, len(chunks), cfg)
                    if chunk is not None:
                        chunks.append(chunk)
                    state = _State.empty()
                state.add(piece, block)
        chunk = _make_chunk(document, section, state, len(chunks), cfg)
        if chunk is not None:
            chunks.append(chunk)
    return _merge_tails(chunks, cfg)
