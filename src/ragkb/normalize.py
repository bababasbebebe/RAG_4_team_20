"""Чистка текста и простые структурные эвристики, общие для всех загрузчиков."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

# Скобки обязательны: иначе обычная строка «страница 12» исчезает из текста.
PAGE_STAMP_RE = re.compile(r"^\s*[\[\(]\s*(?:страница|стр\.|page)\s*(?P<num>\d{1,4})\s*[\]\)]\s*$",
                           re.IGNORECASE)
# Ядро заполнителя оглавления; хвост строки разбирается циклом, без возвратов regex.
DOT_LEADER_RUN_RE = re.compile(r"\.{4}|…{2}|\s\.{2,}\s")
LEADER_TAIL_CHARS = frozenset(".|…")
# Перенос слога склеивается только у кириллического слова в нижнем регистре.
HYPHEN_BREAK_RE = re.compile(r"(?<![\w-])([А-ЯЁа-яё][а-яё]*)-\n(?=[а-яё])")
# Диапазон «5.2.1-5.2.4» и составное «Flash-накопители»: дефис остаётся, перевод строки уходит.
HYPHEN_KEEP_RE = re.compile(r"(\w)-\n(?=\w)")
INVISIBLE_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
MULTISPACE_RE = re.compile(r"[ \t\u00a0]{2,}")
EMPTY_LINES_RE = re.compile(r"\n{3,}")
# Перевод строки — тоже граница: иначе шаблонная фраза склеивается с предыдущим абзацем.
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[А-ЯA-ZЁ\"«(])|\n+")
WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9][A-Za-zА-Яа-яЁё0-9_-]*")
# NFKC раскладывает эти знаки в «No», «2», «+-»: в нормативных текстах их терять нельзя.
KEEP_AS_IS = frozenset("№°±′″‰")
# Символы, которые не считаются мусором: пунктуация, разделители таблиц, кавычки.
GOOD_CHARS = frozenset(" \n\t.,;:!?()-—–\"'«»/№%|")


def _nfkc(text: str) -> str:
    """NFKC по кускам между неразрушаемыми знаками: «и» + U+0306 всё ещё собирается в «й»."""
    if not KEEP_AS_IS.intersection(text):
        return unicodedata.normalize("NFKC", text)
    pattern = f"([{re.escape(''.join(sorted(KEEP_AS_IS)))}])"
    return "".join(part if part in KEEP_AS_IS else unicodedata.normalize("NFKC", part)
                   for part in re.split(pattern, text))


def clean_text(text: str) -> str:
    """Убирает невидимые символы, склейки переносов и лишние пробелы."""
    if not text:
        return ""
    text = _nfkc(text)
    text = INVISIBLE_RE.sub("", text)
    text = text.replace("\u00a0", " ")
    text = HYPHEN_BREAK_RE.sub(r"\1", text)
    text = HYPHEN_KEEP_RE.sub(r"\1-", text)
    text = MULTISPACE_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return EMPTY_LINES_RE.sub("\n\n", text).strip()


def one_line(text: str) -> str:
    """Схлопывает многострочный текст в одну строку: ячейки таблиц и заголовки."""
    return " ".join(part.strip() for part in clean_text(text).split("\n") if part.strip())


def is_page_stamp(line: str) -> bool:
    """Настоящая ли строка маркером страницы вроде '[страница 12]'."""
    return bool(PAGE_STAMP_RE.match(line))


def page_of_stamp(line: str) -> int | None:
    """Номер страницы из маркера, иначе None."""
    match = PAGE_STAMP_RE.match(line)
    return int(match.group("num")) if match else None


def is_dot_leader(line: str) -> bool:
    """Похожа ли строка на оглавление ('Раздел 1. Общие положения........3')."""
    stripped = line.strip()
    if len(stripped) < 12:
        return False
    # Хвост строки: номер страницы, перед ним точки, многоточия, `|` и пробелы.
    end = len(stripped)
    while end and stripped[end - 1].isdecimal():
        end -= 1
    start = end
    while start and (stripped[start - 1] in LEADER_TAIL_CHARS or stripped[start - 1].isspace()):
        start -= 1
    return bool(DOT_LEADER_RUN_RE.search(stripped, start, end))


def junk_ratio(text: str) -> float:
    """Доля символов, не являющихся буквами, цифрами, пунктуацией или разделителем таблицы."""
    if not text:
        return 0.0
    good = sum(1 for ch in text if ch.isalnum() or ch in GOOD_CHARS)
    return 1.0 - good / len(text)


def words(text: str) -> list[str]:
    """Слова текста без приведения регистра."""
    return WORD_RE.findall(text)


def split_sentences(text: str) -> list[str]:
    """Делит текст по точке с пробелом и заглавной, а также по переводу строки."""
    return [part.strip() for part in SENTENCE_SPLIT_RE.split(text) if part.strip()]


def normalize_key(text: str) -> str:
    """Грубый ключ для поиска повторов: только буквы и цифры в нижнем регистре."""
    return re.sub(r"[^0-9a-zа-яё]+", " ", text.lower()).strip()


def find_boilerplate(texts: list[str], doc_ratio: float = 0.8, min_chars: int = 12,
                     min_documents: int = 3) -> set[str]:
    """Предложения, повторяющиеся почти в каждом документе (шаблонный колонтитул)."""
    if len(texts) < max(2, min_documents):
        return set()
    doc_counts: Counter[str] = Counter()
    for text in texts:
        unique = {normalize_key(sent) for sent in split_sentences(text) if len(sent) >= min_chars}
        doc_counts.update(unique)
    # ceil, а не int: 2 из 3 документов при doc_ratio=0.8 - это ещё не шаблон.
    threshold = max(2, math.ceil(len(texts) * doc_ratio))
    return {sent for sent, count in doc_counts.items() if count >= threshold}
