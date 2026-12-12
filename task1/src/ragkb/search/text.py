# src/ragkb/search/text.py
"""Разбор вопроса и дословные цитаты: общее для ранжирования и для проверки глазами."""

from __future__ import annotations

import re

from ragkb.tokenize import QUESTION_SCAFFOLD, STOPWORDS, tokenize

# Доля терминов вопроса в одном фрагменте, при которой вердикт «ответ есть» ставится.
LOCAL_COVERAGE = 0.5
# Слово в 10% фрагментов и больше не различает документы: год «2026» есть в 19%.
COMMON_DF_SHARE = 0.10
COMMON_DF_MIN = 3

EXCERPT_CHARS = 360
MIN_EXCERPT_WORDS = 4

_SENTENCE = re.compile(r"(?<=[.!?;])\s+")
_TERMINAL = re.compile(r"[.!?»)\]]\s*$")
# Адрес, ссылка или имя файла заканчивают предложение не хуже точки.
_URLISH = re.compile(
    r"(?:(?<![\w.%+-])[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}|https?://\S+"
    r"|(?<![\w\\/.-])[\w\\/.-]+\.(?:org|com|ru|net|html?|dmg|exe|msi))\s*$"
)
# Ведущие разделители таблицы срезаем для читаемости, остальное остаётся дословным.
_SEPARATORS = "|:;—–-»*•("
# Основы стоп-слов: иначе «что такое» совпадает с любым «так».
_STOP_STEMS = frozenset(stem for word in STOPWORDS for stem in tokenize(word, drop_stopwords=False))


def query_terms(question: str) -> list[str]:
    """Термины вопроса без слов-обёрток, стоп-слов и повторов."""
    seen: dict[str, None] = {}
    for term in tokenize(question):
        if term not in QUESTION_SCAFFOLD and term not in _STOP_STEMS and term not in seen:
            seen[term] = None
    return list(seen)


def coverage(terms: list[str], text: str) -> float:
    """Доля терминов, найденных в тексте."""
    if not terms:
        return 0.0
    present = set(tokenize(text))
    return sum(1 for term in terms if term in present) / len(terms)


def unwrap(text: str) -> str:
    """Склеивает жёсткий перенос строки, но не строки таблицы."""
    return text.replace("\n", " ")


def is_table_line(line: str) -> bool:
    """Строка таблицы: ячейки через ` | ` или ведущая черта из OCR-разметки колонок."""
    return " | " in line or line.lstrip().startswith("|")


def _spans(text: str) -> list[str]:
    """Дословные куски текста: предложения, а для таблицы — отдельные ячейки."""
    spans: list[str] = []
    for line in text.split("\n"):
        if is_table_line(line):
            spans.extend(cell.strip() for cell in line.split(" | ") if cell.strip())
            continue
        if spans and not _TERMINAL.search(spans[-1]):
            spans[-1] = spans[-1] + "\n" + line
            continue
        spans.append(line)
    flat: list[str] = []
    for span in spans:
        flat.extend(part for part in _SENTENCE.split(span) if part.strip())
    return [part.strip() for part in flat if part.strip()]


def excerpt(text: str, terms: list[str], limit: int = EXCERPT_CHARS) -> tuple[str, bool, bool]:
    """Лучшее дословное предложение фрагмента: (цитата, обрезано, читаемо ли)."""
    parts = _spans(text)
    if not parts:
        return "", False, False

    def key(part: str) -> tuple:
        """Сортировочный ключ: покрытие, законченность, длина."""
        plain = unwrap(part)
        complete = bool(_TERMINAL.search(plain) or _URLISH.search(plain))
        words = len(re.findall(r"[A-Za-zА-Яа-яЁё]{2,}", plain))
        return coverage(terms, plain), complete, words >= MIN_EXCERPT_WORDS, min(len(plain), limit)

    best = max(parts, key=key)
    plain = unwrap(best)
    complete = bool(_TERMINAL.search(plain) or _URLISH.search(plain))
    words = len(re.findall(r"[A-Za-zА-Яа-яЁё]{2,}", plain))
    cleaned = best.lstrip(_SEPARATORS + " \t").strip() or best
    informational = words >= MIN_EXCERPT_WORDS and complete
    if len(cleaned) <= limit:
        return cleaned, False, informational
    cut = cleaned[:limit]
    cut = cut[:cut.rfind(" ")] if " " in cut else cut
    return cut.strip(), True, informational
