# src/ragkb/external/query.py
"""Нормализация вопроса в поисковые запросы: снимаем оболочку, оставляем предмет."""

from __future__ import annotations

import re

from ragkb.tokenize import QUESTION_SCAFFOLD, STOPWORDS, normalize_word, tokenize

_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9][A-Za-zА-Яа-яЁё0-9-]*")
# Латинские имена и номера законов энциклопедия индексирует как есть.
# Lookbehind: совпадение начинается только с начала слова, иначе поиск квадратичный.
_ENTITY_RE = re.compile(r"(?<![A-Za-zА-Яа-я0-9_.+-])[A-Za-z][A-Za-z0-9_.+-]{2,}"
                        r"|(?<![A-Za-zА-Яа-я0-9-])[A-Za-zА-Яа-я0-9-]*\d[A-Za-zА-Яа-я0-9-]*")
_YEAR_RE = re.compile(r"(?:19|20)\d{2}")

# В энциклопедии нет нашей компании, поэтому локативы и связки только мешают поиску.
_WRAPPER = frozenset(
    """
    такое этакое таков таковой расскажи расскажите поясни поясните объясни объясните
    компания компании компанию компанией компаниях организация организации организацию
    организации организацией сотрудник сотрудника сотрудников сотрудникам сотруднику
    сотрудником работник работника работников работникам работнику работником
    нас нам нами наш наша наше наши принят принята принято приняты действует действуют
    действующий действующая установлен установлена установлено положено положен
    положена предусмотрен предусмотрена используется используются согласно соответствии
    отношении документ документа документы документам внутренний внутренних локальный
    корпоративный регламент инструкция правило правила правилам порядке порядок году года
    """.split()
)

# Вопросы, ответ на которые — число: если в статье цифр нет, ответа в ней тоже нет.
_QUANTITY_WORDS = frozenset("""сколько численность размер срок норма норматив лимит
                             количество процент сумма тариф оклад""".split())


def is_year(word: str) -> bool:
    """Год: уточняет десятки статей, поэтому как признак темы слабее обычного слова."""
    return bool(_YEAR_RE.fullmatch(word.strip()))


def asks_for_number(question: str) -> bool:
    """Спрашивают ли количество: тогда статья без цифр ответа не содержит."""
    return any(normalize_word(word) in _QUANTITY_WORDS
               for word in _WORD_RE.findall(question or ""))


def content_words(question: str, limit: int = 6) -> list[str]:
    """Содержательные слова вопроса в исходной форме, без вопросительной оболочки."""
    found: list[str] = []
    lowered: set[str] = set()
    for match in _WORD_RE.finditer(question or ""):
        word = match.group(0)
        low = normalize_word(word)
        if low in STOPWORDS or low in _WRAPPER or low in lowered:
            continue
        stems = tokenize(word)
        # Слово-обёртка («подскажите», «действует») поиск не сужает, а только шумит.
        if not stems or all(stem in QUESTION_SCAFFOLD for stem in stems):
            continue
        lowered.add(low)
        found.append(word)
    return found[:limit]


def entities(question: str, limit: int = 2) -> list[str]:
    """Имена собственные, номера законов и годы — то, что ищется точным совпадением."""
    found: list[str] = []
    for match in _ENTITY_RE.finditer(question or ""):
        token = match.group(0).strip(".,;:()[]«»\"'")
        if len(token) < 2:
            continue
        # Короткое латинское слово в нижнем регистре — обычное слово, а не имя.
        if token.isascii() and token.islower() and len(token) < 4:
            continue
        if token.lower() not in {word.lower() for word in found}:
            found.append(token)
    return found[:limit]


def search_phrases(question: str, limit: int = 3) -> list[str]:
    """Варианты запроса по убыванию точности: предмет без года, с годом, главное слово."""
    words = content_words(question)
    if not words:
        return [(question or "").strip()] if (question or "").strip() else []
    variants: list[str] = []

    def add(phrase: str) -> None:
        """Добавляет вариант, если он не пустой и ещё не встречался."""
        phrase = phrase.strip()
        if phrase and phrase.lower() not in {variant.lower() for variant in variants}:
            variants.append(phrase)

    # Год чаще уточняет чужую статью («Одиссея (фильм, 2026)»), чем находит нужную.
    add(" ".join(word for word in words if not is_year(word)))
    add(" ".join(words))
    add(max(words, key=len))
    for entity in entities(question):
        add(entity)
    return variants[:limit]
