"""Чистка заголовков источников и фрагментов текста перед показом пользователю.

Модуль работает только со строкой и ничего не знает про корпус: он убирает
колонтитулы PDF-выгрузок («Страница 9 из 38», «стр. 19», «18 _»), мусорные
подчёркивания, breadcrumb-хвосты, логотипы, а также нормализует гомоглифы
латиницы/кириллицы для отображения (только внутри слов, целиком состоящих из
символов-гомоглифов, — «OpenVPN», «TCP», «152-ФЗ» остаются как есть).

Публичный API:
    * ``clean_title(title) -> str``
    * ``clean_excerpt(text, max_chars=600) -> str``
    * ``dedupe_statements(statements) -> list[str]``

Только stdlib.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Sequence

# --- заголовки --------------------------------------------------------------

#: «Страница 9 из 38».
_PAGE_OF_RE = re.compile(r"\bстраница\s+\d+\s+из\s+\d+\b", re.IGNORECASE)
#: «стр. 19», «стр 19».
_PAGE_SHORT_RE = re.compile(r"(?<![а-яёa-z0-9])стр\.?\s*\d+", re.IGNORECASE)
#: Хвост «18 _» или просто «_» в конце строки.
_TRAILING_NUMBER_UNDERSCORE_RE = re.compile(r"(?:\s+\d{1,3})?\s*_+\s*$")
#: Разделитель breadcrumb-цепочки.
_BREADCRUMB_RE = re.compile(r"\s*›\s*")
#: Хвостовые сегменты-мусор breadcrumb-цепочки.
_BREADCRUMB_TAIL_JUNK = frozenset({"документ", "документы", "doc", "document"})
#: Символы-обрезки по краям заголовка.
_TITLE_TRIM = " \t/|·•-–—,;:›»\"'"


def _strip_breadcrumbs(text: str) -> str:
    """Убирает хвостовые « › документ» и подряд идущие дубли сегментов."""
    if "›" not in text:
        return text
    parts = [part.strip() for part in _BREADCRUMB_RE.split(text)]
    while parts and parts[-1].lower() in _BREADCRUMB_TAIL_JUNK:
        parts.pop()
    deduped: list[str] = []
    for part in parts:
        if deduped and part.lower() == deduped[-1].lower():
            continue
        deduped.append(part)
    return " › ".join(part for part in deduped if part)


def clean_title(title: str) -> str:
    """Чистит заголовок документа: колонтитулы, подчёркивания, breadcrumbs.

    >>> clean_title("Навигатор_развития_компетенций_")
    'Навигатор развития компетенций'
    >>> clean_title("Правила внутреннего трудового распорядка Страница 9 из 38")
    'Правила внутреннего трудового распорядка'
    """
    text = (title or "").strip()
    if not text:
        return ""
    text = _PAGE_OF_RE.sub(" ", text)
    text = _PAGE_SHORT_RE.sub(" ", text)
    text = _TRAILING_NUMBER_UNDERSCORE_RE.sub(" ", text)
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = _strip_breadcrumbs(text)
    text = re.sub(r"\s+", " ", text).strip(_TITLE_TRIM)
    return text.strip()


# --- фрагменты текста -------------------------------------------------------

#: Строка-колонтитул целиком: «Страница N из M», «стр. N», «N _».
_FOOTER_LINE_RE = re.compile(
    r"^\s*(?:страница\s+\d+\s+из\s+\d+|стр\.?\s*\d+|\d{1,3}\s*_+)\s*$",
    re.IGNORECASE,
)
#: Строки-логотипы (сравнение по strip().lower()).
_LOGO_LINES = frozenset({"veesna"})
#: Артефакт сноски: «[1]_».
_MARKER_UNDERSCORE_RE = re.compile(r"(?<=\])_+")

#: Латинские/цифровые гомоглифы -> кириллица (только для отображения).
_HOMOGLYPHS: dict[str, str] = {
    "H": "Н",
    "a": "а",
    "e": "е",
    "o": "о",
    "c": "с",
    "p": "р",
    "x": "х",
    "y": "у",
    "B": "В",
    "T": "Т",
    "K": "К",
    "M": "М",
    "A": "А",
    "3": "З",
    "0": "О",
}
_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+")
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def _dehomoglyph_token(token: str) -> str:
    """Заменяет гомоглифы в слове, только если слово целиком «чужое».

    Слово конвертируется, если в нём есть латинская буква и каждый символ либо
    уже кириллический, либо есть в таблице гомоглифов. Так «He» -> «Не»,
    «3a» -> «За», а «OpenVPN», «TCP», «Bitrix24», «1С», «152-ФЗ» не меняются.
    """
    if _LATIN_RE.search(token) is None:
        return token
    converted: list[str] = []
    changed = False
    for char in token:
        replacement = _HOMOGLYPHS.get(char)
        if replacement is not None:
            converted.append(replacement)
            changed = True
        elif _CYRILLIC_RE.match(char):
            converted.append(char)
        else:
            return token
    return "".join(converted) if changed else token


def _dehomoglyph(text: str) -> str:
    """Нормализует гомоглифы по словам (см. :func:`_dehomoglyph_token`)."""
    return _WORD_RE.sub(lambda match: _dehomoglyph_token(match.group(0)), text)


def _truncate(text: str, max_chars: int) -> str:
    """Обрезает текст до ``max_chars`` по границе предложения (или слова)."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    boundary = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"), cut.rfind("…"))
    if boundary >= max_chars // 2:
        return cut[: boundary + 1].rstrip()
    space = cut.rfind(" ")
    if space > 0:
        return cut[:space].rstrip()
    return cut.rstrip()


def clean_excerpt(text: str, max_chars: int = 600) -> str:
    """Чистит фрагмент текста для показа рядом со ссылкой на источник.

    Убирает колонтитулы, логотипы, артефакты сносок, нормализует гомоглифы,
    схлопывает пробелы и обрезает по границе предложения. Если фрагмент
    начинается со строчной буквы, он помечается префиксом «… » как дочитанный
    с середины; само начало текста не восстанавливается.
    """
    raw = _MARKER_UNDERSCORE_RE.sub("", text or "")
    kept_lines: list[str] = []
    for line in raw.splitlines():
        if _FOOTER_LINE_RE.match(line):
            continue
        if line.strip().lower() in _LOGO_LINES:
            continue
        kept_lines.append(line)

    cleaned = "\n".join(kept_lines)
    cleaned = _dehomoglyph(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""

    first = cleaned[0]
    if first.isalpha() and first.islower():
        cleaned = f"… {cleaned}"

    return _truncate(cleaned, max_chars).strip()


# --- дедупликация утверждений -----------------------------------------------

#: Служебные слова, не влияющие на смысл при сравнении утверждений.
_STOP_WORDS: frozenset[str] = frozenset(
    """
    и в во не что он на я с со как а то все она так его но да ты к у же вы за бы
    по только ее её мне было вот от меня еще ещё нет о об из ему теперь когда
    даже ну ли если уже или ни быть был была были было до вас вам ведь там потом
    себя ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без
    будто чего раз тоже себе под будет ж тогда кто этот эта эти того потому этого
    какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда
    зачем всех никогда можно при после над больше тот через нас про всего них
    какая много три эту моя свою этой перед иногда лучше том нельзя такой им
    более всегда конечно всю между также является
    """.split()
)

_TOKEN_RE = re.compile(r"[а-яёa-z0-9]{3,}", re.IGNORECASE)
_PUNCT_RE = re.compile(r"[\W_]+", re.UNICODE)

#: Порог схожести утверждений по пересечению знаменательных слов (Jaccard).
JACCARD_THRESHOLD = 0.85
#: Длина ключа нормализованного текста для быстрого дедупа.
KEY_LENGTH = 80


def _dedupe_key(statement: str) -> str:
    """Ключ дедупа: lower, без пунктуации и пробелов, первые 80 символов."""
    normalized = _PUNCT_RE.sub("", unicodedata.normalize("NFC", statement or "").lower())
    return normalized[:KEY_LENGTH]


def _significant_words(statement: str) -> frozenset[str]:
    """Множество знаменательных слов утверждения."""
    words = {
        word.lower()
        for word in _TOKEN_RE.findall(statement or "")
        if word.lower() not in _STOP_WORDS
    }
    return frozenset(words)


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    """Коэффициент Жаккара для двух множеств слов."""
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def dedupe_statements(statements: list[str]) -> list[str]:
    """Убирает дубли и почти-дубли утверждений, сохраняя порядок.

    Сначала отбрасываются точные дубли по нормализованному тексту, затем —
    утверждения, у которых пересечение знаменательных слов с уже оставленным
    >= 0.85 (из пары остаётся более длинное).
    """
    kept: list[str] = []
    keys: list[str] = []
    word_sets: list[frozenset[str]] = []

    for statement in statements or []:
        if not statement or not statement.strip():
            continue
        key = _dedupe_key(statement) or statement.strip()
        if key in keys:
            continue
        words = _significant_words(statement)
        duplicate_at: int | None = None
        for index, other in enumerate(word_sets):
            if _jaccard(words, other) >= JACCARD_THRESHOLD:
                duplicate_at = index
                break
        if duplicate_at is None:
            kept.append(statement)
            keys.append(key)
            word_sets.append(words)
        elif len(statement.strip()) > len(kept[duplicate_at].strip()):
            kept[duplicate_at] = statement
            keys[duplicate_at] = key
            word_sets[duplicate_at] = words

    return kept
