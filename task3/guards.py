"""Часть 3 — слой ответов: защитные функции (guards).

Только стандартная библиотека, Python 3.12+.
Все функции устойчивы к None и пустым строкам: возвращают "" / False / [].
"""

from __future__ import annotations

import re

__all__ = [
    "fix_mojibake",
    "clean_text",
    "strip_clause_number",
    "is_clause_number_token",
    "has_number_with_unit",
    "has_time_value",
    "detect_question_kind",
    "actor_inversion",
    "attribution_ok",
    "dedupe_sentences",
    "is_enumeration",
    "is_catalog",
    "truncate_sentences",
]

# --- общие вспомогательные шаблоны -----------------------------------------

# Подозрительные символы «кракозябр»: если их нет — текст не трогаем.
_SUSPICIOUS = ("Ð", "Ñ", "Ã", "â€")

_CYR_RE = re.compile(r"[А-Яа-яЁё]")

# Латинские буквы, визуально совпадающие с кириллицей.
_LAT2CYR = {
    "H": "Н", "B": "В", "C": "С", "E": "Е", "K": "К", "M": "М",
    "O": "О", "P": "Р", "T": "Т", "X": "Х", "A": "А",
    "y": "у", "o": "о", "p": "р", "c": "с", "e": "е", "a": "а", "x": "х",
}

# Слово из одних букв (латиница или кириллица).
_WORD_RE = re.compile(r"[A-Za-z\u0400-\u04FF]+")

# Числа: сумма с разрядами, время, обычное число.
_NUM_RE = re.compile(
    r"\d{1,3}(?:[ \u00a0]\d{3})+(?:,\d+)?"
    r"|\d{1,2}:\d{2}"
    r"|\d+(?:[.,]\d+)?"
)

# Числительные словами.
_NUM_WORD_RE = re.compile(
    r"\b(?:один|одного|одному|два|двух|две|три|трёх|трех|четыре|четырёх|четырех|"
    r"пять|пяти|шесть|шести|семь|семи|восемь|восьми|девять|девяти|десять|десяти|"
    r"пятнадцать|тридцать|сорок|пятьдесят|сто)\b",
    re.IGNORECASE,
)

# Единицы измерения.
_UNIT_RE = re.compile(
    r"(?:рабочих\s+дней|календарных\s+дней|рабочих\s+дня|рабочих\s+день|"
    r"дней|дня|день|месяцев|месяца|месяц|рублей|руб|часов|часа|час|"
    r"минут|символов|лет|года|годах|процент|процентов|%)",
    re.IGNORECASE,
)

_TIME_RE = re.compile(r"\d{1,2}:\d{2}")
_TIME_WORDS_RE = re.compile(r"\d{1,2}\s*час(?:ов|а)?\s*\d{0,2}", re.IGNORECASE)


def _as_str(value: object) -> str:
    """Приводит аргумент к строке; None и не-строки -> ""."""
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    try:
        return str(value)
    except Exception:
        return ""


# --- 1. Исправление кракозябр ----------------------------------------------

def fix_mojibake(s: str) -> str:
    """Исправляет текст, который был UTF-8, но прочитан как cp1251/latin1."""
    s = _as_str(s)
    if not s:
        return ""
    # Нет подозрительных символов — возвращаем как есть.
    if not any(marker in s for marker in _SUSPICIOUS):
        return s
    for enc in ("latin-1", "cp1251", "cp1252"):
        try:
            fixed = s.encode(enc, errors="strict").decode("utf-8", errors="strict")
        except Exception:
            continue
        if fixed and _CYR_RE.search(fixed):
            return fixed
    return s


# --- 2. Очистка текста ------------------------------------------------------

def _fix_homoglyph_word(word: str) -> str:
    """Заменяет латинские гомоглифы на кириллицу внутри слова."""
    has_latin = any("a" <= c.lower() <= "z" for c in word)
    has_cyr = any(_CYR_RE.match(c) for c in word)
    if not has_latin:
        return word
    if has_cyr:
        # Смешанное слово: латиницу меняем на похожую кириллицу.
        return "".join(_LAT2CYR.get(c, c) for c in word)
    # Чисто латинское слово: трогаем только «слова-обманки» вида "He"/"Cto",
    # чтобы не портить термины вроде TCP, OpenVPN, Thunderbird.
    if (
        all(c in _LAT2CYR for c in word)
        and any(c.isupper() for c in word)
        and any(c.islower() for c in word)
    ):
        return "".join(_LAT2CYR[c] for c in word)
    return word


def clean_text(s: str) -> str:
    """Мойибаке + пробелы + гомоглифы + схлопывание пробелов."""
    s = _as_str(s)
    if not s:
        return ""
    try:
        s = fix_mojibake(s)
        # Неразрывные и узкие пробелы -> обычный пробел.
        s = s.replace("\u00a0", " ").replace("\u202f", " ").replace("\u2009", " ")
        # Мойибаке может быть только в части строки — чиним по токенам.
        s = " ".join(
            fix_mojibake(tok) if any(m in tok for m in _SUSPICIOUS) else tok
            for tok in s.split(" ")
        )
        # Гомоглифы по словам.
        s = _WORD_RE.sub(lambda m: _fix_homoglyph_word(m.group(0)), s)
        # Схлопнуть пробелы и переводы строк.
        s = re.sub(r"\s+", " ", s)
        return s.strip()
    except Exception:
        return ""


# --- 3. Удаление номера пункта в начале строки ------------------------------

_CLAUSE_PREFIX_RE = re.compile(
    r"^(\d+(?:\.\d+)*)\.?\s+(?=[А-ЯЁ]|Положения|Правила|настояще)"
)
_CLAUSE_P_RE = re.compile(r"^п\.\s*\d+(?:\.\d+)*\.?\s+", re.IGNORECASE)


def strip_clause_number(s: str) -> str:
    """Убирает ведущий номер пункта («5.12 », «п. 7.4 », «4) »), не трогая факты."""
    s = _as_str(s)
    if not s:
        return ""
    try:
        raw = s
        lead = raw[: len(raw) - len(raw.lstrip())]
        body = raw.strip()

        m = _CLAUSE_P_RE.match(body)
        if m:
            rest = body[m.end():].lstrip()
            if len(rest.split()) >= 2:
                return lead + rest
            return s

        m = _CLAUSE_PREFIX_RE.match(body)
        if m:
            rest = body[m.end():].lstrip()
            # В остатке должно быть минимум 2 слова — иначе это не пункт, а факт.
            if len(rest.split()) >= 2:
                return lead + rest
            return s

        # Вариант «4) Текст» — скобка как разделитель пункта.
        m = re.match(r"^\d+\)\s+(?=[А-ЯЁ])", body)
        if m:
            rest = body[m.end():].lstrip()
            if len(rest.split()) >= 2:
                return lead + rest
        return s
    except Exception:
        return _as_str(s)


# --- 4. Токен — номер пункта? ----------------------------------------------

def is_clause_number_token(tok: str) -> bool:
    """True, если токен похож на номер пункта (а не на время/дату/сумму)."""
    tok = _as_str(tok)
    t = tok.strip()
    if not t:
        return False
    try:
        # Время, дата, сумма с разрядами — не номер пункта.
        if re.fullmatch(r"\d{1,2}:\d{2}", t):
            return False
        # Дата: 01.01.2020 или 12.05.16 (номер пункта 2.3.16 — не дата).
        if re.fullmatch(r"\d{1,2}[./]\d{1,2}[./]\d{4}", t):
            return False
        if re.fullmatch(r"\d{2}\.\d{2}\.\d{2,4}", t):
            return False
        if re.fullmatch(r"\d{1,3}(?:[ \u00a0]\d{3})+(?:,\d+)?", t):
            return False
        if re.fullmatch(r"\d+(?:\.\d+)+(?:\.)?", t):  # 5.12 / 2.3.16
            return True
        if re.fullmatch(r"\d+\.", t):  # 27. / 1.
            return True
        return False
    except Exception:
        return False


# --- 5. Число + единица измерения ------------------------------------------

def _word_spans(text: str) -> list[tuple[int, int]]:
    """Границы слов (по пробелам) в тексте."""
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def has_number_with_unit(sentence: str) -> bool:
    """Есть ли числительное и единица измерения в пределах 5 слов."""
    sentence = _as_str(sentence)
    if not sentence.strip():
        return False
    try:
        s = clean_text(sentence)
        if not s:
            return False

        spans = _word_spans(s)

        def window(pos: int) -> str:
            """Окно из 5 слов слева и справа от позиции."""
            idx = 0
            for i, (a, b) in enumerate(spans):
                if a <= pos <= b:
                    idx = i
                    break
            lo = max(0, idx - 5)
            hi = min(len(spans), idx + 6)
            return s[spans[lo][0]:spans[hi - 1][1]]

        def word_at(pos: int) -> str:
            for a, b in spans:
                if a <= pos <= b:
                    return s[a:b]
            return ""

        # Числа цифрами.
        for m in _NUM_RE.finditer(s):
            tok = m.group(0).strip()
            if _TIME_RE.fullmatch(tok):
                # Время — самодостаточный факт.
                return True
            # Номер пункта: как сам токен («5.12»), так и слово с точкой («27.»).
            if is_clause_number_token(tok) or is_clause_number_token(word_at(m.start())):
                continue
            if re.fullmatch(r"\d+\.\d+(?:\.\d+)*", tok):
                # Внутренний номер пункта — не факт.
                continue
            if _UNIT_RE.search(window(m.start())):
                return True

        # Числительные словами.
        for m in _NUM_WORD_RE.finditer(s):
            if _UNIT_RE.search(window(m.start())):
                return True

        return False
    except Exception:
        return False


# --- 6. Значение времени ----------------------------------------------------

def has_time_value(sentence: str) -> bool:
    """True, если есть время «9:00» или «9 часов 30»."""
    sentence = _as_str(sentence)
    if not sentence.strip():
        return False
    try:
        s = clean_text(sentence)
        if _TIME_RE.search(s):
            return True
        if _TIME_WORDS_RE.search(s):
            return True
        return False
    except Exception:
        return False


# --- 7. Тип вопроса ---------------------------------------------------------

_TIME_Q = (
    "во сколько", "в какое время", "во скольки", "к какому времени",
    "режим работы", "график работы", "часы работы",
)
_COUNT_Q = (
    "сколько", "за сколько", "в какой срок", "каков срок", "какой размер",
    "какие суммы", "какой лимит", "какая продолжительность", "на сколько",
    "до скольки",
)
_LIST_Q = ("какие", "каких", "перечень", "список", "что входит")


def detect_question_kind(question: str) -> str:
    """Классифицирует вопрос: time | count | list | other."""
    question = _as_str(question)
    if not question.strip():
        return "other"
    try:
        q = clean_text(question).lower()
        if any(k in q for k in _TIME_Q):
            return "time"
        if any(k in q for k in _COUNT_Q):
            return "count"
        if any(k in q for k in _LIST_Q):
            return "list"
        return "other"
    except Exception:
        return "other"


# --- 8. Инверсия субъекта ---------------------------------------------------

_SELF_VERBS = (
    "уволиться", "пойти", "уйти", "получить", "оформить", "взять", "подать",
    "запросить", "перевестись", "отпроситься",
)
_SELF_MARKERS = ("мне", "я могу", "можно ли мне")
_EMPLOYER_RE = re.compile(r"\b(?:работодател\w*|общество\w*|организаци\w*|компани\w*)")
_MODAL_RE = re.compile(r"\b(?:вправе|может|обязан\w*|имеет право)\b")
_ACTION_RE = re.compile(
    r"\b(?:уволит\w*|уволить|расторгнуть|расторгает|перевести|направить|"
    r"привлечь|отказать)\b"
)


def actor_inversion(question: str, sentence: str) -> bool:
    """True: вопрос о действии работника, а предложение — о праве работодателя."""
    question = _as_str(question)
    sentence = _as_str(sentence)
    if not question.strip() or not sentence.strip():
        return False
    try:
        q = clean_text(question).lower()
        s = clean_text(sentence).lower()

        q_self = any(v in q for v in _SELF_VERBS) or any(m in q for m in _SELF_MARKERS)
        if not q_self:
            return False

        if not _EMPLOYER_RE.search(s):
            return False
        if not _MODAL_RE.search(s):
            return False
        if not _ACTION_RE.search(s):
            return False
        return True
    except Exception:
        return False


# --- 9. Проверка атрибуции --------------------------------------------------

def _normalize_for_shingles(text: str) -> list[str]:
    """clean_text + lower + без пунктуации -> список слов."""
    s = clean_text(text).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.split() if s else []


def _shingles(words: list[str], size: int) -> set[tuple[str, ...]]:
    if len(words) < size:
        return set()
    return {tuple(words[i:i + size]) for i in range(len(words) - size + 1)}


def attribution_ok(sentence: str, source_text: str, min_overlap: float = 0.75) -> bool:
    """Проверяет, что предложение реально есть в тексте источника."""
    sentence = _as_str(sentence)
    source_text = _as_str(source_text)
    if not sentence.strip() or not source_text.strip():
        return False
    try:
        s_words = _normalize_for_shingles(sentence)
        src_words = _normalize_for_shingles(source_text)
        if not s_words or not src_words:
            return False

        size = 5 if len(s_words) >= 5 else 3
        s_sh = _shingles(s_words, size)
        if not s_sh:
            # Слишком короткое предложение — сравниваем по словам.
            common = len(set(s_words) & set(src_words))
            return (common / len(set(s_words))) >= min_overlap
        src_sh = _shingles(src_words, size)
        found = sum(1 for sh in s_sh if sh in src_sh)
        overlap = found / len(s_sh)
        return overlap >= float(min_overlap)
    except Exception:
        return False


# --- 10. Дедупликация предложений ------------------------------------------

def dedupe_sentences(sentences: list[str]) -> list[str]:
    """Удаляет дубли по нормализованным первым 80 символам, сохраняя порядок."""
    if not sentences:
        return []
    result: list[str] = []
    seen: set[str] = set()
    try:
        for item in sentences:
            if item is None:
                continue
            text = _as_str(item)
            if not text.strip():
                continue
            key = clean_text(text).lower()[:80]
            if key in seen:
                continue
            seen.add(key)
            result.append(text)
        return result
    except Exception:
        return result


# --- 11. Перечисление -------------------------------------------------------

_PREDICATE_RE = re.compile(
    r"\b(?:производится|выплачивается|устанавливается|оформляется|направляется|"
    r"предоставляется|составляет|является|вправе|обязан\w*)\b"
)


def is_enumeration(sentence: str) -> bool:
    """True для нумерованных перечней и длинных списков через «;»."""
    sentence = _as_str(sentence)
    if not sentence.strip():
        return False
    try:
        s = clean_text(sentence)
        # «27. ... 28. ... 29. ...»
        if len(re.findall(r"(?<![\d.])\d{1,3}\.\s", s)) >= 3:
            return True
        # Длинный список через «;» без сказуемого.
        if s.count(";") >= 4 and not _PREDICATE_RE.search(s.lower()):
            return True
        return False
    except Exception:
        return False


# --- 12. Каталог ссылок -----------------------------------------------------

def is_catalog(text: str) -> bool:
    """True, если текст похож на каталог ссылок/эндпоинтов."""
    text = _as_str(text)
    if not text.strip():
        return False
    try:
        low = text.lower()
        if low.count("http") >= 3:
            return True
        if low.count("endpoint-") >= 2:
            return True
        return False
    except Exception:
        return False


# --- 13. Обрезка по предложениям -------------------------------------------

# Сокращения, после которых точка не завершает предложение.
_ABBREV = (
    "п", "пп", "руб", "рис", "г", "гг", "др", "т", "им", "см", "тыс", "млн",
    "млрд", "проц", "ст", "ч", "к", "н", "ул", "обл", "стр", "ср", "гл",
    "подп", "прим", "ред", "напр", "англ", "нем", "д", "кв", "корп", "лит",
)
_ABBREV_RE = re.compile(
    r"(?<![А-Яа-яЁёA-Za-z])(" + "|".join(sorted(_ABBREV, key=len, reverse=True)) + r")\."
)
_INITIAL_RE = re.compile(r"(?<![А-Яа-яЁёA-Za-z])([А-ЯЁA-Z])\.")
_SENT_SPLIT_RE = re.compile(r"[^.!?…]*[.!?…]+|[^.!?…]+$")


def _split_sentences(text: str) -> list[str]:
    """Разбивает текст на предложения, не ломая сокращения и инициалы."""
    s = re.sub(r"\s+", " ", text).strip()
    if not s:
        return []
    # Прячем точки внутри чисел (5.12, 2.3.16, 01.01.2020).
    s = re.sub(r"(?<=\d)\.(?=\d)", "\x00", s)
    # Прячем точку после номера пункта в начале фрагмента («27. заявление»).
    s = re.sub(r"(?<![\w])(\d{1,3})\.(?=\s)", lambda m: m.group(1) + "\x00", s)
    # Прячем точки сокращений и инициалов.
    s = _ABBREV_RE.sub(lambda m: m.group(1) + "\x00", s)
    s = _INITIAL_RE.sub(lambda m: m.group(1) + "\x00", s)
    parts = [p.strip() for p in _SENT_SPLIT_RE.findall(s)]
    out = []
    for p in parts:
        p = p.replace("\x00", ".").strip()
        if p:
            out.append(p)
    return out


def truncate_sentences(text: str, max_sentences: int = 3) -> str:
    """Возвращает первые max_sentences предложений, склеенных пробелом."""
    text = _as_str(text)
    if not text.strip():
        return ""
    try:
        limit = int(max_sentences)
    except Exception:
        limit = 3
    if limit <= 0:
        return ""
    try:
        sentences = _split_sentences(text)
        return " ".join(sentences[:limit]).strip()
    except Exception:
        return ""
