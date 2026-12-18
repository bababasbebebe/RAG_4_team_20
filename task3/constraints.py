import re
import unicodedata
from dataclasses import dataclass


@dataclass
class Constraint:
    number: str
    unit: str
    polarity: str
    text: str
    span: tuple[int, int]


@dataclass
class CheckResult:
    ok: bool
    reason: str
    polarity: str | None
    number: str | None


# --- Основные регэкспы -----------------------------------------------------

_NUMBER_RE = r"(?:\d{1,2}:\d{2}|\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:,\d+)?|\d+(?:,\d+)?)"

_UNIT_PATTERNS = (
    r"рабочих\s+дней",
    r"рабочих\s+дня",
    r"календарных\s+дней",
    r"дней",
    r"дня",
    r"день",
    r"месяцев",
    r"месяца",
    r"месяц",
    r"рублей",
    r"рубля",
    r"руб",
    r"часов",
    r"часа",
    r"час",
    r"символов",
    r"символа",
    r"символ",
    r"минут",
    r"минуты",
    r"минута",
    r"лет",
    r"года",
    r"год",
)
_UNIT_RE = r"(?:" + "|".join(_UNIT_PATTERNS) + r")(?![а-яёa-z])"

# Порядок: более длинные/частные варианты раньше коротких.
_POLARITY_ALTERNATIVES: tuple[tuple[str, str], ...] = (
    # max
    ("max", r"не\s+более(?:\s*,?\s*чем)?"),
    ("max", r"не\s+должен\s+превышать"),
    ("max", r"не\s+должна\s+превышать"),
    ("max", r"не\s+превышает"),
    ("max", r"не\s+позднее(?:\s*,?\s*чем)?(?:\s+за)?"),
    ("max", r"в\s+срок\s+до"),
    ("max", r"максимум"),
    ("max", r"максимально"),
    ("max", r"до"),
    # min
    ("min", r"не\s+менее(?:\s*,?\s*чем)?"),
    ("min", r"не\s+меньше"),
    ("min", r"как\s+минимум"),
    ("min", r"минимум"),
    ("min", r"начиная\s+с"),
    ("min", r"от"),
    # exact
    ("exact", r"в\s+течение"),
    ("exact", r"через"),
    ("exact", r"ровно"),
)
_POLARITY_RE = r"(?:" + "|".join(pat for _, pat in _POLARITY_ALTERNATIVES) + r")"

_CONSTRAINT_RE = re.compile(
    rf"(?<![а-яёa-z])(?P<polarity>{_POLARITY_RE})(?![а-яёa-z])"
    rf"\s+(?P<number>{_NUMBER_RE})(?!\d)"
    rf"(?:\s*(?P<unit>{_UNIT_RE}))?",
    re.IGNORECASE,
)

_ITEM_NUMBER_RE = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s+", re.MULTILINE)

_STOP_WORDS = {
    w.replace("ё", "е")
    for w in (
        "после",
        "необходимо",
        "нужно",
        "немедленно",
        "выполнить",
        "произвести",
        "его",
        "её",
        "это",
        "для",
        "чтобы",
        "должен",
        "должна",
        "быть",
        "и",
        "в",
        "на",
        "не",
    )
}


def _fold_for_matching(text: str) -> str:
    """Lower/upper-case is handled by re.IGNORECASE; this folds ё to е."""
    return text.replace("ё", "е").replace("Ё", "Е")


def _mask_item_numbers(text: str) -> str:
    """Replace leading item numbers with spaces, preserving offsets."""
    return _ITEM_NUMBER_RE.sub(lambda m: " " * len(m.group(0)), text)


def _classify_polarity(phrase: str) -> str:
    normalized = re.sub(r"\s*,\s*", " ", phrase.strip().lower())
    normalized = re.sub(r"\s+", " ", normalized)
    for polarity, pattern in _POLARITY_ALTERNATIVES:
        if re.fullmatch(pattern, normalized, re.IGNORECASE):
            return polarity
    # Fallback is unreachable for matches produced by _CONSTRAINT_RE.
    if normalized.startswith("не ") and any(
        marker in normalized for marker in ("более", "больше", "превышает", "позднее")
    ):
        return "max"
    if normalized.startswith("не ") or "менее" in normalized or "минимум" in normalized:
        return "min"
    return "exact"


def _normalize_unit(unit: str | None) -> str:
    if not unit:
        return ""
    return re.sub(r"\s+", " ", unit.strip().lower().replace("ё", "е"))


def _normalize_number(number: str) -> str:
    return number.replace(" ", "").replace("\u00a0", "").replace("\u202f", "")


def extract_constraints(text: str) -> list[Constraint]:
    """Extract number/unit/polarity constraints from *text*."""
    if not text:
        return []

    scan_text = _mask_item_numbers(_fold_for_matching(text))
    constraints: list[Constraint] = []

    for match in _CONSTRAINT_RE.finditer(scan_text):
        start, end = match.span()
        polarity = _classify_polarity(match.group("polarity"))
        number = _normalize_number(match.group("number"))
        unit = _normalize_unit(match.group("unit"))
        constraints.append(
            Constraint(
                number=number,
                unit=unit,
                polarity=polarity,
                text=text[start:end],
                span=(start, end),
            )
        )

    return constraints


def check_statement(statement: str, source_text: str) -> CheckResult:
    """Check statement constraints against the source text."""
    statement_constraints = extract_constraints(statement)
    if not statement_constraints:
        return CheckResult(True, "no_constraint", None, None)

    source_constraints = extract_constraints(source_text)
    source_by_key: dict[tuple[str, str], list[Constraint]] = {}
    for constraint in source_constraints:
        source_by_key.setdefault((constraint.number, constraint.unit), []).append(constraint)

    for constraint in statement_constraints:
        key = (constraint.number, constraint.unit)
        matches = source_by_key.get(key)
        if not matches:
            return CheckResult(False, "number_not_in_source", constraint.polarity, constraint.number)

        if not any(item.polarity == constraint.polarity for item in matches):
            # Report the source polarity that was contradicted.
            return CheckResult(False, "polarity_flipped", matches[0].polarity, constraint.number)

    first = statement_constraints[0]
    return CheckResult(True, "ok", first.polarity, first.number)


def is_tautology(statement: str) -> bool:
    """Detect statements that repeat the same significant stem."""
    normalized = unicodedata.normalize("NFC", statement).lower().replace("ё", "е")
    all_words = re.findall(r"[a-zа-я]+", normalized)
    significant = [word for word in all_words if word not in _STOP_WORDS]

    if not significant or len(significant) > 4:
        return False

    sentence = " ".join(all_words)
    for word in significant:
        if len(word) < 4:
            continue

        prefix5 = word[:5]
        if sentence.count(prefix5) >= 2:
            return True

        # Russian inflections may differ in the fifth character (смены/смену).
        prefix4 = word[:4]
        if len(prefix4) >= 4 and sentence.count(prefix4) >= 2:
            return True

    return False


def filter_statements(statements: list[str], source_text: str) -> tuple[list[str], list[dict]]:
    """Split statements into passed and rejected ones."""
    passed: list[str] = []
    rejected: list[dict] = []

    for statement in statements:
        if is_tautology(statement):
            rejected.append({"statement": statement, "reason": "tautology"})
            continue

        result = check_statement(statement, source_text)
        if not result.ok:
            rejected.append({"statement": statement, "reason": result.reason})
            continue

        passed.append(statement)

    return passed, rejected
