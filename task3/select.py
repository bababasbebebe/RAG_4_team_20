from __future__ import annotations
from dataclasses import dataclass, field
import re


@dataclass
class Sentence:
    doc_id: str
    text: str
    hit_rank: int
    score: float = 0.0
    reason: str = ""


@dataclass
class SelectionResult:
    ok: bool
    sentences: list[Sentence]
    question_type: str
    rejected: list[str]
    doc_id: str | None = None


_STOP = set("""какие сколько нужно можно какой какая какие есть для чтобы этого также быть был была были было если когда после перед через который которая которые весь все всё при или чем что как где кто его её их мне нам вам вас там тут уже ещё еще очень более менее надо должен должна должны может могут эта этот эти того тоже себе себя весь вся""".split())

_TERM_RE = re.compile(r"[а-яёa-z0-9]{4,}", re.I)

_ABBR = ("п", "пп", "т.д", "т.е", "руб", "коп", "г", "гг", "т.п", "им", "др", "пр", "см", "рис", "стр", "табл", "№", "ал")
_ABBR_RE = re.compile(r"(?<![а-яёa-z0-9])(?:" + "|".join(sorted((re.escape(a) for a in _ABBR), key=len, reverse=True)) + r")\.", re.I)
_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z0-9«\"(])")
_MARK_RE = re.compile(r"(?:^|\s)\d{1,2}\.\d{1,2}\.")
_MARK_SPLIT = re.compile(r"(?=\d{1,2}\.\d{1,2}\.?\s)")

_COUNT_RE = re.compile(r"\b(скольк\w*|за\s+скольк\w*|в\s+какой\s+срок|какой\s+размер|какие\s+суммы|какая\s+сумма|лимит\w*|размер\w*|периодичност\w*|длительност\w*|во\s+сколько)\b", re.I)
_LIST_RE = re.compile(r"\b(какие|перечислите|список|перечень)\b", re.I)

_NUM = re.compile(r"\b(?:\d[\d\s.,]*|один|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|сто|полтора|полгода)\b", re.I)
_UNIT = re.compile(r"\b(?:дн\w*|день|рабоч\w*\s+д\w+|календарн\w*|месяц\w*|год\w*|лет|руб\w*|₽|час\w*|процент\w*|%)\b", re.I)


def query_terms(question: str) -> list[str]:
    out: list[str] = []
    for t in _TERM_RE.findall(question or ""):
        t = t.lower()
        if t in _STOP or t in out:
            continue
        out.append(t)
    return out


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text or ""):
        para = para.strip()
        if not para:
            continue
        paras = [para]
        if _MARK_RE.search(para):
            parts = [p.strip() for p in _MARK_SPLIT.split(para) if p.strip()]
            if len(parts) > 1:
                paras = parts
        for p in paras:
            ph = _ABBR_RE.sub(lambda m: m.group(0) + "\x00", p)
            for s in _SPLIT_RE.split(ph):
                s = s.replace("\x00", "").strip()
                if len(s) >= 15:
                    out.append(s)
    return out


def detect_type(question: str) -> str:
    q = question or ""
    if _COUNT_RE.search(q):
        return "count"
    if _LIST_RE.search(q):
        return "list"
    return "other"


def number_unit_ok(sentence: str) -> bool:
    nums = [(m.start(), m.end()) for m in _NUM.finditer(sentence)]
    if not nums:
        return False
    units = [(m.start(), m.end()) for m in _UNIT.finditer(sentence)]
    if not units:
        return False
    for ns, ne in nums:
        for us, ue in units:
            if us >= ne:
                gap = sentence[ne:us]
            elif ns >= ue:
                gap = sentence[ue:ns]
            else:
                continue
            if len(re.findall(r"\S+", gap)) <= 5:
                return True
    return False


def is_enumeration(sentence: str) -> bool:
    return len(re.findall(r"\b\d{1,3}\.", sentence)) >= 3 or sentence.count(";") >= 4


def is_catalog(text: str) -> bool:
    low = (text or "").lower()
    return low.count("http") >= 3 or low.count("endpoint-") >= 3


def _get(hit, name, default=None):
    if isinstance(hit, dict):
        if name == "text":
            if hit.get("text") is not None:
                return hit.get("text")
            return hit.get("excerpt", default)
        return hit.get(name, default)
    if name == "text":
        v = getattr(hit, "text", None)
        if v is not None:
            return v
        return getattr(hit, "excerpt", default)
    return getattr(hit, name, default)


def _norm(s: str) -> str:
    s = re.sub(r"[^а-яёa-z0-9 ]", "", (s or "").lower())
    return re.sub(r"\s+", " ", s).strip()


RARE_MIN = 0.34
MAX_HITS = 10


def _sentence_candidates(question, hits, rejected):
    """Return (per_doc, rank1_doc). per_doc: {doc_id: [(score, rank, Sentence), ...]}"""
    qt = detect_type(question)
    terms = query_terms(question)
    per_doc: dict[str, list] = {}
    rank1_doc = None
    for i, hit in enumerate(hits):
        doc_id = str(_get(hit, "doc_id", "") or "")
        text = str(_get(hit, "text", "") or "")
        if not doc_id:
            continue
        rank = int(_get(hit, "rank", i + 1) or (i + 1))
        if rank1_doc is None:
            rank1_doc = doc_id
        if not text:
            continue
        if is_catalog(text):
            rejected.append("catalog")
            continue
        url_pen = 1.0 if text.lower().count("http") >= 2 else 0.0
        for sent in split_sentences(text):
            if is_enumeration(sent):
                rejected.append("enumeration")
                continue
            body = sent.lower()
            matched = [t for t in terms if t[:4] in body]
            if qt == "count":
                if not (number_unit_ok(sent) and matched):
                    rejected.append("no_number_unit")
                    continue
                reason = "number_unit"
            elif qt == "list":
                if len(matched) < 2:
                    rejected.append("weak_terms")
                    continue
                reason = "term_match"
            else:
                if not matched:
                    rejected.append("weak_terms")
                    continue
                reason = "term_match"
            score = (1.0 * len(matched)
                     + 0.5 * (len(matched) / max(1, len(terms)))
                     - 0.02 * (min(len(sent), 2000) / 100.0)
                     - 0.05 * rank)
            score -= url_pen
            if "http" in body:
                score -= 0.8
            if reason == "number_unit":
                score += 0.6
            per_doc.setdefault(doc_id, []).append(
                (score, rank, Sentence(doc_id, sent, rank, score, reason)))
    return per_doc, rank1_doc


def _doc_score(cands) -> float:
    """Document confidence = sum of its two best sentence scores (0.0 if none)."""
    scores = sorted((c[0] for c in (cands or [])), reverse=True)
    return sum(scores[:2])


def _dedup(cands, rejected):
    seen: set[str] = set()
    uniq = []
    for c in sorted(cands, key=lambda x: -x[0]):
        key = _norm(c[2].text)[:80]
        if key in seen:
            rejected.append("duplicate")
            continue
        seen.add(key)
        uniq.append(c)
    return uniq


def select_answer(question: str, hits: list, max_sentences: int = 3,
                  multi_doc: bool = False) -> SelectionResult:
    qt = detect_type(question)
    terms = query_terms(question)
    rejected: list[str] = []
    hits = list(hits or [])[:MAX_HITS]

    if not hits:
        return SelectionResult(False, [], qt, ["no_hits"], None)

    # --- gate: coverage of question terms across the whole retrieved set
    alltext = " ".join(str(_get(h, "text", "") or "").lower() for h in hits)
    matched_terms = [t for t in terms if t[:4] in alltext]
    coverage = len(matched_terms) / max(1, len(terms))
    if coverage < RARE_MIN:
        return SelectionResult(False, [], qt, ["low_coverage"], None)
    if qt == "list" and len(matched_terms) < 2:
        return SelectionResult(False, [], qt, ["weak_terms"], None)

    per_doc, rank1_doc = _sentence_candidates(question, hits, rejected)

    # --- document choice: rank-1 starts as winner; switching allowed for ALL
    #     question types when another doc is clearly better (+0.6 margin),
    #     plus the count-type rule: prefer a doc that has a number+unit sentence
    winner = None
    if rank1_doc and per_doc.get(rank1_doc):
        winner = rank1_doc
    if qt == "count":
        cands = [(d, v) for d, v in per_doc.items()
                 if d != rank1_doc and any(c[2].reason == "number_unit" for c in v)]
        if cands and (winner is None or not any(c[2].reason == "number_unit" for c in per_doc.get(winner, []))):
            winner = max(cands, key=lambda kv: _doc_score(kv[1]))[0]
            rejected.append("doc_switch:no_number_in_rank1")
    if winner:
        best_w = _doc_score(per_doc.get(winner)) if per_doc.get(winner) else None
        alts = [(d, _doc_score(v)) for d, v in per_doc.items() if d != winner and v]
        if best_w is not None and alts:
            d_best, s_best = max(alts, key=lambda kv: kv[1])
            if s_best >= best_w + 0.6:
                winner = d_best
                rejected.append("doc_switch:score_margin")
    if not winner:
        return SelectionResult(False, [], qt, rejected[:30], None)

    if multi_doc:
        order = [winner] + [d for d in per_doc if d != winner]
        picked = []
        for d in order[:3]:
            best = _dedup(per_doc[d], rejected)
            if best:
                picked.append(best[0])
        return SelectionResult(True, [c[2] for c in picked], qt, rejected[:30], winner)

    uniq = _dedup(per_doc[winner], rejected)
    if not uniq:
        return SelectionResult(False, [], qt, rejected[:30], winner)
    for d in per_doc:
        if d != winner:
            rejected.append("other_doc")
    picked = uniq[:max_sentences]
    picked.sort(key=lambda c: (c[1], c[2].text))
    return SelectionResult(True, [c[2] for c in picked], qt, rejected[:30], winner)

if __name__ == "__main__":
    assert query_terms("За сколько дней заявление об увольнении?") == ["дней", "заявление", "увольнении"]
    assert detect_type("сколько дней отпуск") == "count" and detect_type("какие документы") == "list" and detect_type("пароль") == "other"
    assert number_unit_ok("не позднее, чем за 14 дней до даты") and not number_unit_ok("заявление об увольнении")
    assert is_enumeration("1. а; 2. б; 3. в;") and not is_enumeration("обычное предложение без списка")
    s = split_sentences("Согласно рис. 1 настоящее положение применяется. Далее идет второе предложение.")
    assert len(s) == 2 and s[0].startswith("Согласно рис. 1"), s
    r = select_answer("за сколько дней заявление об увольнении", [{"doc_id": "A-HR-009", "rank": 2, "text": "2.3.2. Заявление оформляется в личном кабинете и направляется в Кадровую службу не позднее, чем за 14 дней, до даты предполагаемого увольнения."}])
    assert r.ok and r.doc_id == "A-HR-009" and r.question_type == "count"
    print("self-test OK")
