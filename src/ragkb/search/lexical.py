# src/ragkb/search/lexical.py
"""Лексическая нога: BM25 по основам слов, разбор вопроса и вердикт «есть ли ответ»."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ragkb.contracts import read_jsonl
from ragkb.search.text import (
    COMMON_DF_MIN,
    COMMON_DF_SHARE,
    LOCAL_COVERAGE,
    LOCAL_MIN_MATCHED,
    excerpt,
    query_terms,
    synonyms_of,
    variants_of,
)
from ragkb.tokenize import same_term, tokenize

# b ниже классического 0.75: фрагменты короткие и повторяют название документа.
K1 = 1.2
B = 0.6
# Меньше этого числа содержательных терминов вердикт ненадёжен, и это видно в выводе.
FEW_TERMS = 3
# Синоним темы весит меньше слова вопроса: «увольнение» подсказывает, но не подменяет его.
SYNONYM_WEIGHT = 0.35


@dataclass(slots=True)
class Query:
    """Термины одного вопроса: чем проверяются фрагменты и чем ставится вердикт."""

    terms: list[str]
    checked: list[str]
    missing: list[str]
    distinctive: list[str]
    common: list[str]
    gate: list[str]
    extras: list[str] = field(default_factory=list)

    @property
    def search_terms(self) -> list[str]:
        """Чем ищется фрагмент: термины вопроса и проверенные синонимы."""
        return [*self.terms, *self.extras]

    @property
    def variants(self) -> dict[str, tuple[str, ...]]:
        """Для каждого термина — его синонимы по теме вопроса."""
        return {term: variants_of(term, self.extras) for term in self.terms}


@dataclass(slots=True)
class Hit:
    """Найденный фрагмент вместе с признаками для проверки глазами."""

    chunk: dict[str, Any]
    score: float
    coverage: float
    excerpt: str
    truncated: bool
    informational: bool
    title_only: bool
    matched: list[str]
    contributions: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Представление для машинного вывода."""
        return {
            "doc_id": self.chunk["doc_id"], "chunk_id": self.chunk.get("chunk_id"),
            "title": self.chunk.get("title"), "section": self.chunk.get("section") or "",
            "page": self.chunk.get("page"), "score": round(self.score, 3),
            "score_parts": {term: round(value, 3) for term, value in self.contributions.items()},
            "coverage": round(self.coverage, 3), "excerpt": self.excerpt,
            "truncated": self.truncated, "informational": self.informational,
            "title_only": self.title_only, "matched_terms": self.matched,
        }


@dataclass(slots=True)
class LexicalIndex:
    """BM25 в памяти по файлу фрагментов, который отдаёт подготовка данных."""

    chunks: list[dict[str, Any]]
    term_freq: list[Counter]
    doc_freq: Counter
    doc_len: list[int]
    avg_len: float
    exact_tokens: list[set[str]] = field(default_factory=list)
    prefix5: list[set[str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Готовит быстрые проверки «слово есть во фрагменте» по основам."""
        for counts in self.term_freq:
            self.exact_tokens.append({token for token in counts if len(token) < 5})
            self.prefix5.append({token[:5] for token in counts if len(token) >= 5})

    @classmethod
    def load(cls, chunks_path: str) -> "LexicalIndex":
        """Строит индекс из <корпус>/index/chunks.jsonl."""
        rows = read_jsonl(str(chunks_path))
        if not rows:
            raise ValueError(f"no chunks in {chunks_path}")
        term_freq = [
            Counter(tokenize((row.get("breadcrumb") or "") + "\n" + row.get("text", ""))) for row in rows
        ]
        doc_freq: Counter = Counter()
        for counts in term_freq:
            doc_freq.update(counts.keys())
        lengths = [sum(counts.values()) for counts in term_freq]
        return cls(chunks=rows, term_freq=term_freq, doc_freq=doc_freq, doc_len=lengths,
                   avg_len=max(1.0, sum(lengths) / len(lengths)))

    @property
    def size(self) -> int:
        """Число фрагментов в индексе."""
        return len(self.chunks)

    def idf(self, term: str) -> float:
        """BM25 IDF, всегда положительный."""
        df = self.doc_freq.get(term, 0)
        return math.log(1 + (self.size - df + 0.5) / (df + 0.5))

    def df(self, term: str) -> float:
        """Число фрагментов с термином: мера ходовой формы для выбора синонима."""
        return float(self.doc_freq.get(term, 0))

    def is_common(self, term: str) -> bool:
        """Слово настолько частое в корпусе, что не различает документы."""
        return self.doc_freq.get(term, 0) > max(COMMON_DF_MIN, COMMON_DF_SHARE * self.size)

    def present(self, position: int, term: str) -> bool:
        """Есть ли термин во фрагменте, включая близкие словоформы."""
        if term in self.exact_tokens[position]:
            return True
        return len(term) >= 5 and term[:5] in self.prefix5[position]

    def describe(self, question: str) -> Query:
        """Разбирает вопрос: что есть в корпусе, что редкое, что общее, чем расширить."""
        terms = query_terms(question)
        # Слово, которого в корпусе нет, получает максимальный IDF, но вердикт не решает.
        checked = [term for term in terms if self.doc_freq.get(term, 0) > 0]
        # Синонимы берём только для терминов, которые в корпусе есть: иначе поиск теряет опору.
        # Из темы предпочитаем ходовые формы: «расторгнуть» в приказах почти не встречается.
        extras = [extra for extra in synonyms_of(checked, score_of=self.df)
                  if self.doc_freq.get(extra, 0) > 0]
        return Query(terms=terms, checked=checked,
                     missing=[term for term in terms if term not in checked],
                     distinctive=[term for term in terms if not self.is_common(term)],
                     common=[term for term in terms if self.is_common(term)],
                     gate=[term for term in terms
                           if not self.is_common(term) and self.doc_freq.get(term, 0) > 0],
                     extras=extras)

    def bm25(self, terms: list[str], extras: list[str] | None = None) -> tuple[list[float], list[dict[str, float]]]:
        """BM25 по всем фрагментам сразу вместе с вкладом каждого слова.

        extras — синонимы темы: входят с весом SYNONYM_WEIGHT, поэтому решают ничьи,
        но не сдвигают фрагмент, где встретилось само слово вопроса.
        """
        weights = {term: self.idf(term) for term in terms}
        weights.update({extra: SYNONYM_WEIGHT * self.idf(extra) for extra in (extras or [])
                        if extra})
        scores: list[float] = []
        parts: list[dict[str, float]] = []
        for position, counts in enumerate(self.term_freq):
            norm = 1 - B + B * self.doc_len[position] / self.avg_len
            total = 0.0
            contribution: dict[str, float] = {}
            for term in [*terms, *(extras or [])]:
                frequency = counts.get(term, 0)
                if frequency:
                    value = weights[term] * frequency * (K1 + 1) / (frequency + K1 * norm)
                    contribution[term] = value
                    total += value
            scores.append(total)
            parts.append(contribution)
        return scores, parts

    def rank(self, query: Query, pool: int, scores: list[float] | None = None,
             expand: bool = False) -> list[int]:
        """Позиции фрагментов по убыванию BM25 с фильтром по редким словам вопроса."""
        if not query.terms:
            return []
        if scores is None:
            scores, _parts = self.bm25(query.search_terms if expand else query.terms)
        # Фильтр по распределению: фрагмент остаётся, только если содержит редкое слово
        # вопроса. Без него вопрос про футбол находил 361 фрагмент по слову «мир».
        keys = [0] * self.size
        for term in query.gate:
            # Совпадение синонима закрывает термин: «увольнение» отвечает на «уволиться».
            variants = variants_of(term, query.extras)
            for position in range(self.size):
                if any(self.present(position, variant) for variant in variants):
                    keys[position] += 1
        # Строгость вердикта применяется только на расширенном проходе: базовая выдача
        # (с ней сравнивается baseline) остаётся прежней.
        allowed = (min_matched(query) if expand
                   else max(1, math.ceil(LOCAL_COVERAGE * len(query.gate))))

        def kept(position: int) -> bool:
            """Прошёл ли фрагмент фильтр по редким словам."""
            return scores[position] > 0 and (not query.gate or keys[position] >= allowed)

        # Детерминированный порядок: показанный ряд не меняется между запусками.
        ranked = sorted((position for position in range(self.size) if kept(position)),
                        key=lambda i: (-scores[i], self.chunks[i]["doc_id"],
                                       self.chunks[i].get("chunk_id") or ""))
        return ranked[:pool]

    def hit(self, query: Query, position: int, score: float,
            contributions: dict[str, float]) -> Hit:
        """Собирает один Hit: цитата, покрытие вопроса и термин только в заголовке."""
        chunk = self.chunks[position]
        body = set(tokenize(chunk.get("text", "")))

        def present(term: str) -> bool:
            """Есть ли термин в теле: сам или его синоним по теме вопроса."""
            return any(same_term(variant, token)
                       for variant in variants_of(term, query.extras) for token in body)

        body_terms = [term for term in query.distinctive if present(term)]
        snippet, truncated, informational = excerpt(chunk.get("text", ""), query.search_terms)
        return Hit(
            chunk=chunk, score=score,
            coverage=len(body_terms) / max(1, len(query.distinctive)),
            excerpt=snippet, truncated=truncated, informational=informational,
            # Score считается и по заголовку, поэтому тело может не упоминать вопрос.
            title_only=not body_terms,
            matched=[term for term in query.terms if present(term)],
            contributions=contributions,
        )


def min_matched(query: Query) -> int:
    """Сколько терминов должно совпасть в одном фрагменте: доля, но не меньше двух."""
    if not query.gate:
        return 1
    by_share = math.ceil(LOCAL_COVERAGE * len(query.gate))
    # Один термин — не основание: вердикт ставится минимум по двум совпадениям.
    return min(max(LOCAL_MIN_MATCHED, by_share), len(query.gate))


def diagnose(query: Query, hits: list[Hit]) -> tuple[bool, str]:
    """Вердикт «есть ли ответ в базе» по разбору вопроса, без скрытого состояния."""
    if not query.checked and not query.missing:
        return False, "в вопросе не осталось содержательных терминов"
    if not query.checked:
        return False, f"ни одного слова вопроса нет в базе ({', '.join(query.missing)})"
    if not hits:
        return False, "ни один фрагмент не содержит редких слов вопроса"
    coverage_value = max((hit.coverage for hit in hits if not hit.title_only), default=0.0)
    if query.distinctive:
        needed = min_matched(query)
        parts = [f"покрытие {coverage_value:.2f} по {len(query.distinctive)} "
                 f"{_terms_plural(len(query.distinctive))} "
                 f"(нужно >= {LOCAL_COVERAGE:.2f} и не меньше {needed} совпавших)"]
    else:
        parts = [f"в вопросе только общие слова, покрытие {coverage_value:.2f} ничего не значит"]
    if query.gate and len(query.gate) < FEW_TERMS:
        parts.append(f"терминов всего {len(query.gate)}, совпадение может быть случайным")
    if query.missing:
        parts.append(f"нет в базе ни разу: {', '.join(query.missing)}")
    if query.common:
        parts.append(f"есть почти везде, не различают: {', '.join(query.common)}")
    if query.extras:
        parts.append(f"добавлено как синонимы: {', '.join(query.extras)}")
    best_matched = max((len(hit.matched) for hit in hits if not hit.title_only), default=0)
    enough = coverage_value >= LOCAL_COVERAGE and best_matched >= min_matched(query)
    return enough, ", ".join(parts)


def _terms_plural(count: int) -> str:
    """Дательный падеж: 1 термину, 2 терминам."""
    return "термину" if count % 10 == 1 and count % 100 != 11 else "терминам"
