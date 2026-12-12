# src/ragkb/search/engine.py
"""Движок поиска: две ноги, слияние RRF и цитаты; режимы сравниваются на одних вопросах."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ragkb.search.lexical import Hit, LexicalIndex, Query, diagnose
from ragkb.search.ngrams import NgramIndex

# K в RRF: сглаживает хвост длинной выдачи, при 60 веса первых мест почти равны.
RRF_K = 60
# Сколько кандидатов забирать у каждой ноги до слияния.
POOL = 50

MODES = ("bm25", "ngram", "hybrid")


def fuse(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """Слияние RRF: сумма 1/(k+место) по всем ногам, где встретился фрагмент."""
    total: dict[int, float] = {}
    for ranking in rankings:
        for position, index in enumerate(ranking):
            total[index] = total.get(index, 0.0) + 1.0 / (k + position + 1)
    return total


@dataclass(slots=True)
class Ranking:
    """Результат ранжирования: разбор вопроса, порядок фрагментов и их счёт."""

    query: Query
    positions: list[int]
    scores: dict[int, float]
    parts: dict[int, dict[str, float]] = field(default_factory=dict)


@dataclass(slots=True)
class SearchEngine:
    """Индекс фрагментов и две ноги ранжирования над ним."""

    lexical: LexicalIndex
    ngram: NgramIndex
    load_s: float = 0.0

    @classmethod
    def load(cls, chunks_path: str) -> "SearchEngine":
        """Готовит обе ноги по одному и тому же файлу фрагментов."""
        started = time.perf_counter()
        lexical = LexicalIndex.load(chunks_path)
        # Заголовочный путь входит в обе ноги одинаково: название документа — часть фрагмента.
        ngram = NgramIndex.build([(row.get("breadcrumb") or "") + "\n" + row.get("text", "")
                                  for row in lexical.chunks])
        return cls(lexical=lexical, ngram=ngram, load_s=time.perf_counter() - started)

    @property
    def size(self) -> int:
        """Число фрагментов в индексе."""
        return self.lexical.size

    @property
    def chunks(self) -> list[dict[str, Any]]:
        """Строки фрагментов в порядке индекса."""
        return self.lexical.chunks

    def rank(self, question: str, mode: str = "bm25", pool: int = POOL,
             expand: bool = False) -> Ranking:
        """Ранжирует фрагменты по вопросу; expand добавляет синонимы темы в счёт."""
        if mode not in MODES:
            raise ValueError(f"неизвестный режим {mode!r}, есть {', '.join(MODES)}")
        query = self.lexical.describe(question)
        if mode == "ngram":
            scored = self.ngram.scores(question)
            ordered = sorted(scored, key=lambda position: (-scored[position], position))[:pool]
            return Ranking(query=query, positions=ordered, scores=scored)
        lexical = self._lexical_ranking(query, pool, expand)
        if mode == "bm25":
            return lexical
        # Гибрид: счёт — вес RRF, поэтому числа между режимами не сравнимы, только порядок.
        fused = fuse([lexical.positions, self.ngram.rank(question, pool)])
        ordered = [position for position, _weight
                   in sorted(fused.items(), key=lambda item: (-item[1], item[0]))][:pool]
        return Ranking(query=query, positions=ordered, scores=fused)

    def _lexical_ranking(self, query: Query, pool: int, expand: bool = False) -> Ranking:
        """BM25 по всем фрагментам: счёт и расшифровка вклада каждого слова."""
        if not query.terms:
            return Ranking(query=query, positions=[], scores={})
        # Синонимы входят с пониженным весом: решают ничьи, но не подменяют слово вопроса.
        scores, parts = self.lexical.bm25(query.terms, query.extras if expand else None)
        positions = self.lexical.rank(query, pool, scores, expand=expand)
        return Ranking(query=query, positions=positions,
                       scores={position: scores[position] for position in positions},
                       parts={position: parts[position] for position in positions})

    def search(self, question: str, mode: str = "bm25", k: int = 5,
               pool: int = POOL) -> tuple[Query, list[Hit], list[int]]:
        """Лучшие k фрагментов вместе с разбором вопроса и полной выдачей до pool."""
        ranking = self.rank(question, mode, pool)
        hits = [self.lexical.hit(ranking.query, position, ranking.scores[position],
                                 ranking.parts.get(position, {}))
                for position in ranking.positions[:k]]
        return ranking.query, hits, ranking.positions

    def diagnose(self, ranking: Ranking, hits: list[Hit]) -> tuple[bool, str]:
        """Вердикт «есть ли ответ в базе»."""
        return diagnose(ranking.query, hits)
