# src/ragkb/search/ngrams.py
"""Вторая нога: BM25 по символьным n-граммам — работает без моделей, устойчива к опечаткам."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from ragkb.normalize import clean_text

# 4-граммы: на корпусе 1809 фрагментов 79 тысяч уникальных, морфология перекрывается.
N = 4
# Ниже классического 0.75: n-граммы почти не повторяются внутри фрагмента.
K1 = 1.4
B = 0.4
# Доля граммов вопроса, которая должна найтись во фрагменте: иначе «фотосинтез» ловит
# случайные четырёхбуквенные совпадения в кириллическом тексте.
MIN_GRAM_SHARE = 0.35


def grams(text: str, n: int = N) -> Counter:
    """Счётчик символьных n-грамм без пробелов и пунктуации: «не менее» -> «неменее»."""
    flat = "".join(ch for ch in clean_text(text).lower() if ch.isalnum())
    return Counter(flat[start:start + n] for start in range(len(flat) - n + 1))


@dataclass(slots=True)
class NgramIndex:
    """Обратный индекс по n-граммам: грамм -> [(позиция фрагмента, частота)]."""

    postings: dict[str, list[tuple[int, int]]]
    lengths: list[int]
    avg_len: float
    size: int

    @classmethod
    def build(cls, texts: list[str], n: int = N) -> "NgramIndex":
        """Строит индекс по текстам фрагментов за один проход."""
        postings: dict[str, list[tuple[int, int]]] = {}
        lengths: list[int] = []
        for position, text in enumerate(texts):
            counts = grams(text, n)
            lengths.append(sum(counts.values()))
            for gram, frequency in counts.items():
                postings.setdefault(gram, []).append((position, frequency))
        return cls(postings=postings, lengths=lengths,
                   avg_len=max(1.0, sum(lengths) / max(1, len(lengths))), size=len(texts))

    def scores(self, query: str) -> dict[int, float]:
        """BM25 по фрагментам, где нашлось не меньше MIN_GRAM_SHARE граммов вопроса."""
        query_grams = list(grams(query).keys())
        if not query_grams:
            return {}
        scored: dict[int, float] = {}
        found: Counter = Counter()
        for gram in query_grams:
            postings = self.postings.get(gram)
            if not postings:
                continue
            weight = math.log(1 + (self.size - len(postings) + 0.5) / (len(postings) + 0.5))
            for position, frequency in postings:
                norm = 1 - B + B * self.lengths[position] / self.avg_len
                scored[position] = scored.get(position, 0.0) + weight * frequency * (K1 + 1) / (frequency + K1 * norm)
                found[position] += 1
        allowed = max(1, math.ceil(MIN_GRAM_SHARE * len(query_grams)))
        return {position: value for position, value in scored.items() if found[position] >= allowed}

    def rank(self, query: str, pool: int) -> list[int]:
        """Позиции фрагментов по убыванию BM25."""
        scored = self.scores(query)
        ordered = sorted(scored.items(), key=lambda item: (-item[1], item[0]))
        return [position for position, _value in ordered[:pool]]
