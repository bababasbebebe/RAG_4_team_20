# src/ragkb/search/metrics.py
"""Метрики ранжирования и парный bootstrap: глубина считается в документах, а не в фрагментах."""

from __future__ import annotations

import math
import random
from typing import Any

METRICS = ("recall@1", "recall@3", "recall@5", "mrr", "ndcg")
DEPTHS = (1, 3, 5)


def ranked_docs(positions: list[int], chunks: list[dict[str, Any]], depth: int) -> list[str]:
    """Документы в порядке выдачи без повторов: второй фрагмент не двигает метрику."""
    unique: dict[str, None] = {}
    for position in positions:
        doc_id = chunks[position]["doc_id"]
        if doc_id not in unique:
            unique[doc_id] = None
        if len(unique) >= depth:
            break
    return list(unique)


def _dcg(ranked: list[str], gold: set[str]) -> float:
    """Дисконтированная сумма попаданий в выдаче."""
    return sum(1.0 / math.log2(position + 2)
               for position, doc in enumerate(ranked) if doc in gold)


def scores(ranked: list[str], gold: list[str]) -> dict[str, float]:
    """Метрики одного вопроса при неполной выдаче: nDCG считается по фактической длине."""
    wanted = set(gold)
    if not wanted:
        return {}
    first = next((position for position, doc in enumerate(ranked) if doc in wanted), None)
    ideal = sum(1.0 / math.log2(position + 2) for position in range(min(len(wanted), len(ranked))))
    values: dict[str, float] = {}
    for depth in DEPTHS:
        values[f"recall@{depth}"] = sum(1 for doc in wanted if doc in ranked[:depth]) / len(wanted)
    values["mrr"] = 1.0 / (first + 1) if first is not None else 0.0
    values["ndcg"] = _dcg(ranked, wanted) / ideal if ideal else 0.0
    return values


def bootstrap_ci(values: list[float], seed: int = 42, resamples: int = 1000) -> tuple[float, float]:
    """Доверительный интервал среднего: 1000 пересэмплирований с фиксированным seed."""
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(len(values))] for _ in values) / len(values)
                   for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def paired_ci(left: list[float], right: list[float], seed: int = 42,
              resamples: int = 1000) -> dict[str, float]:
    """Парная разница right-left: CI и доля пересэмплирований, где разница положительна."""
    if len(left) != len(right) or not left:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_positive": 0.0}
    rng = random.Random(seed)
    deltas = [b - a for a, b in zip(left, right)]
    observed = sum(deltas) / len(deltas)
    means = sorted(sum(deltas[rng.randrange(len(deltas))] for _ in deltas) / len(deltas)
                   for _ in range(resamples))
    positive = sum(1 for value in means if value > 0) / resamples
    return {"delta": round(observed, 4), "ci_low": round(means[int(0.025 * resamples)], 4),
            "ci_high": round(means[int(0.975 * resamples) - 1], 4),
            "p_positive": round(positive, 3)}
