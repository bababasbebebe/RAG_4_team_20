# src/ragkb/external/base.py
"""Контракт внешнего источника, ответы и статусы, без исключений наружу."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# ok, disabled, unavailable, timeout совпадают со статусами контракта /ask.
# empty (статей нет) и not_needed (наружу не ходили) - внутренние: слой ответа сам
# решает, как их показать в external_source.status.
SourceStatus = Literal["ok", "unavailable", "timeout", "disabled", "not_needed", "empty"]


@dataclass(slots=True)
class ExternalPassage:
    """Найденный во внешнем источнике фрагмент статьи."""

    source: str
    title: str
    text: str
    url: str
    lang: str = ""
    score: float = 0.0

    def to_dict(self) -> dict:
        """Представление для журнала и API."""
        return {
            "source": self.source,
            "title": self.title,
            "url": self.url,
            "lang": self.lang,
            "score": round(self.score, 4),
            "text": self.text,
        }


@dataclass(slots=True)
class ExternalStatus:
    """Итог обращения к внешнему источнику: всегда возвращается, никогда не бросается."""

    status: SourceStatus
    provider: str = ""
    detail: str = ""
    latency_ms: int = 0
    attempts: int = 0
    passages: list[ExternalPassage] = field(default_factory=list)
    # Лучшая релевантность и её словесная оценка: «хватает ли данных» решает вызывающий код.
    confidence: float = 0.0
    confidence_label: str = ""
    # Каким запросом искали: видно на демо, почему вернулось именно это.
    query_used: str = ""

    def to_dict(self) -> dict:
        """Один объект на вопрос — то, что получает слой ответа."""
        return {
            "status": self.status,
            "provider": self.provider,
            "detail": self.detail,
            "latency_ms": self.latency_ms,
            "attempts": self.attempts,
            "confidence": round(self.confidence, 3),
            "confidence_label": self.confidence_label,
            "query_used": self.query_used,
            "passages": [passage.to_dict() for passage in self.passages],
        }
