# src/ragkb/display.py
"""Короткие подписи для консоли и отчётов: страница, число фрагментов, текст ошибки."""

from __future__ import annotations

import re
from typing import Any

WITH_URL = re.compile(r"with url: \S+")
CAUSED_BY = re.compile(r"\s*\(Caused by.*")


def page_label(page: Any) -> str:
    """Подпись страницы или прочерк, если её нет."""
    return f"стр. {page}" if isinstance(page, int) else "стр. —"


def fragments(count: int) -> str:
    """Слово «фрагмент» в нужном числе: 1 фрагмент, 2 фрагмента, 5 фрагментов."""
    if count % 10 == 1 and count % 100 != 11:
        return "фрагмент"
    if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14):
        return "фрагмента"
    return "фрагментов"


def short_detail(detail: str, limit: int = 140) -> str:
    """Первая строка ошибки без длинного URL запроса."""
    first = detail.splitlines()[0] if detail else ""
    first = WITH_URL.sub("", CAUSED_BY.sub("", first))
    first = re.sub(r"\s{2,}", " ", first).strip()
    return first if len(first) <= limit else first[:limit] + "…"
