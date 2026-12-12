# src/ragkb/search/__init__.py
"""Поиск по фрагментам: лексическая нога, символьные n-граммы, слияние и цитаты."""

from __future__ import annotations

from ragkb.search.engine import MODES, SearchEngine
from ragkb.search.lexical import Hit, LexicalIndex, Query

__all__ = ["MODES", "SearchEngine", "Hit", "LexicalIndex", "Query"]
