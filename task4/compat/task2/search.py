"""Старое имя, которое импортируют task2.confidence, task2.evaluate и task3.agent."""
from task4.search import (
    Corpus, DATASET, DEFAULT_SEARCH_MODE, PROFILE, ROOT, Retrieved, SEARCH_MODES,
    Source, TASK1, TOKENIZER_LOCK, load_default_corpus, prepare_corpus, text_terms,
)

__all__ = [
    "Corpus", "DATASET", "DEFAULT_SEARCH_MODE", "PROFILE", "ROOT", "Retrieved",
    "SEARCH_MODES", "Source", "TASK1", "TOKENIZER_LOCK", "load_default_corpus",
    "prepare_corpus", "text_terms",
]
