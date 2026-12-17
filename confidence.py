"""Сигнал достаточности локального поиска. Не использует разметку или LLM."""

from dataclasses import dataclass

from task2.search import Corpus, Retrieved, TOKENIZER_LOCK

# Значение выбрано по questions_manual, фиксируется до оценки на questions_blind.
THRESHOLD = 0.50


@dataclass(frozen=True)
class LocalSignal:
    has_hits: bool
    coverage: float
    terms: int

    def weak(self, threshold: float = THRESHOLD) -> bool:
        return not self.has_hits or self.coverage < threshold


def local_signal(corpus: Corpus, question: str, retrieved: list[Retrieved]) -> LocalSignal:
    """Максимальное покрытие отличительных терминов в теле одного фрагмента.

    Используем именно Hit.coverage из task1. Поиск повторно не запускается.
    Считаем под тем же lock, что и Corpus.search, из-за общего стеммера.
    """
    if corpus.engine is None:
        return LocalSignal(False, 0.0, 0)
    lex = corpus.engine.lexical
    with TOKENIZER_LOCK:
        query = lex.describe(question)
        values = []
        for hit in retrieved:
            if hit.source_type != "local" or not hit.chunk:
                continue
            idx = corpus.by_id[hit.chunk["chunk_id"]]
            values.append(lex.hit(query, idx, hit.score, {}).coverage)
    return LocalSignal(bool(values), max(values, default=0.0), len(query.distinctive))
