# tests/test_search.py
"""Ранжирование: две ноги, слияние RRF, метрики и вердикт по режимам."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragkb.search import MODES, SearchEngine
from ragkb.search.engine import fuse
from ragkb.search.metrics import bootstrap_ci, paired_ci, ranked_docs, scores
from ragkb.search.ngrams import grams


def _corpus(tmp_path: Path) -> Path:
    """Три фрагмента про пароли и один про отпуск в формате контракта."""
    out = tmp_path / "out" / "demo"
    (out / "index").mkdir(parents=True)
    rows = [
        {"chunk_id": "D1::c0000", "doc_id": "D1", "title": "Политика парольной защиты",
         "topic": "", "section": "Пароли", "page": 3, "order": 0, "n_chars": 60,
         "breadcrumb": "Политика парольной защиты › Пароли",
         "text": "Длина пароля должна быть не менее шестнадцати символов."},
        {"chunk_id": "D1::c0001", "doc_id": "D1", "title": "Политика парольной защиты",
         "topic": "", "section": "Пароли", "page": 4, "order": 1, "n_chars": 60,
         "breadcrumb": "Политика парольной защиты › Пароли",
         "text": "Смена пароля выполняется через девяносто дней после изменения."},
        {"chunk_id": "D2::c0000", "doc_id": "D2", "title": "Положение об отпусках",
         "topic": "", "section": "Отпуска", "page": None, "order": 0, "n_chars": 55,
         "breadcrumb": "Положение об отпусках › Отпуска",
         "text": "Ежегодный оплачиваемый отпуск составляет двадцать восемь дней."},
    ]
    with (out / "index" / "chunks.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out / "index" / "chunks.jsonl"


@pytest.fixture()
def engine(tmp_path: Path) -> SearchEngine:
    """Движок по трёхфрагментному корпусу."""
    return SearchEngine.load(str(_corpus(tmp_path)))


def test_all_modes_find_password_chunk(engine: SearchEngine) -> None:
    """Все три режима находят фрагмент с ответом про длину пароля."""
    for mode in MODES:
        _query, hits, _positions = engine.search("Какая длина пароля?", mode=mode, k=3)
        assert hits and hits[0].chunk["doc_id"] == "D1", mode


def test_ngram_ignores_words_absent_from_corpus(engine: SearchEngine) -> None:
    """Символьная нога не находит ничего на слово, которого в корпусе нет."""
    _query, hits, _positions = engine.search("Что такое фотосинтез?", mode="ngram", k=3)
    assert hits == []


def test_hybrid_keeps_order_deterministic(engine: SearchEngine) -> None:
    """Гибрид выдаёт один и тот же порядок при повторном запросе."""
    first = engine.rank("требования к паролю", "hybrid").positions
    second = engine.rank("требования к паролю", "hybrid").positions
    assert first == second


def test_fuse_sums_reciprocal_ranks() -> None:
    """RRF складывает 1/(k+место) по обеим ногам: документ из двух ног выше, чем из одной."""
    weights = fuse([[5, 1], [1, 9]], k=1)
    # Фрагмент 1 стоит на втором месте в первой ноге и на первом во второй.
    assert weights[1] == pytest.approx(1.0 / 3 + 1.0 / 2)
    assert weights[5] == pytest.approx(1.0 / 2)


def test_unknown_mode_is_rejected(engine: SearchEngine) -> None:
    """Неизвестный режим — ошибка, а не молчаливый откат к BM25."""
    with pytest.raises(ValueError, match="неизвестный режим"):
        engine.rank("пароль", "dense")


def test_diagnose_rejects_absent_topic(engine: SearchEngine) -> None:
    """Тема вне корпуса: вердикт отрицательный, слова перечислены как отсутствующие."""
    ranking = engine.rank("Что такое фотосинтез?", "bm25")
    _query, hits, _positions = engine.search("Что такое фотосинтез?", "bm25")
    found, reason = engine.diagnose(ranking, hits)
    assert found is False
    assert "фотосинтез" in reason


def test_grams_drop_spaces_and_punctuation() -> None:
    """«не менее» и «не.менее» дают одни и те же n-граммы."""
    assert set(grams("не менее")) == set(grams("не.менее"))


def test_ranked_docs_deduplicates_chunks(engine: SearchEngine) -> None:
    """Два фрагмента одного документа не занимают две позиции в выдаче документов."""
    docs = ranked_docs([0, 1, 2], engine.chunks, depth=5)
    assert docs == ["D1", "D2"]


def test_metrics_partial_depth() -> None:
    """Метрики считаются при неполной выдаче и не выходят за единицу."""
    values = scores(["D1"], ["D1", "D2"])
    assert values["recall@1"] == pytest.approx(0.5)
    assert values["recall@3"] == pytest.approx(0.5)
    assert 0.0 <= values["ndcg"] <= 1.0


def test_bootstrap_ci_brackets_mean() -> None:
    """Доверительный интервал накрывает среднее и детерминирован при одном seed."""
    low, high = bootstrap_ci([1.0, 0.0, 1.0, 0.0, 1.0])
    assert low <= 0.6 <= high
    assert (low, high) == bootstrap_ci([1.0, 0.0, 1.0, 0.0, 1.0])


def test_paired_ci_reports_direction() -> None:
    """Парная разница: рост во всех вопросах даёт положительный CI."""
    result = paired_ci([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    assert result["delta"] > 0
    assert result["ci_low"] > 0
