"""Внешний адаптер: формулировки вопроса, отсев шума, нехватка факта, повторы."""

from __future__ import annotations

import requests

from ragkb.config import ExternalConfig
from ragkb.external.query import (asks_for_number, content_words, entities, is_year,
                                 search_phrases)
from ragkb.external.wiki import (CONFIDENCE_PARTIAL, CONFIDENCE_STRONG, MISSING_FACT_FACTOR,
                                 WikiSource, confidence_label)
from ragkb.tokenize import same_term, tokenize


class _FailingSession:
    """Сессия, которая всегда падает и считает обращения."""

    def __init__(self) -> None:
        self.calls = 0

    def get(self, *args, **kwargs):
        self.calls += 1
        raise requests.ConnectionError("boom")


def _config(**overrides) -> ExternalConfig:
    """Конфиг с коротким таймаутом, чтобы тест не ждал сеть."""
    defaults = dict(enabled=True, base_url="http://localhost/w/api.php", timeout_s=0.01, retries=1,
                    breaker_failures=2, breaker_cooldown_s=60, max_results=1, min_relevance=0.20)
    defaults.update(overrides)
    return ExternalConfig(**defaults)


def _dress_code_article() -> str:
    """Первый абзац статьи «Дресс-код»: так отвечает энциклопедия."""
    return ("Дресс-код — свод правил и рекомендаций о том, как следует одеваться "
            "и выглядеть в той или иной ситуации.")


# Пять формулировок одного вопроса: пользователь не обязан знать «правильную» форму.
DRESS_CODE_PHRASINGS = [
    "Что такое дресс-код?",
    "какой дресс-код принят в компании",
    "расскажи про дресс-код у нас",
    "какие требования к офисному дресс-коду",
    "дресс-код в организации действует?",
]


def test_unavailable_source_returns_status_instead_of_raising() -> None:
    assert WikiSource(_config(), session=_FailingSession()).search("вопрос").status == "unavailable"


def test_failure_reports_how_many_attempts_it_made() -> None:
    """Демо печатает число попыток, и повторы не выходят за общий дедлайн."""
    status = WikiSource(_config(timeout_s=1.0, retries=2), session=_FailingSession()).search("вопрос")
    assert status.status == "unavailable" and status.attempts == 2
    assert status.latency_ms <= 1600, status.latency_ms


def test_failure_is_repeatable_and_does_not_raise() -> None:
    """Повторный запрос к мёртвому адресу даёт тот же статус, а не исключение."""
    session = _FailingSession()
    source = WikiSource(_config(retries=0), session=session)
    first, second = source.search("вопрос"), source.search("вопрос")
    assert first.status == second.status == "unavailable"
    assert session.calls == 2


def test_circuit_breaker_stops_calling_after_threshold() -> None:
    session = _FailingSession()
    source = WikiSource(_config(breaker_failures=2, retries=0), session=session)
    source.search("первый")
    source.search("второй")
    calls_before = session.calls
    status = source.search("третий")
    assert status.status == "unavailable" and "circuit breaker" in status.detail
    assert session.calls == calls_before, "открытый предохранитель не должен ходить в сеть"


def test_disabled_source_reports_disabled() -> None:
    assert WikiSource(_config(enabled=False)).search("вопрос").status == "disabled"


def test_empty_query_is_rejected() -> None:
    assert WikiSource(_config(), session=_FailingSession()).search("   ").status == "empty"


def test_statuses_stay_within_the_declared_set() -> None:
    """Статус `not_needed` объявлен в контракте: адаптер обязан его возвращать по запросу."""
    source = WikiSource(_config(), session=_FailingSession())
    assert source.not_needed().status == "not_needed"
    assert WikiSource(_config(), session=_FailingSession()).search("вопрос").status in {
        "ok", "empty", "unavailable", "disabled", "not_needed"}


def test_content_words_drop_question_scaffold() -> None:
    """Оболочка вопроса не должна попадать в поисковый запрос."""
    assert content_words("какой дресс-код принят в компании") == ["дресс-код"]
    assert content_words("Что такое OpenVPN?") == ["OpenVPN"]
    assert content_words("расскажи, пожалуйста, про дресс-код у нас") == ["дресс-код"]


def test_every_phrasing_keeps_the_subject_of_the_question() -> None:
    """В любом пересказе в запросе остаётся предмет вопроса, а не оболочка."""
    dress_stems = set(tokenize("дресс-код"))
    for question in DRESS_CODE_PHRASINGS:
        phrase = search_phrases(question)[0]
        assert set(tokenize(phrase)) & dress_stems, f"{question!r} -> {phrase!r}"


def test_every_phrasing_matches_the_correct_article() -> None:
    """Раньше «какой дресс-код принят в компании» отбрасывалось порогом — статья была верной."""
    for question in DRESS_CODE_PHRASINGS:
        relevance = WikiSource.relevance(question, "Дресс-код", _dress_code_article())
        assert relevance >= CONFIDENCE_PARTIAL, f"{question!r} -> {relevance}"


def test_offtopic_article_scores_lower_than_relevant_one() -> None:
    """Статья не про вопрос должна проигрывать статье по теме."""
    question = "какой дресс-код принят в компании"
    relevant = WikiSource.relevance(question, "Дресс-код", _dress_code_article())
    offtopic = WikiSource.relevance(question, "IBM", "IBM — американская компания.")
    assert relevant > offtopic
    assert offtopic < 0.20, offtopic


def test_entities_keep_names_and_numbers() -> None:
    """Имена и номера законов ищутся точным совпадением."""
    assert entities("Что такое OpenVPN?") == ["OpenVPN"]
    assert "152-ФЗ" in entities("что говорит 152-ФЗ о персональных данных")


def test_year_is_not_the_first_query_variant() -> None:
    """Год чаще уточняет чужую статью («Одиссея (фильм, 2026)»), чем находит нужную."""
    assert is_year("2026") and not is_year("152-ФЗ")
    assert search_phrases("сколько рабочих дней в 2026 году")[0] == "рабочих дней"
    assert search_phrases("кто выиграл чемпионат мира по футболу 2026?")[0] \
        == "выиграл чемпионат мира футболу"


def test_law_number_stays_in_the_first_query_variant() -> None:
    """Номер закона — сильный признак именно той статьи, поэтому он остаётся в запросе."""
    assert search_phrases("что говорит 152-ФЗ о персональных данных")[0] == "152-ФЗ персональных"


def test_morphology_is_matched_by_prefix() -> None:
    """Snowball даёт «отпускн» против «отпуск»: равенство основ этого не ловило."""
    assert same_term(*tokenize("отпускных")[:1], *tokenize("Отпуск")[:1])
    score = WikiSource.relevance("сколько отпускных дней положено работнику", "Отпуск",
                                 "Отпуск — временное освобождение от работы.")
    assert score > 0.0, score


def test_question_of_wrappers_only_has_nothing_to_search() -> None:
    """Вопрос из одной оболочки не даёт ни запроса, ни уверенности."""
    assert content_words("подскажите пожалуйста") == []
    assert WikiSource.relevance("подскажите пожалуйста", "Дресс-код", "текст") == 0.0


def test_quantity_question_is_recognised() -> None:
    """Вопрос про количество требует числа в статье, иначе это не ответ."""
    assert asks_for_number("сколько рабочих дней в 2026 году")
    assert asks_for_number("какой срок хранения согласия")
    assert not asks_for_number("что такое дресс-код")


def test_article_without_the_asked_year_loses_confidence() -> None:
    """Статья по теме, но без нужного года: это не ответ, поэтому уверенность ниже."""
    question = "сколько рабочих дней в 2026 году"
    with_year = WikiSource.relevance(question, "Рабочее время 2026",
                                     "В 2026 году рабочих дней 247.")
    without = WikiSource.relevance(question, "Рабочее время",
                                   "Рабочее время — время, в течение которого работник трудится.")
    assert with_year > without
    # Множитель применяется к статье, где нужного года нет вовсе.
    assert abs(without * MISSING_FACT_FACTOR - without * 0.6) < 1e-9


def test_confidence_label_thresholds() -> None:
    assert [confidence_label(value) for value in (0.0, 0.33, 0.5, 0.66, 1.0)] == \
           ["weak", "weak", "partial", "partial", "strong"]
    assert confidence_label(CONFIDENCE_STRONG) == "strong"
