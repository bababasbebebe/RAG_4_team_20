# tests/test_synonyms.py
"""Словарь синонимов: одна тема разными словами и безопасность расширения."""

from __future__ import annotations

from ragkb.synonyms import DEFAULT, GENERIC_STEMS, Synonyms
from ragkb.tokenize import tokenize


def test_employee_dismissal_is_one_theme() -> None:
    """«Уволиться» и «увольнение» — одна тема: основы разные, смысл один."""
    assert "увольнен" in DEFAULT.of("увол")


def test_word_outside_dictionary_returns_nothing() -> None:
    """Слова вне словаря ничего не расширяют: словарь подсказывает, а не подменяет поиск."""
    assert DEFAULT.of("фотосинтез") == frozenset()


def test_generic_word_is_never_a_key() -> None:
    """«Срок», «количество», «размер» есть в любой теме, поэтому ключами не становятся."""
    keys = DEFAULT.by_key()
    for word in ("срок", "количество", "размер", "порядок"):
        assert not (set(tokenize(word)) & keys), word


def test_short_stem_is_not_a_key() -> None:
    """Основа в три буквы совпадает слишком часто: ключом она не бывает."""
    assert all(len(stem) >= 4 for stem in DEFAULT.by_key())


def test_extend_skips_stems_already_in_question() -> None:
    """Синоним, который уже есть в вопросе, второй раз не добавляется."""
    assert "увольнен" not in DEFAULT.extend(["увол", "увольнен"])


def test_custom_groups_replace_default() -> None:
    """Свой словарь подменяет встроенный: состав задаётся данными, а не кодом."""
    custom = Synonyms(groups=[["отпуск", "отпускной"]], generic=frozenset())
    assert custom.of("отпуск") == frozenset({"отпускн"})
    assert custom.of("увол") == frozenset()


def test_generic_words_are_known_data() -> None:
    """Список общих слов не пуст: иначе проверка выше ничего не проверяет."""
    assert GENERIC_STEMS
