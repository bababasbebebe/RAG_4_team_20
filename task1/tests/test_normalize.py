"""Чистка текста и структурные эвристики."""

from __future__ import annotations

from ragkb.normalize import (clean_text, find_boilerplate, is_dot_leader, is_page_stamp,
                             junk_ratio, one_line, page_of_stamp, split_sentences)


def test_clean_text_removes_invisibles_and_collapses_spaces() -> None:
    assert clean_text("текст\u200b  с  пробелами") == "текст с пробелами"


def test_clean_text_joins_hyphenated_line_break() -> None:
    assert clean_text("перенос-\nстроки") == "переносстроки"


def test_one_line_collapses_table_cell_lines() -> None:
    """Ячейка таблицы с переносом строки должна стать одной строкой."""
    assert one_line("ячейка1\nячейка2") == "ячейка1 ячейка2"


def test_page_stamp_detected_and_parsed() -> None:
    assert is_page_stamp("[страница 12]")
    assert page_of_stamp("[страница 12]") == 12
    assert not is_page_stamp("Раздел 1. Общие положения")


def test_dot_leader_detection() -> None:
    assert is_dot_leader("Раздел 1. Общие положения……………………………….3")
    assert not is_dot_leader("Раздел 1. Общие положения")


def test_split_sentences_keeps_abbreviations_together() -> None:
    assert len(split_sentences("Приказ от 12.05.2020 № 5. Срок хранения 3 года.")) == 2


def test_boilerplate_detected_across_documents() -> None:
    texts = ["Учебный документ. Все реальные данные заменены. Уникальный текст один.",
             "Учебный документ. Все реальные данные заменены. Уникальный текст два.",
             "Учебный документ. Все реальные данные заменены. Уникальный текст три."]
    assert any("учебный документ" in sentence for sentence in find_boilerplate(texts, doc_ratio=0.8))


def test_junk_ratio_is_bounded() -> None:
    assert 0.0 <= junk_ratio("обычный текст") < 0.2
    assert junk_ratio("") == 0.0


def test_page_stamp_requires_brackets() -> None:
    """Маркер страницы без скобок не должен исчезать из текста."""
    assert is_page_stamp("[страница 12]") and is_page_stamp("(page 7)")
    assert not is_page_stamp("страница 12")
    assert not is_page_stamp("стр. 12")
