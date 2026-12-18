"""Тесты для task3/guards.py (часть 3 — слой ответов)."""

import pytest
from task3 import guards as g


# --- 1. fix_mojibake --------------------------------------------------------

def test_fix_mojibake_utf8_as_latin1():
    assert g.fix_mojibake("Ð£Ð²Ð¾Ð»ÑŒÐ½ÐµÐ½Ð¸Ðµ") == "Увольнение"


def test_fix_mojibake_word_rabotnik():
    assert g.fix_mojibake("Ñ€Ð°Ð±Ð¾Ñ‚Ð½Ð¸Ðº") == "работник"


def test_fix_mojibake_clean_cyrillic_untouched():
    assert g.fix_mojibake("Увольнение") == "Увольнение"


def test_fix_mojibake_ascii_untouched():
    assert g.fix_mojibake("TCP") == "TCP"


def test_fix_mojibake_none_and_empty():
    assert g.fix_mojibake(None) == ""
    assert g.fix_mojibake("") == ""


def test_fix_mojibake_no_exception_on_garbage():
    # не должно бросать исключений никогда
    assert isinstance(g.fix_mojibake("Ð\x00Ñ\u20ac"), str)


# --- 2. clean_text ----------------------------------------------------------

def test_clean_text_homoglyph_latin_h():
    assert g.clean_text("He менее 1-го года") == "Не менее 1-го года"


def test_clean_text_keeps_latin_terms():
    assert g.clean_text("TCP протокол") == "TCP протокол"


def test_clean_text_keeps_openvpn_thunderbird():
    assert g.clean_text("OpenVPN и Thunderbird") == "OpenVPN и Thunderbird"


def test_clean_text_mixed_word_homoglyphs():
    assert g.clean_text("Cрок хранения документов") == "Срок хранения документов"


def test_clean_text_nbsp_and_spaces():
    assert g.clean_text("  14\u00a0дней   \n  отпуска  ") == "14 дней отпуска"


def test_clean_text_mojibake_inside():
    assert g.clean_text("Ð£Ð²Ð¾Ð»ÑŒÐ½ÐµÐ½Ð¸Ðµ  работника") == "Увольнение работника"


def test_clean_text_none():
    assert g.clean_text(None) == ""


# --- 3. strip_clause_number -------------------------------------------------

def test_strip_clause_number_simple():
    assert g.strip_clause_number("5.12 Положения, в день убытия") == "Положения, в день убытия"


def test_strip_clause_number_three_levels():
    assert g.strip_clause_number("2.3.16. Работник обязан сообщить") == "Работник обязан сообщить"


def test_strip_clause_number_p_prefix():
    assert g.strip_clause_number("п. 7.4 Работодатель вправе") == "Работодатель вправе"


def test_strip_clause_number_keeps_fact_days():
    assert g.strip_clause_number("14 дней до даты") == "14 дней до даты"


def test_strip_clause_number_keeps_time():
    assert g.strip_clause_number("9:00 до 18:00") == "9:00 до 18:00"


def test_strip_clause_number_keeps_money():
    assert g.strip_clause_number("100 000 руб.") == "100 000 руб."


def test_strip_clause_number_none():
    assert g.strip_clause_number(None) == ""


# --- 4. is_clause_number_token ---------------------------------------------

def test_is_clause_number_token_true():
    assert g.is_clause_number_token("5.12") is True
    assert g.is_clause_number_token("27.") is True
    assert g.is_clause_number_token("2.3.16") is True


def test_is_clause_number_token_false():
    assert g.is_clause_number_token("9:00") is False
    assert g.is_clause_number_token("14") is False
    assert g.is_clause_number_token("152-ФЗ") is False
    assert g.is_clause_number_token("100 000") is False
    assert g.is_clause_number_token("") is False
    assert g.is_clause_number_token(None) is False


# --- 5. has_number_with_unit ------------------------------------------------

def test_has_number_with_unit_true_days():
    assert g.has_number_with_unit("не позднее, чем за 14 дней") is True


def test_has_number_with_unit_clause_27_false():
    assert g.has_number_with_unit("27. заявление на предоставление дней отдыха") is False


def test_has_number_with_unit_clause_5_12_false():
    assert g.has_number_with_unit("5.12 Положения, в день убытия") is False


def test_has_number_with_unit_money_true():
    assert g.has_number_with_unit("100 000 руб.") is True


def test_has_number_with_unit_time_true():
    assert g.has_number_with_unit("9:00") is True


def test_has_number_with_unit_word_number():
    assert g.has_number_with_unit("испытательный срок составляет три месяца") is True


def test_has_number_with_unit_no_number():
    assert g.has_number_with_unit("Работник обязан сообщить работодателю") is False
    assert g.has_number_with_unit(None) is False


# --- 6. has_time_value ------------------------------------------------------

def test_has_time_value_range():
    assert g.has_time_value("с 9:00 до 18:00") is True


def test_has_time_value_false_for_days():
    assert g.has_time_value("14 дней") is False


def test_has_time_value_hours_words():
    assert g.has_time_value("перерыв 1 час 30") is True


def test_has_time_value_none():
    assert g.has_time_value(None) is False


# --- 7. detect_question_kind ------------------------------------------------

@pytest.mark.parametrize(
    "question,expected",
    [
        ("во сколько нужно приходить на работу", "time"),
        ("в какое время обед", "time"),
        ("за сколько дней заявление об увольнении", "count"),
        ("сколько дней отпуска", "count"),
        ("какие отчеты есть в битриксе", "list"),
        ("что входит в соцпакет", "list"),
        ("как получить пароль", "other"),
        ("", "other"),
    ],
)
def test_detect_question_kind(question, expected):
    assert g.detect_question_kind(question) == expected


def test_detect_question_kind_none():
    assert g.detect_question_kind(None) == "other"


# --- 8. actor_inversion -----------------------------------------------------

def test_actor_inversion_true():
    assert g.actor_inversion(
        "как уволиться с работы?",
        "Работодатель может уволить работника по инициативе",
    ) is True


def test_actor_inversion_false_no_employer():
    assert g.actor_inversion(
        "как уволиться с работы?",
        "Увольнение Работника по собственному желанию производится на основании заявления",
    ) is False


def test_actor_inversion_false_when_question_not_about_self():
    assert g.actor_inversion(
        "какой режим работы в компании",
        "Работодатель вправе расторгнуть договор",
    ) is False


def test_actor_inversion_none():
    assert g.actor_inversion(None, "Работодатель может уволить") is False
    assert g.actor_inversion("как уволиться", None) is False


# --- 9. attribution_ok ------------------------------------------------------

SOURCE = (
    "Работник имеет право расторгнуть трудовой договор, предупредив об этом "
    "работодателя в письменной форме не позднее чем за две недели. "
    "В случае если заявление работника обусловлено невозможностью продолжения "
    "работы, работодатель обязан расторгнуть договор в срок, указанный в заявлении."
)

OTHER_DOC = (
    "Отпуск ежегодный основной оплачиваемый предоставляется работникам "
    "продолжительностью 28 календарных дней. Отпуск может быть разделен на части."
)


def test_attribution_ok_exact_quote():
    quote = "Работник имеет право расторгнуть трудовой договор, предупредив об этом работодателя"
    assert g.attribution_ok(quote, SOURCE) is True


def test_attribution_ok_foreign_quote():
    quote = "Отпуск ежегодный основной оплачиваемый предоставляется работникам продолжительностью 28 календарных дней"
    assert g.attribution_ok(quote, SOURCE) is False


def test_attribution_ok_foreign_doc():
    quote = "Отпуск может быть разделен на части"
    assert g.attribution_ok(quote, OTHER_DOC) is True


def test_attribution_ok_short_sentence_uses_trigrams():
    assert g.attribution_ok("Отпуск может быть разделен на части", OTHER_DOC) is True
    assert g.attribution_ok("Отпуск может быть разделен на части", SOURCE) is False


def test_attribution_ok_threshold_param():
    quote = "Работник имеет право расторгнуть трудовой договор, предупредив об этом работодателя"
    assert g.attribution_ok(quote, SOURCE, min_overlap=1.0) is True


def test_attribution_ok_empty():
    assert g.attribution_ok("", SOURCE) is False
    assert g.attribution_ok("цитата", "") is False
    assert g.attribution_ok(None, None) is False


# --- 10. dedupe_sentences ---------------------------------------------------

def test_dedupe_sentences_removes_duplicate():
    res = g.dedupe_sentences(["Одна и та же фраза.", "Одна и та же фраза."])
    assert res == ["Одна и та же фраза."]


def test_dedupe_sentences_keeps_order_and_case_insensitive():
    res = g.dedupe_sentences(["Первое.", "Второе.", "первое.", "Третье."])
    assert res == ["Первое.", "Второе.", "Третье."]


def test_dedupe_sentences_empty():
    assert g.dedupe_sentences([]) == []
    assert g.dedupe_sentences(None) == []


# --- 11. is_enumeration -----------------------------------------------------

def test_is_enumeration_numbered_list():
    text = "27. отпуск без сохранения зарплаты 28. отпуск по уходу 29. выходные дни"
    assert g.is_enumeration(text) is True


def test_is_enumeration_semicolon_list():
    text = "документы: паспорт; заявление; трудовая книжка; диплом; справка"
    assert g.is_enumeration(text) is True


def test_is_enumeration_normal_sentence():
    assert g.is_enumeration("Отпуск составляет 28 календарных дней.") is False
    assert g.is_enumeration(None) is False


def test_is_enumeration_semicolons_with_predicate():
    text = (
        "Выплата производится: аванс; зарплата; премия; компенсация; надбавка"
    )
    assert g.is_enumeration(text) is False


# --- 12. is_catalog ---------------------------------------------------------

def test_is_catalog_three_http():
    text = "см. http://a.ru http://b.ru http://c.ru"
    assert g.is_catalog(text) is True


def test_is_catalog_endpoints():
    text = "GET /endpoint-users и POST /endpoint-orders"
    assert g.is_catalog(text) is True


def test_is_catalog_false():
    assert g.is_catalog("Обычный текст про отпуск и больничный.") is False
    assert g.is_catalog(None) is False


# --- 13. truncate_sentences -------------------------------------------------

def test_truncate_sentences_five_to_three():
    text = (
        "Первое предложение. Второе предложение. Третье предложение. "
        "Четвёртое предложение. Пятое предложение."
    )
    out = g.truncate_sentences(text)
    assert out == "Первое предложение. Второе предложение. Третье предложение."


def test_truncate_sentences_keeps_abbreviations():
    text = (
        "Не позднее чем за 14 дней работник подаёт заявление согласно ст. 80 ТК РФ. "
        "Работодатель обязан оформить приказ. "
        "Расчёт производится в день увольнения. "
        "Четвёртое предложение тут."
    )
    out = g.truncate_sentences(text, max_sentences=2)
    assert out.startswith("Не позднее чем за 14 дней")
    assert out.endswith("Работодатель обязан оформить приказ.")
    assert out.count(".") >= 3  # точки в «ст. 80» не считаются концом предложения


def test_truncate_sentences_initials_and_rub():
    text = "И.И. Иванов получил 100 000 руб. за месяц. Второе предложение. Третье."
    out = g.truncate_sentences(text, max_sentences=1)
    assert out == "И.И. Иванов получил 100 000 руб. за месяц."


def test_truncate_sentences_short_and_none():
    assert g.truncate_sentences("Одно предложение.") == "Одно предложение."
    assert g.truncate_sentences(None) == ""
    assert g.truncate_sentences("Текст.", max_sentences=0) == ""


def test_truncate_sentences_clause_numbers_not_split():
    text = "5.12 Положения, в день убытия. 6.1 Работник обязан явиться. Третье предложение."
    out = g.truncate_sentences(text, max_sentences=2)
    assert out == "5.12 Положения, в день убытия. 6.1 Работник обязан явиться."


def test_truncate_sentences_numbered_list_not_split():
    text = "1. Первый пункт списка. 2. Второй пункт списка. 3. Третий пункт списка. 4. Четвёртый."
    out = g.truncate_sentences(text, max_sentences=2)
    assert out == "1. Первый пункт списка. 2. Второй пункт списка."
