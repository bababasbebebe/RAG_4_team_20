"""Ручной инструмент check_question: ранжирование, вердикт «есть в базе», РуВики и интерактивный режим."""

from __future__ import annotations

import builtins
import json
from pathlib import Path

import pytest

from ragkb.external.base import ExternalPassage, ExternalStatus

import check_question as tool


def _corpus(tmp_path: Path) -> Path:
    """Собирает минимальный корпус фрагментов в формате контракта."""
    out = tmp_path / "out" / "demo"
    (out / "index").mkdir(parents=True)
    rows = [
        {"chunk_id": "D1::c0000", "doc_id": "D1", "title": "Пароли", "topic": "", "section": "",
         "page": 3, "order": 0, "n_chars": 40, "breadcrumb": "Пароли",
         "text": "Требования к паролям: длина пароля не менее восьми символов."},
        {"chunk_id": "D2::c0000", "doc_id": "D2", "title": "Отпуск", "topic": "", "section": "",
         "page": None, "order": 0, "n_chars": 40, "breadcrumb": "Отпуск",
         "text": "Отпуск предоставляется ежегодно по графику отпусков."},
        {"chunk_id": "D3::c0000", "doc_id": "D3", "title": "Доступ", "topic": "", "section": "",
         "page": 1, "order": 0, "n_chars": 40, "breadcrumb": "Доступ",
         "text": "Пароль выдаёт администратор при приёме на работу."},
    ]
    with (out / "index" / "chunks.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


class _Found:
    """РуВики, которая находит статью."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.calls = 0

    def search(self, query: str, k: int = 2) -> ExternalStatus:
        self.calls += 1
        return ExternalStatus(status="ok", provider="wiki", detail="1 passages", latency_ms=900,
                              confidence=1.0, confidence_label="strong", query_used=query,
                              passages=[ExternalPassage(source="wiki", title="Фотосинтез",
                                                        text="Фотосинтез — процесс.",
                                                        url="https://ru.wikipedia.org/wiki/X",
                                                        lang="ru", score=1.0)])


class _Broken:
    """РуВики, которая недоступна."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def search(self, query: str, k: int = 2) -> ExternalStatus:
        return ExternalStatus(status="unavailable", provider="wiki", detail="boom", attempts=2)


def _repl(base: tool.Base, lines: list[str], monkeypatch: pytest.MonkeyPatch,
          capsys: pytest.CaptureFixture[str], external: bool = False) -> str:
    """Прогоняет интерактивный режим по заданным строкам ввода."""
    feed = iter(lines)
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(feed))
    assert tool._repl(base, external, None, "bm25", 5) == 0
    return capsys.readouterr().out


def test_terms_drop_question_scaffold() -> None:
    """«установлены» и «требования» — оболочка вопроса, а не предмет поиска."""
    assert tool.question_terms("Какие требования к паролям установлены?") == ["парол"]


def test_related_compares_stems_exactly() -> None:
    """Основы сравниваются точно: префикс путал «университет» с «универсальный»."""
    assert tool.related("парол", "парол") is True
    assert tool.related("университет", "универсальн") is False
    assert tool.related("командировк", "командир") is False


def test_text_stems_exclude_breadcrumb(tmp_path: Path) -> None:
    """Слово только из заголовочного пути не считается словом текста фрагмента."""
    base = tool.load_base(_corpus(tmp_path))
    assert "доступ" not in base.stems[2]
    assert "парол" in base.stems[2]


def test_corpus_word_gives_local_verdict(tmp_path: Path) -> None:
    """Слово найдено в базе: вердикт положительный (сценарий 1)."""
    base = tool.load_base(_corpus(tmp_path))
    local = tool.answer_local(base, "Требования к паролям?")
    assert local.found["in_corpus"] is True
    assert {hit.chunk["doc_id"] for _position, hit in local.shown} == {"D1", "D3"}


def test_missing_word_gives_negative_verdict(tmp_path: Path) -> None:
    """Слова нет в корпусе: вердикт отрицательный, слово попадает в absent (сценарий 2)."""
    base = tool.load_base(_corpus(tmp_path))
    local = tool.answer_local(base, "Что такое фотосинтез?")
    assert local.found["in_corpus"] is False
    assert local.found["absent"] == ["фотосинтез"]
    assert local.shown == []


def test_partial_coverage_is_not_enough(tmp_path: Path) -> None:
    """Совпало меньше половины слов: «в базе есть» говорить нельзя."""
    base = tool.load_base(_corpus(tmp_path))
    found = tool.analyse(base.stems, ["парол", "фотосинтез", "бюро"])
    assert found["in_corpus"] is False
    assert found["coverage"] == pytest.approx(1 / 3)


def test_output_shows_score_parts_and_coverage(tmp_path: Path) -> None:
    """В выводе есть score с разложением по словам, покрытие фрагмента и порог вердикта."""
    base = tool.load_base(_corpus(tmp_path))
    text = tool.render_local(base, tool.answer_local(base, "Требования к паролям?"))
    assert "score " in text and "= парол" in text
    assert "покрытие 1.00" in text
    assert f"нужно >= {tool.COVERAGE_MIN:.2f}" in text


def test_score_parts_sum_to_score(tmp_path: Path) -> None:
    """Сумма разложения равна score: расшифровка не врёт."""
    base = tool.load_base(_corpus(tmp_path))
    for _position, hit in tool.answer_local(base, "пароль администратор").shown:
        assert sum(hit.contributions.values()) == pytest.approx(hit.score)


def test_hybrid_shows_places_in_both_legs(tmp_path: Path) -> None:
    """В гибриде видно место фрагмента в каждой ноге, а не голый вес RRF."""
    base = tool.load_base(_corpus(tmp_path))
    text = tool.render_local(base, tool.answer_local(base, "Требования к паролям?", mode="hybrid"))
    assert "rrf " in text and "bm25 место" in text and "ngram" in text


def test_unknown_mode_is_rejected(tmp_path: Path) -> None:
    """Режим вне bm25|hybrid — ошибка, а не тихая подмена."""
    base = tool.load_base(_corpus(tmp_path))
    with pytest.raises(ValueError):
        tool.answer_local(base, "пароль", mode="dense")


def test_empty_question_is_bad_input(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """Переданный, но пустой аргумент — неверный ввод (код 2), а не приглашение к диалогу."""
    code = tool.main(["   ", "--out", str(_corpus(tmp_path))])
    assert code == 2
    assert "Пустой вопрос" in capsys.readouterr().out


def test_top_out_of_range_is_bad_input(tmp_path: Path) -> None:
    """--top 0 — неверный ввод."""
    assert tool.main(["пароль", "--top", "0", "--out", str(_corpus(tmp_path))]) == 2


def test_external_failure_does_not_raise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Сбой внешнего источника — статус unavailable и код 1, без исключения наружу."""
    monkeypatch.setattr(tool, "WikiSource", _Broken)
    code = tool.ask_once("Что такое фотосинтез?", _corpus(tmp_path), external=True, base_url=None)
    assert code == 1


def test_external_success_returns_article(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """Внешний источник ответил: печатается статья с адресом, код 0 (сценарий 2)."""
    monkeypatch.setattr(tool, "WikiSource", _Found)
    code = tool.ask_once("Что такое фотосинтез?", _corpus(tmp_path), external=True, base_url=None)
    out = capsys.readouterr().out
    assert code == 0
    assert "Сценарий 2" in out and "ru.wikipedia.org" in out


def test_local_answer_does_not_call_external(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """local_first: если ответ есть в базе, в РуВики не ходим."""
    source = _Found()
    base = tool.load_base(_corpus(tmp_path))
    code, _text, _local = tool.answer(base, "пароль", "bm25", 5, True, source)  # type: ignore[arg-type]
    assert code == 0 and source.calls == 0


def test_repl_prints_same_details_as_single_question(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    """Интерактивный режим показывает score и покрытие так же, как одиночный вопрос."""
    out = _repl(tool.load_base(_corpus(tmp_path)), ["пароль", ":quit"], monkeypatch, capsys)
    assert "score " in out and "покрытие" in out and "Вердикт:" in out


def test_repl_mode_switch_reranks_last_question(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    """:mode hybrid повторяет последний вопрос в новом режиме."""
    out = _repl(tool.load_base(_corpus(tmp_path)), ["пароль", ":mode hybrid", ":quit"], monkeypatch, capsys)
    assert "режим: hybrid" in out and "rrf " in out


def test_repl_show_and_top(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                           capsys: pytest.CaptureFixture[str]) -> None:
    """:top меняет число фрагментов, :show печатает полный текст, :show 0 — отказ."""
    lines = ["пароль", ":top 1", ":show 1", ":show 0", ":show 2", ":quit"]
    out = _repl(tool.load_base(_corpus(tmp_path)), lines, monkeypatch, capsys)
    assert "показываю 1 фрагмент" in out
    assert "длина пароля не менее восьми символов" in out
    assert out.count("есть только 1 фрагмент") == 2


def test_repl_ext_toggle_and_external_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                          capsys: pytest.CaptureFixture[str]) -> None:
    """:ext включает РуВики, и вопрос без ответа в базе уходит туда."""
    monkeypatch.setattr(tool, "WikiSource", _Found)
    out = _repl(tool.load_base(_corpus(tmp_path)), [":ext", "фотосинтез", ":quit"], monkeypatch, capsys)
    assert "РуВики: включена" in out and "Сценарий 2" in out


def test_repl_rejects_bad_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                   capsys: pytest.CaptureFixture[str]) -> None:
    """Неизвестная команда, неверный режим и :top вне диапазона не роняют сеанс."""
    lines = [":mode dense", ":top 50", ":show 1", ":bogus", ":quit"]
    out = _repl(tool.load_base(_corpus(tmp_path)), lines, monkeypatch, capsys)
    assert "режимы: bm25, hybrid" in out
    assert "нужно число от 1 до" in out
    assert "сначала задайте вопрос" in out
    assert "неизвестная команда" in out


def test_verdict_needs_two_matched_terms(tmp_path: Path) -> None:
    """Два термина вопроса, совпал один: «в базе есть» говорить нельзя."""
    base = tool.load_base(_corpus(tmp_path))
    found = tool.analyse(base.stems, ["парол", "отпуск"])
    assert found["coverage"] == pytest.approx(0.5)
    assert found["needed"] == 2
    assert found["in_corpus"] is False


def test_single_term_question_is_still_answerable(tmp_path: Path) -> None:
    """Вопрос из одного термина не должен отказывать: минимум два — только когда есть из чего."""
    base = tool.load_base(_corpus(tmp_path))
    found = tool.analyse(base.stems, ["парол"])
    assert found["needed"] == 1
    assert found["in_corpus"] is True


def test_second_pass_uses_synonyms_when_first_fails(tmp_path: Path) -> None:
    """Точные слова не нашли — второй проход берёт синонимы темы и меняет вердикт."""
    base = tool.load_base(_corpus(tmp_path))
    local = tool.answer_local(base, "как быстро уволиться")
    # В тестовом корпусе слова про увольнение нет: второй проход обязан состояться.
    assert local.expanded is True


def test_expanded_variants_close_the_term(tmp_path: Path) -> None:
    """Совпадение синонима засчитывается как совпадение термина."""
    base = tool.load_base(_corpus(tmp_path))
    found = tool.expanded_analyse(base.engine, base.stems, ["увол"])
    assert found["needed"] == 1


def test_verdict_output_states_the_gate(tmp_path: Path) -> None:
    """В выводе видно и долю, и сколько терминов должно совпасть."""
    base = tool.load_base(_corpus(tmp_path))
    text = tool.render_local(base, tool.answer_local(base, "Требования к паролям?"))
    assert "нужно >= 0.50" in text and "не меньше" in text
