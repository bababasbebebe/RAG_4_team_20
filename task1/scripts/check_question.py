"""Ручная проверка вопроса: ранжирование по локальной базе и переход в РуВики.

    python scripts/check_question.py "Какие требования к паролям?"
    python scripts/check_question.py "Что такое фотосинтез?"
    python scripts/check_question.py            # интерактивный режим, вопрос за вопросом

Сценарий 1: слова вопроса есть в базе -> лучшие фрагменты со score и покрытием.
Сценарий 2: слов в базе нет -> тот же вопрос уходит в РуВики.

Ранжирование делает `ragkb.search` (по умолчанию bm25, как в README), вердикт
«есть ли ответ в базе» ставится по покрытию слов вопроса, а не по score:
score BM25 не нормирован и на другом корпусе один порог по нему не сработает.

Коды возврата: 0 — ответ есть в базе или РуВики ответила, 1 — нет, 2 — неверный ввод.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ragkb.config import load_env_file  # noqa: E402
from ragkb.display import fragments, page_label, short_detail  # noqa: E402
from ragkb.external.query import content_words  # noqa: E402
from ragkb.external.settings import external_config  # noqa: E402
from ragkb.external.wiki import WikiSource  # noqa: E402
from ragkb.search.engine import SearchEngine  # noqa: E402
from ragkb.search.lexical import Hit  # noqa: E402
from ragkb.search.text import LOCAL_COVERAGE, LOCAL_MIN_MATCHED  # noqa: E402
from ragkb.synonyms import DEFAULT as SYNONYMS  # noqa: E402
from ragkb.tokenize import tokenize  # noqa: E402

# Слова вопроса, которые не сужают предмет: без их отсева порог покрытия бесполезен.
SCAFFOLD = frozenset("""что такое скажите расскажи расскажите подскажи подскажите объясни
    поясни можно нужно есть ли бывает какой какие какая сколько где когда""".split())
# Порог вердикта общий с /ask: доля совпавших слов и минимум два совпадения.
COVERAGE_MIN = LOCAL_COVERAGE
SNIPPET_CHARS = 170
DEFAULT_TOP = 5
MAX_TOP = 20
# Режимы, которые имеет смысл показывать вживую: baseline и прототип.
MODES = ("bm25", "hybrid")
DEFAULT_MODE = "bm25"
HELP = (":mode bm25|hybrid — режим ранжирования (повторит последний вопрос), :top N — сколько "
        "фрагментов, :show N — полный текст N-го, :ext — РуВики вкл/выкл, :docs — документы, "
        ":help — команды, :quit — выход")


@dataclass(slots=True)
class Base:
    """Поисковый движок и основы слов текста каждого фрагмента (без заголовочного пути)."""

    engine: SearchEngine
    stems: list[set[str]]
    load_s: float

    @property
    def rows(self) -> list[dict[str, Any]]:
        """Фрагменты в порядке индекса."""
        return self.engine.chunks


@dataclass(slots=True)
class LocalAnswer:
    """Результат по локальной базе: термины, вердикт и показанные фрагменты."""

    question: str
    mode: str
    terms: list[str]
    search_terms: list[str]
    found: dict[str, Any]
    best_position: int | None
    shown: list[tuple[int, Hit]]
    total: int
    bm25_place: dict[int, int]
    ngram_place: dict[int, int]
    expanded: bool = False


def text_stems(engine: SearchEngine) -> list[set[str]]:
    """Основы текста фрагментов из уже посчитанных частот: второй раз корпус не токенизируется."""
    own_counts: dict[str, Counter] = {}
    result: list[set[str]] = []
    for row, counts in zip(engine.chunks, engine.lexical.term_freq):
        crumb = row.get("breadcrumb") or ""
        crumb_counts = own_counts.get(crumb)
        if crumb_counts is None:
            crumb_counts = own_counts[crumb] = Counter(tokenize(crumb))
        stems = set(counts)
        # Основа, которая встречается только в заголовочном пути, тексту не принадлежит.
        for token, count in crumb_counts.items():
            if counts.get(token, 0) <= count:
                stems.discard(token)
        result.append(stems)
    return result


def load_base(out_dir: Path) -> Base:
    """Загружает фрагменты, строит обе ноги ранжирования и наборы основ."""
    path = out_dir / "index" / "chunks.jsonl"
    if not path.is_file():
        raise SystemExit(f"фрагменты не найдены: {path}\n"
                         f"соберите: .venv\\Scripts\\python.exe scripts\\ingest_cli.py build "
                         f"--out {out_dir}")
    started = time.perf_counter()
    engine = SearchEngine.load(str(path))
    return Base(engine=engine, stems=text_stems(engine), load_s=time.perf_counter() - started)


def question_terms(question: str) -> list[str]:
    """Основы содержательных слов вопроса без вопросительной оболочки."""
    terms: list[str] = []
    for word in content_words(question):
        if word.lower() in SCAFFOLD:
            continue
        for stem in tokenize(word):
            if stem not in terms:
                terms.append(stem)
    if terms:
        return terms
    return list(dict.fromkeys(tokenize(question)))


def related(term: str, other: str) -> bool:
    """Одна лемма: совпадение основы.

    Сравнение по префиксу пробовали и отказались: на этом корпусе 5 символов путали
    «университет» с «универсальный», 6 — «командировка» с «командир».
    """
    return term == other


def matched_terms(terms: list[str], stems: set[str],
                  variants: dict[str, list[str]] | None = None) -> list[str]:
    """Термины вопроса, которые есть в тексте фрагмента, с учётом синонимов темы."""
    def found(term: str) -> bool:
        """Совпал сам термин или его синоним."""
        candidates = [term, *(variants or {}).get(term, [])]
        return any(related(candidate, stem) for candidate in candidates for stem in stems)
    return [term for term in terms if found(term)]


def expanded_analyse(engine: SearchEngine, stems: list[set[str]], terms: list[str]) -> dict[str, Any]:
    """Разбор вопроса с синонимами темы: совпадение синонима закрывает термин."""
    query = engine.lexical.describe(" ".join(terms))
    # Синонимы сравниваем по тем же основам, что и слова вопроса: стеммер уже применён.
    variants = {term: (term, *[extra for extra in query.extras if extra in SYNONYMS.of(term)])
                for term in terms}
    per_term = {term: [index for index, chunk_stems in enumerate(stems)
                       if any(candidate in chunk_stems for candidate in variants[term])]
                for term in terms}
    counts: Counter = Counter()
    for ids in per_term.values():
        counts.update(ids)
    best = max(counts.values(), default=0)
    coverage = best / len(terms) if terms else 0.0
    needed = min(max(LOCAL_MIN_MATCHED, math.ceil(COVERAGE_MIN * len(terms))), len(terms)) if terms else 0
    return {"per_term": per_term, "absent": [term for term, ids in per_term.items() if not ids],
            "counts": counts, "best": best, "coverage": coverage, "needed": needed,
            "in_corpus": bool(terms) and coverage >= COVERAGE_MIN and best >= needed,
            "variants": {term: list(found) for term, found in variants.items()}}


def analyse(stems: list[set[str]], terms: list[str]) -> dict[str, Any]:
    """Где встречаются основы вопроса и наибольшее покрытие в одном фрагменте."""
    per_term = {term: [index for index, chunk_stems in enumerate(stems)
                       if any(related(term, stem) for stem in chunk_stems)]
                for term in terms}
    counts: Counter = Counter()
    for ids in per_term.values():
        counts.update(ids)
    best = max(counts.values(), default=0)
    coverage = best / len(terms) if terms else 0.0
    # Один термин из двух — не основание: «быстро» есть почти в любом документе.
    needed = min(max(LOCAL_MIN_MATCHED, math.ceil(COVERAGE_MIN * len(terms))), len(terms)) if terms else 0
    return {
        "per_term": per_term,
        "absent": [term for term, ids in per_term.items() if not ids],
        "counts": counts,
        "best": best,
        "coverage": coverage,
        "needed": needed,
        "in_corpus": bool(terms) and coverage >= COVERAGE_MIN and best >= needed,
    }


def answer_local(base: Base, question: str, mode: str = DEFAULT_MODE,
                 top: int = DEFAULT_TOP) -> LocalAnswer:
    """Ранжирует фрагменты, считает покрытие и вердикт по одному вопросу."""
    if mode not in MODES:
        raise ValueError(f"неизвестный режим {mode!r}, есть {', '.join(MODES)}")
    engine = base.engine
    terms = question_terms(question)
    found = analyse(base.stems, terms)
    # Второй проход с синонимами: только когда точные слова ответа не дали.
    expanded = False
    if not found["in_corpus"]:
        expanded = True
        found = expanded_analyse(engine, base.stems, terms)
    ranking = engine.rank(question, mode, pool=engine.size, expand=expanded)
    positions = ranking.positions
    shown = [(position, engine.lexical.hit(ranking.query, position, ranking.scores[position],
                                           ranking.parts.get(position, {})))
             for position in positions[:top]]
    # Лучший по покрытию — тот, что выше в выдаче; если в выдаче его нет, первый по корпусу.
    best_position = None
    if found["best"]:
        top_count = found["best"]
        best_position = next((position for position in positions
                              if found["counts"].get(position, 0) == top_count),
                             min(index for index, count in found["counts"].items()
                                 if count == top_count))
    bm25_place: dict[int, int] = {}
    ngram_place: dict[int, int] = {}
    if mode == "hybrid":
        # Места в каждой ноге: из них видно, откуда фрагмент пришёл в слияние.
        bm25_positions = engine.rank(question, "bm25", pool=engine.size).positions
        bm25_place = {position: place for place, position in enumerate(bm25_positions, start=1)}
        ngram_place = {position: place for place, position
                       in enumerate(engine.ngram.rank(question, engine.size), start=1)}
    return LocalAnswer(question=question, mode=mode, terms=terms, search_terms=ranking.query.search_terms,
                       expanded=expanded,
                       found=found, best_position=best_position, shown=shown, total=len(positions),
                       bm25_place=bm25_place, ngram_place=ngram_place)


def _score_line(answer: LocalAnswer, position: int, hit: Hit) -> str:
    """Score фрагмента: разложение BM25 по словам или места в ногах гибрида."""
    if answer.mode == "bm25":
        parts = " + ".join(f"{term} {value:.2f}" for term, value
                           in sorted(hit.contributions.items(), key=lambda item: -item[1]))
        return f"score {hit.score:.2f}" + (f" = {parts}" if parts else "")
    bm25 = answer.bm25_place.get(position)
    ngram = answer.ngram_place.get(position)
    legs = [f"bm25 место {bm25}" if bm25 else "bm25 —", f"ngram место {ngram}" if ngram else "ngram —"]
    return f"rrf {hit.score:.4f} ({', '.join(legs)})"


def render_local(base: Base, answer: LocalAnswer) -> str:
    """Один формат для одного вопроса и для интерактивного режима."""
    found = answer.found
    terms = answer.terms
    lines = [f"Режим:      {answer.mode}" + (" (baseline)" if answer.mode == "bm25" else " (bm25 + ngram, RRF)"),
             f"Проход:     {'второй, с синонимами темы' if answer.expanded else 'первый, точные слова'}",
             f"Поиск по:   {', '.join(answer.search_terms) or '—'}",
             f"Вердикт по: {', '.join(terms)}"]
    verdict = "в базе есть" if found["in_corpus"] else "в базе нет"
    line = (f"Вердикт:    {verdict} — покрытие {found['coverage']:.2f} "
            f"({found['best']} из {len(terms)}, нужно >= {COVERAGE_MIN:.2f} "
            f"и не меньше {found['needed']} совпавших)")
    if answer.best_position is not None:
        line += f", лучший по покрытию {base.rows[answer.best_position]['chunk_id']}"
    lines.append(line)
    if found["absent"]:
        lines.append(f"Нет в базе ни разу: {', '.join(found['absent'])}")
    if answer.expanded and found.get("variants"):
        added = [f"{term} → {', '.join(other for other in variants if other != term)}"
                 for term, variants in found["variants"].items()
                 if any(other != term for other in variants)]
        if added:
            lines.append(f"Синонимы темы: {'; '.join(added)}")
    lines.append("")
    if not answer.shown:
        lines.append("Ни один фрагмент не содержит слов вопроса.")
        return "\n".join(lines)
    title = "Фрагменты" if found["in_corpus"] else "Ближайшие фрагменты (ответа в них нет)"
    lines.append(f"{title}, показано {len(answer.shown)} из {answer.total} в выдаче:")
    variants = found.get("variants")
    for number, (position, hit) in enumerate(answer.shown, start=1):
        row = hit.chunk
        matched = matched_terms(terms, base.stems[position], variants)
        coverage = len(matched) / len(terms) if terms else 0.0
        lines.append(f"{number}. {row['doc_id']} · {(row.get('title') or '')[:60]} · "
                     f"{page_label(row.get('page'))} · {row.get('chunk_id')}")
        lines.append(f"   {_score_line(answer, position, hit)} · покрытие {coverage:.2f}"
                     f" (совпало: {', '.join(matched) or '—'})")
        note = ""
        if hit.title_only:
            note = "  (слово только в заголовке, в тексте его нет)"
        elif not hit.informational:
            note = "  (строка таблицы или обрывок предложения)"
        # Цитата дословная, переносы строк заменены пробелом только для печати.
        quote = " ".join(hit.excerpt.split())
        lines.append(f"   «{quote}»{'…' if hit.truncated else ''}{note}")
    return "\n".join(lines)


def render_external(status: Any) -> str:
    """Что вернул внешний источник, включая отказ и сбой."""
    lines = ["Наружу уходит только текст вопроса; локальные документы не передаются",
             f"Статус:    {status.status} · {status.confidence_label or '—'} "
             f"({status.confidence:.2f}) · {status.latency_ms} мс"]
    if status.query_used:
        lines.append(f"Запрос:    {status.query_used!r}")
    if status.detail:
        lines.append(f"Детали:    {short_detail(status.detail)}")
    for passage in status.passages:
        lines += ["", f"  {passage.title} · оценка {passage.score:.2f} · {passage.lang or '—'}",
                  f"  {passage.url}",
                  f"  {' '.join(passage.text.split())[:SNIPPET_CHARS]}…"]
    return "\n".join(lines)


def ask_external(source: WikiSource, question: str) -> tuple[int, str]:
    """Запрос в РуВики: сбой превращается в текст и код 1, а не в исключение."""
    try:
        status = source.search(question, k=2)
    except Exception as exc:  # noqa: BLE001 - сбой сети не должен ронять инструмент
        return 1, f"Внешний источник недоступен: {type(exc).__name__}: {exc}"
    return (0 if status.status == "ok" else 1), render_external(status)


def answer(base: Base, question: str, mode: str, top: int, external: bool,
           source: WikiSource | None) -> tuple[int, str, LocalAnswer | None]:
    """Полный ответ на вопрос: локальная база, при отрицательном вердикте — РуВики."""
    if not question_terms(question):
        return 2, "В вопросе нет слов, которые можно искать. Пример: check.bat \"отпуск\"", None
    local = answer_local(base, question, mode, top)
    scenario = "Сценарий 1: ответ есть в локальной базе" if local.found["in_corpus"] \
        else "Слова вопроса в локальной базе не найдены"
    text = [f"--- {scenario} ---", render_local(base, local)]
    if local.found["in_corpus"]:
        return 0, "\n".join(text), local
    if not external or source is None:
        text += ["", "Внешний источник выключен: --external в командной строке или :ext здесь"]
        return 1, "\n".join(text), local
    code, external_text = ask_external(source, question)
    text += ["", "--- Сценарий 2: тот же вопрос уходит в РуВики ---", external_text]
    return code, "\n".join(text), local


def ask_once(question: str, out_dir: Path, external: bool, base_url: str | None,
             mode: str = DEFAULT_MODE, top: int = DEFAULT_TOP) -> int:
    """Один вопрос из командной строки."""
    base = load_base(out_dir)
    print(f"Индекс: {base.engine.size} фрагментов загружен за {base.load_s:.1f} с")
    print(f"Вопрос:     {question}")
    source = WikiSource(external_config(base_url=base_url)) if external else None
    code, text, _local = answer(base, question, mode, top, external, source)
    print(text)
    return code


def _docs(base: Base) -> str:
    """Список документов с названиями."""
    titles: dict[str, str] = {}
    for row in base.rows:
        titles.setdefault(row["doc_id"], row.get("title") or "")
    lines = [f"{len(titles)} документов:"]
    lines += [f"  {doc_id:14s} {title[:80]}" for doc_id, title in sorted(titles.items())]
    return "\n".join(lines)


def _show(base: Base, local: LocalAnswer | None, argument: str) -> str:
    """Полный текст N-го фрагмента последнего ответа."""
    if local is None or not local.shown:
        return "сначала задайте вопрос"
    try:
        number = int(argument)
    except ValueError:
        return "нужен номер: :show 1"
    if not 1 <= number <= len(local.shown):
        return f"есть только {len(local.shown)} {fragments(len(local.shown))}"
    _position, hit = local.shown[number - 1]
    row = hit.chunk
    return (f"{row.get('chunk_id')} · {row['doc_id']} · {page_label(row.get('page'))}\n"
            f"{row.get('breadcrumb') or ''}\n\n{row.get('text') or ''}")


def _repl(base: Base, external: bool, base_url: str | None, mode: str, top: int) -> int:
    """Интерактивный режим: тот же вывод, что у одного вопроса, плюс команды."""
    # Один источник на весь сеанс: кэш и предохранитель работают между вопросами.
    source = WikiSource(external_config(base_url=base_url))
    print(f"{base.engine.size} фрагментов загружено за {base.load_s:.1f} с. "
          f"Режим {mode}, показываю {top}, РуВики {'включена' if external else 'выключена'}.")
    print(HELP)
    last_question = ""
    last: LocalAnswer | None = None
    while True:
        try:
            raw = input("\nВопрос> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not raw:
            continue
        if raw.startswith(":"):
            command, _, argument = raw[1:].strip().partition(" ")
            command, argument = command.lower(), argument.strip()
            if command in {"quit", "q", "exit"}:
                return 0
            if command == "help":
                print(HELP)
            elif command == "ext":
                external = not external
                print(f"РуВики: {'включена' if external else 'выключена'}")
            elif command == "docs":
                print(_docs(base))
            elif command == "top":
                if argument.isdigit() and 1 <= int(argument) <= MAX_TOP:
                    top = int(argument)
                    print(f"показываю {top} {fragments(top)}")
                    if last_question:
                        last = answer_local(base, last_question, mode, top)
                        print(render_local(base, last))
                else:
                    print(f"нужно число от 1 до {MAX_TOP}: :top 3")
            elif command == "show":
                print(_show(base, last, argument))
            elif command == "mode":
                choice = argument.lower() or ("hybrid" if mode == "bm25" else "bm25")
                if choice not in MODES:
                    print(f"режимы: {', '.join(MODES)}")
                    continue
                mode = choice
                print(f"режим: {mode}")
                if last_question:
                    # Тот же вопрос в новом режиме: видно, как меняется порядок.
                    last = answer_local(base, last_question, mode, top)
                    print(render_local(base, last))
            else:
                print(f"неизвестная команда. {HELP}")
            continue
        last_question = raw
        _code, text, last = answer(base, raw, mode, top, external, source)
        print(text)


def main(argv: list[str] | None = None) -> int:
    """Точка входа: ручная проверка вопроса по двум сценариям."""
    parser = argparse.ArgumentParser(prog="check_question", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="*", help="вопрос; без него откроется интерактивный режим")
    parser.add_argument("--out", default="out/dataset_a", help="папка собранного корпуса")
    parser.add_argument("--mode", choices=MODES, default=DEFAULT_MODE, help="режим ранжирования")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP, help=f"сколько фрагментов, 1..{MAX_TOP}")
    parser.add_argument("--external", action="store_true",
                        help="включить РуВики, даже если EXTERNAL_ENABLED=false")
    parser.add_argument("--no-external", action="store_true", help="только локальная база")
    parser.add_argument("--base-url", default=None, help="адрес MediaWiki вместо значения из конфига")
    args = parser.parse_args(argv)
    # .env из корня проекта: уже заданные переменные окружения главнее файла.
    load_env_file(REPO_ROOT / ".env")
    # Сбой источника уже виден в строке «Статус»: дублировать его предупреждением в stderr незачем.
    logging.getLogger("ragkb").setLevel(logging.ERROR)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    if not 1 <= args.top <= MAX_TOP:
        print(f"--top должен быть от 1 до {MAX_TOP}")
        return 2
    # По умолчанию политика из EXTERNAL_ENABLED: local_first, РуВики только при отрицательном вердикте.
    external = False if args.no_external else (args.external or external_config().enabled)
    out_dir = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    question = " ".join(args.question).strip()
    # Аргумент передан, но пустой — это неверный ввод, а не приглашение к диалогу.
    if args.question and not question:
        print("Пустой вопрос. Пример: check.bat \"отпуск\"")
        return 2
    if question:
        return ask_once(question, out_dir, external, args.base_url, args.mode, args.top)
    return _repl(load_base(out_dir), external, args.base_url, args.mode, args.top)


if __name__ == "__main__":
    raise SystemExit(main())
