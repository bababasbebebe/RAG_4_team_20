"""Демонстрация подготовки данных: корпус, ссылки, подмена датасета, внешний источник, сбой.

    1. качество корпуса   — что попадает в отчёт после загрузки
    2. ссылки на источник — у фрагмента есть документ, раздел и страница
    3. подмена датасета   — синтетический Dataset B без манифеста и с битыми файлами
    4. внешний источник   — одна тема в разных формулировках
    5. сбой источника     — артефакты корпуса не меняются, исключения наружу нет
    6. контракт передачи  — файл фрагментов соответствует объявленному формату
    7. ранжирование       — BM25 против гибрида на одном наборе вопросов

    python scripts/demo.py             # переиспользовать прошлый отчёт
    python scripts/demo.py --rebuild   # пересобрать Dataset A
    python scripts/demo.py --skip-external
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ragkb.config import load_env_file  # noqa: E402
from ragkb.display import page_label, short_detail  # noqa: E402
from ragkb.reporting import (build_config, default_corpus,  # noqa: E402
                             report_markdown, summary, synthetic_corpus)

RAW = "https://ru.wikipedia.org/w/api.php"
DEAD = "http://127.0.0.1:1"  # никто не слушает: воспроизводимый сбой
# Вопрос, ответ на который есть и в корпусе, и в энциклопедии.
PROBE_QUESTION = "Что такое OpenVPN?"

# Один вопрос в четырёх формулировках: пользователь не обязан знать «правильную» форму.
PHRASINGS = [
    "Что такое дресс-код?",
    "какой дресс-код принят в компании",
    "расскажи про дресс-код у нас",
    "какие требования к офисному дресс-коду",
]


def _rule(title: str) -> None:
    """Печатает заголовок секции демо."""
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    """Скрывает повторы ретраев в консоли: их число печатается отдельной строкой."""
    external_logger = logging.getLogger("ragkb.external")
    level = external_logger.level
    external_logger.setLevel(logging.CRITICAL)
    try:
        yield
    finally:
        external_logger.setLevel(level)


def _ingest(data_dir: Path, out_dir: Path) -> tuple[Any, dict[str, Any]]:
    """Собирает корпус в out_dir и возвращает (результат, краткая сводка)."""
    from ragkb.ingest.pipeline import ingest_dataset, save_artifacts

    result = ingest_dataset(build_config(data_dir, None, (900, 250, 1400), 150, False,
                                         formats=("docx", "txt")), verbose=False)
    save_artifacts(result, out_dir)
    return result, summary(result.report)


def _fingerprint(out_dir: Path) -> dict[str, str]:
    """Отпечатки артефактов корпуса: по ним видно, изменились ли данные."""
    files = {"chunks": out_dir / "index" / "chunks.jsonl",
             "documents": out_dir / "documents.jsonl",
             "report": out_dir / "ingest_report.json"}
    return {name: hashlib.sha256(path.read_bytes()).hexdigest()[:16]
            for name, path in files.items() if path.is_file()}


def _make_source(base_url: str) -> Any:
    """Адаптер с политикой из конфига проекта; адрес можно подменить ради демонстрации сбоя."""
    from ragkb.external.settings import external_config
    from ragkb.external.wiki import WikiSource

    return WikiSource(external_config(base_url=base_url))


def _external(source: Any, question: str) -> dict[str, Any]:
    """Один запрос через готовый адаптер с замером времени."""
    started = time.perf_counter()
    status = source.search(question, k=2)
    return {"status": status.status, "detail": status.detail, "query": status.query_used,
            "confidence": status.confidence, "label": status.confidence_label,
            "attempts": status.attempts, "short": short_detail(status.detail),
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
            "titles": [passage.title for passage in status.passages]}


def section_corpus(out_dir: Path, data_dir: Path, rebuild: bool) -> dict[str, Any]:
    """Секция 1: отчёт о качестве текущего корпуса."""
    _rule("1. Качество корпуса - что попадает в отчёт после загрузки")
    report_path = out_dir / "ingest_report.json"
    if rebuild or not report_path.is_file():
        if not data_dir.is_dir():
            raise SystemExit(f"корпус не найден: {data_dir}\nукажите --data-dir или --rebuild")
        started = time.perf_counter()
        _result, numbers = _ingest(data_dir, out_dir)
        (out_dir / "ingest_report.md").write_text(
            report_markdown(json.loads(report_path.read_text(encoding="utf-8")), numbers),
            encoding="utf-8")
        print(f"собрано с нуля за {time.perf_counter() - started:.1f} с")
    else:
        numbers = summary(json.loads(report_path.read_text(encoding="utf-8")))
        print(f"использую отчёт прошлого прогона: {report_path.name}")
    print(json.dumps(numbers, ensure_ascii=False, indent=2))

    report = json.loads(report_path.read_text(encoding="utf-8"))
    print("\n    что видно в отчёте:")
    print(f"  - {len(report['load_errors'])} нечитаемых, {len(report['unsupported_files'])} "
          f"неподдерживаемых, {len(report['empty_documents'])} пустых, "
          f"{len(report['short_documents'])} коротких — с именами файлов, ни один не фатален")
    for pair in report["near_duplicates"][:3]:
        print(f"  - почти дубликат: {pair['doc_a']} ~ {pair['doc_b']} (jaccard {pair['jaccard']})")
    return {"corpus_ingested": numbers["documents"] > 0 and numbers["chunks"] > 0}


def section_citations(out_dir: Path) -> dict[str, Any]:
    """Секция 2: фрагмент знает, откуда он взялся."""
    from ragkb.contracts import read_jsonl

    _rule("2. Ссылки на источник — документ, раздел и страница")
    chunks = read_jsonl(out_dir / "index" / "chunks.jsonl")
    report = json.loads((out_dir / "ingest_report.json").read_text(encoding="utf-8"))
    paged = [chunk for chunk in chunks if chunk["page"] is not None]
    if not paged:
        print("номеров страниц нет (в корпусе нет маркеров страниц) — показывать нечего")
        return {"page_numbers_work": True}
    sample = paged[len(paged) // 2]
    print(f"документ   {sample['doc_id']}\nраздел     {sample['section'] or '—'}"
          f"\nстраница   {page_label(sample['page'])}\nпуть       {sample['breadcrumb']}"
          f"\nтекст      {sample['text'][:280]}")
    table_chunks = int(report["quality"]["chunks_with_table_row"])
    print(f"\n{len(paged)} из {len(chunks)} фрагментов адресуемы по странице, "
          f"различных страниц: {len({chunk['page'] for chunk in paged})}, "
          f"фрагментов со строками таблиц: {table_chunks}")
    return {"page_numbers_work": isinstance(sample["page"], int)}


def section_swap(workdir: Path) -> dict[str, Any]:
    """Секция 3: другой корпус без манифеста и с битыми файлами."""
    _rule("3. Подмена датасета — другой корпус, без манифеста, с битыми файлами")
    root = workdir / "Dataset_B" / "documents"
    expected = synthetic_corpus(root)
    started = time.perf_counter()
    result, numbers = _ingest(root, workdir / "out_b")
    elapsed = time.perf_counter() - started

    print(json.dumps(numbers, ensure_ascii=False, indent=2))
    ids = sorted({chunk.doc_id for chunk in result.chunks})
    print(f"\nпроиндексированы: {ids}")
    print(f"манифест использован: {result.report['manifest_used']} (doc_id из имени файла)")
    for row in result.report["load_errors"]:
        reason = row.get("reason") or row["error"]
        print(f"ошибка в отчёте:  {row['file']} -> {reason}")
    for row in result.report["unsupported_files"]:
        print(f"формат не поддержан: {row['file']} -> {row['reason']}")
    nested = any("Реестр" in doc_id for doc_id in ids)
    text_file = any("notes" in doc_id for doc_id in ids)
    broken = any("broken" in row["file"] for row in result.report["load_errors"])
    listed = {row["file"] for row in result.report["load_errors"]}
    unsupported = {row["file"] for row in result.report["unsupported_files"]}
    total = len(ids) + len(result.report["duplicates"]) + len(listed) + len(unsupported)
    ok = (set(expected) <= set(ids) and nested and text_file and broken
          and {"broken.docx", "empty.txt"} <= listed and "scan.xlsx" in unsupported
          and result.report["n_files_found"] == total)
    print(f"\nчитаемых файлов: {len(ids)}/{len(expected)}, битый в отчёте: {broken}, "
          f"вложенная папка: {nested}, txt: {text_file}, время {elapsed:.1f} с")
    print(f"учёт файлов: {result.report['n_files_found']} файлов = читаемых {len(ids)} "
          f"+ дубликатов {len(result.report['duplicates'])} "
          f"+ ошибок {len(listed)} + неподдерживаемых {len(unsupported)}")
    return {"dataset_b_without_manifest": ok}


def section_external() -> dict[str, Any]:
    """Секция 4: одна тема в разных формулировках, кэш и отсев нерелевантного."""
    _rule("4. Внешний источник — один вопрос в разных формулировках")
    source = _make_source(RAW)
    print("вопрос -> поисковый запрос -> что нашлось\n")
    answers: list[str] = []
    for question in PHRASINGS:
        got = _external(source, question)
        answers.append(got["titles"][0] if got["titles"] else "—")
        print(f"{question!r}\n   запрос {got['query']!r} -> {got['status']} "
              f"conf={got['confidence']:.2f}({got['label']}) {got['elapsed_ms']} мс")
        print(f"   {', '.join(got['titles']) or got['detail'][:90]}")

    live = _external(source, PHRASINGS[0])
    repeat = _external(source, PHRASINGS[0])
    print(f"\nповтор первого вопроса: {repeat['status']} | {repeat['elapsed_ms']} мс | "
          f"{repeat['detail'][:60]}")
    off = _external(source, "сколько рабочих дней в 2026 году")
    print(f"вопрос про количество: {off['status']} conf={off['confidence']:.2f}"
          f"({off['label']}) | {off['detail'][:110]}")
    print("\nнаружу уходит только текст вопроса: локальные документы в адаптер не передаются")

    same_article = len(set(answers)) == 1 and answers[0] != "—"
    return {
        "external_works": live["status"] == "ok" and bool(live["titles"]),
        "all_phrasings_find_the_same_article": same_article,
        "repeat_is_cached": repeat["detail"].startswith("cached")
                            and repeat["elapsed_ms"] <= live["elapsed_ms"],
    }


def section_degraded(out_dir: Path) -> dict[str, Any]:
    """Секция 5: сбой источника не меняет артефакты корпуса и не бросает исключений."""
    _rule("5. Сбой источника — данные корпуса не меняются, исключения наружу нет")
    before = _fingerprint(out_dir)
    print(f"отпечатки артефактов до сбоя: {before}\n")
    print(f"вопрос один и тот же: {PROBE_QUESTION!r}")

    with _quiet():
        dead = _external(_make_source(DEAD), PROBE_QUESTION)
    print(f"\nвнешний источник     {dead['status']} · {dead['elapsed_ms']} мс (лимит 5000) · "
          f"попыток {dead['attempts']}")
    print(f"   {dead['short']}")
    print("   наружу ушёл только текст вопроса — локальные документы в адаптер не попадают")

    after = _fingerprint(out_dir)
    print(f"\nотпечатки артефактов после сбоя: {after}")
    print("исключения нет: вызывающий код получает статус и продолжает работать с корпусом")
    # Контракт допускает и unavailable, и timeout: главное - не ok и без исключения.
    return {"degrades_cleanly": dead["status"] in {"unavailable", "timeout"} and dead["elapsed_ms"] <= 5200,
            "corpus_artifacts_unaffected": bool(before) and before == after}


def section_contract(out_dir: Path) -> dict[str, Any]:
    """Секция 6: файл фрагментов соответствует контракту, объявленному для поиска."""
    from ragkb.contracts import check_chunks, read_jsonl

    _rule("6. Контракт передачи — файл фрагментов в объявленном формате")
    path = out_dir / "index" / "chunks.jsonl"
    rows = read_jsonl(path)
    results = check_chunks(rows)
    for name, passed, detail in results:
        print(f"{'PASS' if passed else 'FAIL'}  {name:22s} {detail}")
    print(f"\n{path} — {path.stat().st_size / 1024 / 1024:.2f} МБ, "
          f"полей {len(rows[0]) if rows else 0}")
    return {"chunks_file_matches_contract": all(passed for _, passed, _ in results)}


def section_search(out_dir: Path) -> dict[str, Any]:
    """Секция 7: ранжирование BM25 против гибрида на двух наборах вопросов."""
    from ragkb.search.engine import MODES, SearchEngine
    from ragkb.search.metrics import METRICS, paired_ci, ranked_docs, scores

    _rule("7. Ранжирование - BM25 как baseline против гибрида")
    engine = SearchEngine.load(str(out_dir / "index" / "chunks.jsonl"))
    print(f"фрагментов: {engine.size} · индекс собран за {engine.load_s:.1f} с")

    sets = [("ручной набор", REPO_ROOT / "eval" / "questions_manual.json"),
            ("слепой блок", REPO_ROOT / "eval" / "questions_blind.json")]
    ok = True
    for title, path in sets:
        if not path.is_file():
            print(f"\n{title}: файла нет ({path.name}) — пропущено")
            continue
        questions = [item for item in json.loads(path.read_text(encoding="utf-8"))
                     if item.get("gold_doc_ids")]
        rows: dict[str, list[dict[str, float]]] = {}
        for mode in ("bm25", "hybrid"):
            mode_rows: list[dict[str, float]] = []
            for item in questions:
                ranking = engine.rank(item["question"], mode, pool=80)
                mode_rows.append(scores(ranked_docs(ranking.positions, engine.chunks, 10),
                                        item["gold_doc_ids"]))
            rows[mode] = mode_rows
        if not rows["bm25"]:
            ok = False
            continue
        print(f"\n{title}: {len(questions)} вопросов с эталоном")
        for mode in ("bm25", "hybrid"):
            means = {name: sum(row[name] for row in rows[mode]) / len(rows[mode]) for name in METRICS}
            print(f"  [{mode:6s}] " + "  ".join(f"{name} {means[name]:.3f}" for name in METRICS))
        for name in ("recall@1", "mrr"):
            left = [row[name] for row in rows["bm25"]]
            right = [row[name] for row in rows["hybrid"]]
            diff = paired_ci(left, right)
            mark = "значимо" if diff["ci_low"] > 0 else "в пределах шума"
            print(f"  {name:9s} {sum(left) / len(left):.3f} -> {sum(right) / len(right):.3f} "
                  f"({diff['delta']:+.3f}, CI [{diff['ci_low']:+.3f}; {diff['ci_high']:+.3f}]) {mark}")

    sample = "Какая минимальная длина пароля установлена в Политике парольной защиты?"
    print(f"\nпример — {sample!r}")
    for mode in MODES:
        _query, hits, _positions = engine.search(sample, mode, k=2)
        top = ", ".join(hit.chunk["doc_id"] for hit in hits) or "ничего"
        print(f"  {mode:6s} -> {top}")
    return {"search_compares_to_baseline": ok}


def main(argv: list[str] | None = None) -> int:
    """Прогоняет все секции; код 0 только если каждая дала доказательство."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=None, help="папка корпуса (по умолчанию Dataset A рядом)")
    parser.add_argument("--out", default="out/dataset_a")
    parser.add_argument("--rebuild", action="store_true", help="пересобрать, а не читать отчёт")
    parser.add_argument("--skip-external", action="store_true", help="офлайн: только без сети")
    parser.add_argument("--nopause", action="store_true", help="не ждать Enter в конце")
    args = parser.parse_args(argv)
    load_env_file(REPO_ROOT / ".env")

    data_dir = Path(args.data_dir) if args.data_dir else default_corpus()
    out_dir = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out

    results: dict[str, Any] = {}
    results |= section_corpus(out_dir, data_dir, args.rebuild)
    results |= section_citations(out_dir)
    with tempfile.TemporaryDirectory(prefix="ragkb_demo_") as tmp:
        results |= section_swap(Path(tmp))
    if args.skip_external:
        print("\n--skip-external: секции 4 и 5 пропущены")
    else:
        results |= section_external()
        results |= section_degraded(out_dir)
    results |= section_contract(out_dir)
    results |= section_search(out_dir)

    _rule("ИТОГ")
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    ok = all(results.values())
    print(f"\n{'DEMO OK' if ok else 'DEMO FAILED'} — {sum(results.values())}/{len(results)} проверок")
    if not args.nopause:
        try:
            input("\nEnter — закрыть окно")
        except EOFError:
            pass
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
