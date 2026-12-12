"""Просмотр собранного корпуса: что лежит в базе и что получилось после чанкинга.

    python scripts/inspect_cli.py docs
    python scripts/inspect_cli.py show A-HR-006
    python scripts/inspect_cli.py chunk A-HR-006::c0003
    python scripts/inspect_cli.py find "парол"
    python scripts/inspect_cli.py stats
    python scripts/inspect_cli.py check

Инструмент ничего не ранжирует и не оценивает релевантность: он показывает данные
и проверяет контракт файла фрагментов. Подбор фрагментов под вопрос — задача поиска.

Коды возврата: 0 — данные найдены, 1 — не найдено, 2 — неверный ввод.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ragkb.contracts import check_chunks, read_jsonl
from ragkb.display import fragments, page_label

TEXT_PREVIEW = 160


def load_corpus(out_dir: Path) -> tuple[list[dict[str, Any]], Path]:
    """Читает файл фрагментов и подсказывает команду сборки, если его нет."""
    path = out_dir / "index" / "chunks.jsonl"
    if not path.is_file():
        raise SystemExit(f"фрагменты не найдены: {path}\n"
                         f"соберите: .venv\\Scripts\\python.exe scripts\\ingest_cli.py build "
                         f"--data-dir <папка с документами> --out {out_dir}")
    return read_jsonl(path), path


def documents(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Сводка по документам: сколько фрагментов, страниц и разделов у каждого."""
    summary: dict[str, dict[str, Any]] = {}
    for row in rows:
        item = summary.setdefault(row["doc_id"], {
            "title": row.get("title") or "", "topic": row.get("topic") or "",
            "chunks": 0, "chars": 0, "sections": set(), "pages": set(),
        })
        item["chunks"] += 1
        item["chars"] += int(row.get("n_chars") or 0)
        if row.get("section"):
            item["sections"].add(row["section"])
        if row.get("page") is not None:
            item["pages"].add(row["page"])
    return summary


def render_docs(rows: list[dict[str, Any]], limit: int = 200) -> str:
    """Таблица документов корпуса — с этого начинается любой вопрос к данным."""
    summary = documents(rows)
    lines = [f"{len(summary)} документов, {len(rows)} фрагментов", "",
             f"{'doc_id':14s} {'фраг.':>5s} {'симв.':>7s} {'разд.':>5s} {'стр.':>5s}  тема и название"]
    for doc_id, item in sorted(summary.items())[:limit]:
        pages = f"{min(item['pages'])}-{max(item['pages'])}" if item["pages"] else "—"
        lines.append(f"{doc_id:14s} {item['chunks']:5d} {item['chars']:7d} "
                     f"{len(item['sections']):5d} {pages:>5s}  "
                     f"{item['topic'] or '—'} · {item['title'][:60]}")
    if len(summary) > limit:
        lines.append(f"... и ещё {len(summary) - limit}")
    return "\n".join(lines)


def render_doc(rows: list[dict[str, Any]], doc_id: str) -> str:
    """Все фрагменты одного документа по порядку: id, раздел, страница, начало текста."""
    picked = sorted((row for row in rows if row["doc_id"] == doc_id), key=lambda row: row.get("order") or 0)
    if not picked:
        known = sorted({row["doc_id"] for row in rows})
        return f"документ не найден: {doc_id}\nесть: {', '.join(known[:20])}"
    head = picked[0]
    lines = [f"{doc_id} · {head.get('title') or '—'} · тема {head.get('topic') or '—'}",
             f"фрагментов {len(picked)}", ""]
    for row in picked:
        first_line = " ".join((row.get("text") or "").split())[:TEXT_PREVIEW]
        lines.append(f"{row['chunk_id']:22s} {page_label(row.get('page')):8s} "
                     f"{int(row.get('n_chars') or 0):5d}  {first_line}")
    return "\n".join(lines)


def render_chunk(rows: list[dict[str, Any]], chunk_id: str) -> str:
    """Полный текст фрагмента с адресом и длиной — то, что увидит цитата."""
    for row in rows:
        if row["chunk_id"] == chunk_id:
            section = row.get("section") or "—"
            # Раздел совпадает с названием, когда в документе один заголовок: не дублируем.
            where = page_label(row.get("page"))
            head = f"{row['chunk_id']} · {row['doc_id']} · {where} · {row.get('n_chars')} симв."
            if section and section != row.get("title"):
                head += f"\nраздел: {section}"
            return f"{head}\nbreadcrumb: {row.get('breadcrumb') or '—'}\n\n{row.get('text') or ''}"
    return f"фрагмент не найден: {chunk_id}"


def render_find(rows: list[dict[str, Any]], needle: str, limit: int = 10) -> tuple[str, int]:
    """Где встречается подстрока: обычный скан файла, без весов и без ранжирования."""
    probe = needle.strip().lower().replace("ё", "е")
    if not probe:
        return "пустая подстрока", 0
    hits = [row for row in rows if probe in (row.get("text") or "").lower().replace("ё", "е")]
    lines = [f"подстрока {needle!r}: {len(hits)} {fragments(len(hits))} из {len(rows)}", "",
             "это скан файла, а не ранжирование: порядок — документ и номер фрагмента", ""]
    for row in hits[:limit]:
        index = (row.get("text") or "").lower().replace("ё", "е").find(probe)
        start = max(0, index - 60)
        piece = " ".join((row.get("text") or "")[start:index + len(probe) + 80].split())
        lines.append(f"{row['chunk_id']:22s} {page_label(row.get('page')):8s} ...{piece}...")
    if len(hits) > limit:
        lines.append(f"... и ещё {len(hits) - limit}")
    return "\n".join(lines), len(hits)


def render_stats(rows: list[dict[str, Any]]) -> str:
    """Распределения, по которым видно форму корпуса."""
    summary = documents(rows)
    lengths = sorted(int(row.get("n_chars") or 0) for row in rows)
    pages = [row["page"] for row in rows if row.get("page") is not None]
    topics: Counter[str] = Counter(item["topic"] or "unknown" for item in summary.values())
    per_doc = sorted(item["chunks"] for item in summary.values())
    median = lengths[len(lengths) // 2] if lengths else 0
    return "\n".join([
        f"документов {len(summary)}, фрагментов {len(rows)}",
        f"размер фрагмента: средний {sum(lengths) // max(1, len(lengths))}, "
        f"медиана {median}, от {lengths[0] if lengths else 0} до {lengths[-1] if lengths else 0}",
        f"фрагментов на документ: медиана {per_doc[len(per_doc) // 2] if per_doc else 0}, "
        f"максимум {max(per_doc) if per_doc else 0}",
        f"с номером страницы {len(pages)} ({len(set(pages))} различных страниц)",
        f"со строками таблиц {sum(1 for row in rows if ' | ' in (row.get('text') or ''))}",
        "темы: " + ", ".join(f"{name} {count}" for name, count in topics.most_common()),
    ])


def render_check(rows: list[dict[str, Any]], path: Path) -> tuple[str, bool]:
    """Проверки контракта файла фрагментов: состав полей, типы, уникальность id."""
    checks = check_chunks(rows)
    lines = [f"контракт {path.name}: {len(rows)} строк", ""]
    for name, passed, detail in checks:
        lines.append(f"{'PASS' if passed else 'FAIL'}  {name:22s} {detail}")
    ok = all(passed for _, passed, _ in checks)
    lines += ["", "OK" if ok else "FAILED: " + ", ".join(name for name, passed, _ in checks if not passed)]
    return "\n".join(lines), ok


def _repl(rows: list[dict[str, Any]], path: Path) -> int:
    """Интерактивный просмотр корпуса: команды без ранжирования."""
    print(render_docs(rows))
    print("\nКоманды: :show DOC_ID, :chunk CHUNK_ID, :find текст, :stats, :check, :docs, :quit\n")
    while True:
        try:
            raw = input("Просмотр> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not raw:
            continue
        if raw.startswith(":"):
            command, _, argument = raw[1:].partition(" ")
            command = command.lower()
            if command in {"quit", "q", "exit"}:
                return 0
            if command == "help":
                print(":show DOC_ID — фрагменты документа\n:chunk CHUNK_ID — полный текст\n"
                      ":find текст — где встречается подстрока\n:stats — распределения\n"
                      ":check — контракт файла\n:docs — список документов")
            elif command == "docs":
                print(render_docs(rows))
            elif command == "show":
                print(render_doc(rows, argument.strip()))
            elif command == "chunk":
                print(render_chunk(rows, argument.strip()))
            elif command == "find":
                print(render_find(rows, argument)[0])
            elif command == "stats":
                print(render_stats(rows))
            elif command == "check":
                print(render_check(rows, path)[0])
            else:
                print("неизвестная команда, :help")
        else:
            print(render_find(rows, raw))
        print()


def main(argv: list[str] | None = None) -> int:
    """Точка входа: просмотр корпуса и проверка контракта фрагментов."""
    parser = argparse.ArgumentParser(prog="inspect_cli", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default=None,
                        choices=["docs", "show", "chunk", "find", "stats", "check"])
    parser.add_argument("argument", nargs="?", default="", help="doc_id, chunk_id или подстрока")
    parser.add_argument("--out", default="out/dataset_a", help="папка собранного корпуса")
    parser.add_argument("--limit", type=int, default=10, help="сколько строк показывать")
    parser.add_argument("--json", action="store_true", help="машинный вывод")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    if args.limit <= 0:
        print("--limit должен быть больше нуля", file=sys.stderr)
        return 2

    out_dir = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    started = time.perf_counter()
    rows, path = load_corpus(out_dir)
    load_s = time.perf_counter() - started

    if args.command is None:
        print(f"индекс: {len(rows)} фрагментов, загружен за {load_s:.2f} с")
        return _repl(rows, path)

    if args.command == "docs":
        text = render_docs(rows, limit=args.limit)
    elif args.command == "show":
        text = render_doc(rows, args.argument.strip())
    elif args.command == "chunk":
        text = render_chunk(rows, args.argument.strip())
    elif args.command == "find":
        text, found = render_find(rows, args.argument, limit=args.limit)
    elif args.command == "stats":
        text = render_stats(rows)
    else:
        text, ok = render_check(rows, path)
        print(text)
        return 0 if ok else 1

    if args.json:
        print(json.dumps({"command": args.command, "argument": args.argument,
                          "chunks": len(rows), "output": text}, ensure_ascii=False, indent=2))
    else:
        print(text)
    # Код 1 означает «данных по запросу нет», а не ошибку запуска.
    if args.command == "find":
        return 0 if found else 1
    return 1 if "не найден" in text else 0


if __name__ == "__main__":
    raise SystemExit(main())
