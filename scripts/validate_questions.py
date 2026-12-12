# scripts/validate_questions.py
"""Проверка карточек набора: цитата дословно в фрагменте, фрагмент из эталонного документа.

    python scripts\\validate_questions.py                       # оба набора
    python scripts\\validate_questions.py --file eval\\questions_manual.json

Проверяется: цитата присутствует в тексте указанного фрагмента (сравнение по
нормализованным пробелам), фрагмент принадлежит документу из `gold_doc_ids`,
номер страницы совпадает с фрагментом, у отвечаемого вопроса есть эталон,
у неотвечаемого эталона нет.
Коды возврата: 0 — все карточки годны, 1 — есть проблемы, 2 — неверный ввод.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ragkb.contracts import read_jsonl  # noqa: E402

DEFAULT_FILES = (REPO_ROOT / "eval" / "questions_manual.json",
                 REPO_ROOT / "eval" / "questions_blind.json")


def flatten(text: str) -> str:
    """Схлопывает переносы строк: в корпусе предложение разорвано вёрсткой."""
    return " ".join(str(text or "").split())


def check_card(card: dict[str, Any], chunks: dict[str, dict[str, Any]]) -> list[str]:
    """Проблемы одной карточки; пустой список означает, что карточка годна."""
    qid = card.get("qid", "?")
    problems: list[str] = []
    gold = list(card.get("gold_doc_ids") or [])
    if not card.get("answerable"):
        if gold:
            problems.append(f"{qid}: неотвечаемый вопрос с эталонным документом")
        return problems
    if not gold:
        return [f"{qid}: отвечаемый вопрос без эталонных документов"]
    chunk = chunks.get(card.get("chunk_id") or "")
    if chunk is None:
        return [f"{qid}: фрагмент {card.get('chunk_id')!r} отсутствует в индексе"]
    if flatten(card.get("quote")) not in flatten(chunk.get("text")):
        problems.append(f"{qid}: цитата не найдена в указанном фрагменте")
    if chunk.get("doc_id") not in gold:
        problems.append(f"{qid}: фрагмент из {chunk.get('doc_id')}, а эталон {gold}")
    if card.get("page") != chunk.get("page"):
        problems.append(f"{qid}: страница {card.get('page')} не совпадает с {chunk.get('page')}")
    return problems


def main(argv: list[str] | None = None) -> int:
    """Точка входа: проверяет карточки и печатает сводку по стратам."""
    parser = argparse.ArgumentParser(prog="validate_questions", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", action="append", default=None,
                        help="файл карточек; можно указать несколько раз")
    parser.add_argument("--chunks", default=str(REPO_ROOT / "out" / "dataset_a" / "index" / "chunks.jsonl"))
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    files = [Path(name) for name in args.file] if args.file else list(DEFAULT_FILES)
    chunks_path = Path(args.chunks)
    for path in [*files, chunks_path]:
        if not path.is_file():
            print(f"не найдено: {path}", file=sys.stderr)
            return 2

    chunks = {row["chunk_id"]: row for row in read_jsonl(chunks_path)}
    print(f"фрагментов в индексе: {len(chunks)}\n")
    total = 0
    problems: list[str] = []
    for path in files:
        cards = json.loads(path.read_text(encoding="utf-8"))
        kinds: dict[str, int] = {}
        for card in cards:
            kinds[card.get("kind", "?")] = kinds.get(card.get("kind", "?"), 0) + 1
            problems.extend(check_card(card, chunks))
        total += len(cards)
        answerable = sum(1 for card in cards if card.get("answerable"))
        print(f"{path.name}: карточек {len(cards)}, отвечаемых {answerable}, "
              f"неотвечаемых {len(cards) - answerable}")
        print("  " + ", ".join(f"{kind} {count}" for kind, count in sorted(kinds.items())))

    if problems:
        print(f"\nпроблемы ({len(problems)}):")
        for row in problems:
            print(f"  {row}")
        return 1
    print(f"\nвсе карточки годны: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
