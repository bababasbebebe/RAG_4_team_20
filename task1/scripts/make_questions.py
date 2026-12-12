# scripts/make_questions.py
"""Генератор вопросов по фактам корпуса: вопрос строится вокруг проверяемого факта.

    python scripts\\make_questions.py --limit 15
    python scripts\\make_questions.py --json-out out\\generated.json

Генератор даёт только лёгкую страту «одна норма — один документ». Вопросы про
несколько документов, конфликт редакций и отсутствие ответа генерировать нельзя:
они пишутся руками в `eval/questions_manual.json` и `eval/questions_blind.json`.
Коды возврата: 0 — успех, 2 — неверный ввод или нет фрагментов.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ragkb.contracts import read_jsonl  # noqa: E402

# Факт — число с единицей измерения или норма «не менее»: вокруг него и строится вопрос.
_FACT = re.compile(
    r"(?:не\s+(?:менее|позднее|более)\s+\d+|\d+\s*(?:календарн\w+|рабоч\w+\s+дн\w+|дн\w+|дней|"
    r"часов|час\w*|минут\w*|символ\w*|процент\w*|%|рубл\w*|года?|лет|месяц\w*))",
    re.IGNORECASE,
)
# Разметка, из которой нельзя строить вопрос: пункты, статьи, даты, номера.
_MARKUP = re.compile(r"^\s*(?:\(?\d+(?:\.\d+)*\)?[.)]?\s+|\(?[а-я]\)\s+|—\s+|-\s+|\|\s*)")
_DATE_OR_NUMBER = re.compile(r"\d{2}[.\-/]\d{2}[.\-/]\d{2,4}|№|ГОСТ|ТК РФ|ст\.\s*\d")
MIN_SENTENCE = 40
MAX_QUESTION_CHARS = 220


def sentences(text: str) -> list[str]:
    """Делит текст фрагмента на предложения по точке, вопросительному и восклицательному знаку."""
    flat = " ".join(text.split())
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", flat) if part.strip()]


def make_card(row: dict[str, Any], index: int) -> dict[str, Any] | None:
    """Строит карточку вопроса или возвращает None, если годного факта нет."""
    for sentence in sentences(row.get("text", "")):
        if len(sentence) < MIN_SENTENCE or _DATE_OR_NUMBER.search(sentence):
            continue
        match = _FACT.search(sentence)
        if not match:
            continue
        fact = match.group(0).strip()
        # Вопрос формулируется с пропуском: так ответ не утекает в сам вопрос.
        prompt = sentence.replace(fact, "___", 1)
        if len(prompt) > MAX_QUESTION_CHARS:
            # Длинное предложение обрезаем вокруг пропуска: вопрос должен читаться.
            start = max(0, prompt.find("___") - MAX_QUESTION_CHARS // 2)
            prompt = prompt[start:start + MAX_QUESTION_CHARS].strip()
        question = f"Какое значение устанавливает документ: {prompt}"
        return {
            "qid": f"gen-{index:03d}",
            "kind": "single_fact",
            "answerable": True,
            "question": question,
            "gold_doc_ids": [row["doc_id"]],
            "gold_answers": [sentence],
            "gold_fact": fact,
            "meta": {"chunk_id": row.get("chunk_id"), "page": row.get("page")},
        }
    return None


def main(argv: list[str] | None = None) -> int:
    """Точка входа: собирает карточки и, если попросили, пишет questions.json."""
    parser = argparse.ArgumentParser(prog="make_questions", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chunks", default=str(REPO_ROOT / "out" / "dataset_a" / "index" / "chunks.jsonl"))
    parser.add_argument("--limit", type=int, default=15, help="сколько карточек собрать")
    parser.add_argument("--json-out", default=None, help="куда записать questions.json")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    chunks_path = Path(args.chunks)
    if not chunks_path.is_file():
        print(f"фрагменты не найдены: {chunks_path}", file=sys.stderr)
        return 2
    rows = read_jsonl(str(chunks_path))
    cards: list[dict[str, Any]] = []
    used: set[str] = set()
    for row in rows:
        if len(cards) >= args.limit:
            break
        # Один вопрос на документ: иначе первые фрагменты дают пять вопросов про один приказ.
        if row["doc_id"] in used:
            continue
        card = make_card(row, len(cards))
        if card:
            cards.append(card)
            used.add(row["doc_id"])

    print(f"собрано карточек: {len(cards)}")
    for card in cards[:5]:
        print(f"  {card['qid']}  {card['question'][:100]}")
        print(f"          факт: {card['gold_fact']}  документ: {card['gold_doc_ids'][0]}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(cards, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
