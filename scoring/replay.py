"""Пересчитать опубликованные метрики на Dataset A без запуска сервиса и сети."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from scoring.benchmark import questions, metrics, citation_checks, comparison
from task4.builder import DEFAULT_INDEX

HERE = Path(__file__).parent.resolve()


def read_rows(path):
    return [json.loads(line) for line in path.read_text("utf-8-sig").splitlines() if line.strip()]


def check(saved=HERE / "results"):
    data = HERE / "questions/eval_questions_A.jsonl"
    cards = questions(data)
    summary = json.loads((saved / "summary.json").read_text("utf8"))
    if summary["questions_sha256"] != sha256(data.read_bytes()).hexdigest():
        raise ValueError("Контрольная сумма вопросов изменилась")
    chunks = read_rows(DEFAULT_INDEX)
    corpus = SimpleNamespace(rows=chunks, by_id={x["chunk_id"]: i for i, x in enumerate(chunks)})
    series = {}
    for label in ("baseline", "final"):
        rows = series[label] = read_rows(saved / (label + ".jsonl"))
        for q, r in zip(cards, rows, strict=True):
            if (r["question"], r["mode"]) != (q["question"], q["mode"]):
                raise ValueError(f"{label} {q['id']}: запрос отличается от карточки")
        result = metrics(rows, cards)
        result["citations"] = citation_checks(rows, corpus)
        for key, value in result.items():
            if summary[label][key] != value:
                raise ValueError(f"{label}: расхождение в {key}")
        if result["citations"]["invalid"]:
            raise ValueError(f"{label}: неверная цитата")
        print(f"{label}: HitRate@5 {result['hit_rate@5']:.2%}, Recall@5 {result['recall@5']:.2%}, "
              f"статусы {result['status_matches']}/{result['n']}")
    if "repeat" in summary:
        count = summary["repeat"]["n"]
        first = series["final"][:count]
        changed = set()
        for n in (2, 3):
            again = read_rows(saved / f"repeat-{n}.jsonl")
            for a, b in zip(first, again, strict=True):
                if a["id"] != b["id"] or a["question"] != b["question"]:
                    raise ValueError("В повторе изменён порядок вопросов")
                if any(a[k] != b[k] for k in ("status", "answer", "sources", "retrieved", "external_source")):
                    changed.add(a["id"])
        if changed != set(summary["repeat"]["changed"]):
            raise ValueError("Отчёт повторяемости отличается")
        print(f"Повторные запросы: {count} × 3, различий по вопросам: {len(changed)}")
    with TemporaryDirectory() as tmp:
        csv = Path(tmp) / "comparison.csv"
        comparison(cards, series["baseline"], series["final"], csv)
        if csv.read_bytes() != (saved / csv.name).read_bytes():
            raise ValueError("Таблица не совпала с ответами JSONL")


if __name__ == "__main__":
    check()
