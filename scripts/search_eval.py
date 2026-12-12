# scripts/search_eval.py
"""Оценка ранжирования: BM25 как baseline против гибрида, парная разница с CI.

    python scripts\\search_eval.py                        # все режимы на dev-наборе
    python scripts\\search_eval.py --mode hybrid --json-out out\\hybrid.json

Глубина считается в документах после дедупликации фрагментов, пул выдачи 10 документов.
Ничего не обучается: числа воспроизводятся на одном и том же index/chunks.jsonl.
Коды возврата: 0 — успех, 2 — неверный ввод или нет файла.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ragkb.search.engine import MODES, SearchEngine  # noqa: E402
from ragkb.search.metrics import METRICS, bootstrap_ci, paired_ci, ranked_docs, scores  # noqa: E402

# Пул выдачи: 10 документов уже покрывают глубину метрик, лишние фрагменты не нужны.
POOL_DOCS = 10


def evaluate(engine: SearchEngine, questions: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    """Метрики по каждому вопросу с эталонными документами."""
    rows: list[dict[str, Any]] = []
    for item in questions:
        gold = list(item.get("gold_doc_ids") or [])
        if not gold:
            continue
        ranking = engine.rank(item["question"], mode, pool=POOL_DOCS * 8)
        ranked = ranked_docs(ranking.positions, engine.chunks, POOL_DOCS)
        row: dict[str, Any] = {"qid": item["qid"], "kind": item.get("kind", "unknown"),
                               "question": item["question"], "top": ranked[:5], "gold": gold}
        row.update(scores(ranked, gold))
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Средние метрики с CI и разбивка по стратам."""
    metrics: dict[str, Any] = {}
    for name in METRICS:
        values = [row[name] for row in rows if name in row]
        low, high = bootstrap_ci(values)
        metrics[name] = {"mean": round(sum(values) / len(values), 4) if values else 0.0,
                         "ci_low": round(low, 4), "ci_high": round(high, 4), "n": len(values)}
    by_kind: dict[str, Any] = {}
    for kind in sorted({row["kind"] for row in rows}):
        picked = [row for row in rows if row["kind"] == kind]
        by_kind[kind] = {"n": len(picked),
                         "recall@1": round(sum(row["recall@1"] for row in picked) / len(picked), 4),
                         "recall@3": round(sum(row["recall@3"] for row in picked) / len(picked), 4),
                         "mrr": round(sum(row["mrr"] for row in picked) / len(picked), 4)}
    return {"n_scored": len(rows), "metrics": metrics, "by_kind": by_kind}


def compare(base: list[dict[str, Any]], other: list[dict[str, Any]]) -> list[str]:
    """Таблица «baseline против режима» с парной разницей и CI."""
    lines = ["| метрика | BM25 | режим | разница | 95% CI | p(Δ>0) | значимо |", "|---|---|---|---|---|---|---|"]
    for name in METRICS:
        left = [row[name] for row in base if name in row]
        right = [next((item[name] for item in other if item["qid"] == row["qid"] and name in item), 0.0)
                 for row in base if name in row]
        diff = paired_ci(left, right)
        significant = "да" if diff["ci_low"] > 0 else "нет"
        lines.append(f"| {name} | {sum(left) / len(left):.3f} | {sum(right) / len(right):.3f} "
                     f"| {diff['delta']:+.3f} | [{diff['ci_low']:+.3f}; {diff['ci_high']:+.3f}] "
                     f"| {diff['p_positive']:.3f} | {significant} |")
    return lines


def main(argv: list[str] | None = None) -> int:
    """Точка входа: считает режимы, печатает таблицу и сравнение с baseline."""
    parser = argparse.ArgumentParser(prog="search_eval", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", default=str(REPO_ROOT / "eval" / "questions_manual.json"))
    parser.add_argument("--chunks", default=str(REPO_ROOT / "out" / "dataset_a" / "index" / "chunks.jsonl"))
    parser.add_argument("--modes", default=",".join(MODES), help="через запятую: bm25,ngram,hybrid")
    parser.add_argument("--json-out", default=None, help="куда сложить полный отчёт")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    questions_path, chunks_path = Path(args.questions), Path(args.chunks)
    for path in (questions_path, chunks_path):
        if not path.is_file():
            print(f"не найдено: {path}", file=sys.stderr)
            return 2
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    unknown = [mode for mode in modes if mode not in MODES]
    if unknown:
        print(f"неизвестный режим: {', '.join(unknown)}; есть {', '.join(MODES)}", file=sys.stderr)
        return 2

    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    engine = SearchEngine.load(str(chunks_path))
    print(f"вопросов {len(questions)} · фрагментов {engine.size} · загрузка индекса {engine.load_s:.1f} с\n")

    report: dict[str, Any] = {"chunks": engine.size, "questions": str(questions_path), "modes": {}}
    rows_by_mode: dict[str, list[dict[str, Any]]] = {}
    for mode in modes:
        rows = evaluate(engine, questions, mode)
        rows_by_mode[mode] = rows
        summary = summarize(rows)
        report["modes"][mode] = {"summary": summary, "rows": rows}
        print(f"[{mode}] вопросов с эталоном {summary['n_scored']}")
        for name in METRICS:
            row = summary["metrics"][name]
            print(f"  {name:10s} {row['mean']:.3f}  [{row['ci_low']:.3f}; {row['ci_high']:.3f}]")
        print()

    if "bm25" in rows_by_mode:
        for mode in modes:
            if mode == "bm25":
                continue
            print(f"сравнение `{mode}` с baseline BM25 (парный bootstrap по вопросам):\n")
            print("\n".join(compare(rows_by_mode["bm25"], rows_by_mode[mode])))
            print()

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
