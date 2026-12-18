"""Запуск исходных метрик task2 с результатами в scoring/runs."""
import argparse
import csv
import json
from pathlib import Path

import httpx

from task4 import ROOT
from task2 import evaluate, check_agent


def check_service(folder: Path, port: int, split: str):
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=70) as client:
        health = client.get("/health").raise_for_status().json()
        if not health["index_ready"] or health["documents_indexed"] != 88:
            raise SystemExit("Ожидается сервис с 88 документами Dataset A")
        folder.mkdir(parents=True, exist_ok=True)
        failures = 0
        for label in (("manual", "blind") if split == "both" else (split,)):
            path = ROOT / "task1" / "eval" / f"questions_{label}.json"
            rows = []
            with (folder / f"{label}.jsonl").open("w", encoding="utf-8") as file:
                for card in json.loads(path.read_text("utf-8")):
                    status, answer, docs, error = check_agent.ask(client, card)
                    row = dict(qid=card["qid"], question=card["question"], answerable=int(card["answerable"]),
                               status=status, answer=answer, cited_docs=docs, error=error,
                               gold_docs=card["gold_doc_ids"], gold_quote=card.get("quote", ""))
                    rows.append(row)
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    file.flush()
            if rows:
                with (folder / f"{label}.csv").open("w", newline="", encoding="utf-8-sig") as file:
                    writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter=";")
                    writer.writeheader()
                    for row in rows:
                        writer.writerow({**row, "gold_docs": " ".join(row["gold_docs"])})
            metrics = check_agent.summarize(rows)
            failures += metrics["errors"]
            print(label, metrics)
            (folder / f"{label}.json").write_text(json.dumps(metrics, indent=2) + "\n", "utf8")

        if failures:
            raise SystemExit(f"Ошибок HTTP при проверке агента: {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", nargs="?", choices=("search", "agent"), default="search")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--split", choices=("manual", "blind", "both"), default="both")
    args = parser.parse_args()
    base = ROOT / "scoring" / "runs"
    base.mkdir(exist_ok=True)
    if args.target == "agent":
        check_service(base / "agent", args.port, args.split)
    else:
        original = evaluate.OUT
        try:
            evaluate.OUT = base / "search"
            evaluate.main()
        finally:
            evaluate.OUT = original


if __name__ == "__main__":
    main()
