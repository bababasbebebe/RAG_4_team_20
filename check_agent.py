"""Необязательный прогон после запуска приложения на Dataset A (только local_only)."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def ask(client, card):
    payload = {"question": card["question"], "mode": "local_only", "top_k": 5}
    try:
        response = client.post("/ask", json=payload, headers={"X-Request-ID": "eval-" + card["qid"]})
        result = response.json()
        status = result.get("status", "error")
        if not response.is_success or status not in {"answered", "insufficient_evidence"}:
            status = "error"
        docs = [x["doc_id"] for x in result.get("sources", [])]
        return status, result.get("answer", ""), " ".join(docs), result.get("error_message") or (
            str(response.status_code) if status == "error" else "")
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return "error", "", "", str(exc)


def summarize(rows):
    # Ошибки выделяются отдельно, доли считаются по успешным запросам каждой группы.
    good = [r for r in rows if r["status"] != "error"]
    neg = [r for r in good if not r["answerable"]]
    pos = [r for r in good if r["answerable"]]
    correct = sum(r["status"] == "insufficient_evidence" for r in neg)
    false = sum(r["status"] == "insufficient_evidence" for r in pos)
    return dict(n=len(rows), errors=len(rows)-len(good), no_answer_ok=len(neg),
                correct_refusals=correct, answered_without_gold=len(neg)-correct,
                answerable_ok=len(pos), false_refusals=false, answered_with_gold=len(pos)-false,
                refusal_recall=correct/len(neg) if neg else None,
                refusal_precision=correct/(correct+false) if correct+false else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("manual", "blind", "both"), default="manual")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    out = ROOT / "task2" / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", trust_env=False, timeout=70) as client:
        try:
            health = client.get("/health")
            health.raise_for_status()
            state = health.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise SystemExit(f"Сначала запустите приложение с Dataset A. Ошибка /health: {exc}")
        if not state.get("index_ready") or state.get("documents_indexed") != 88:
            raise SystemExit("Ожидается исходная база Dataset A из 88 документов. Проверьте /health.")
        out.mkdir(parents=True)
        for split in (("manual", "blind") if args.split == "both" else (args.split,)):
            path = ROOT / "task1" / "eval" / f"questions_{split}.json"
            cards = json.loads(path.read_text(encoding="utf-8"))
            rows = []
            with (out / f"{split}.csv").open("w", newline="", encoding="utf-8-sig") as file:
                writer = None
                for c in cards:
                    status, answer, docs, error = ask(client, c)
                    r = dict(qid=c["qid"], question=c["question"], answerable=int(c["answerable"]),
                             status=status, answer=answer, cited_docs=docs,
                             gold_docs=" ".join(c["gold_doc_ids"]), gold_quote=c.get("quote", ""), error=error)
                    rows.append(r)
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(r), delimiter=";")
                        writer.writeheader()
                    writer.writerow(r)
                    file.flush()
                    print(split, c["qid"], status, flush=True)
            metrics = summarize(rows)
            print(split, metrics)
            (out / f"{split}.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")
    print("Saved:", out)


if __name__ == "__main__":
    main()
