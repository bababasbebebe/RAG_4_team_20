"""Оценка BM25 и итогового поиска через то же приложение FastAPI."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from fastapi.testclient import TestClient

from task4.app import create_app
from task4.builder import ROOT, Settings, SearchCorpus


def questions(path):
    rows = [json.loads(line) for line in path.read_text("utf-8-sig").splitlines() if line.strip()]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Нужны вопросы с уникальными id")
    return rows


def metrics(rows, cards):
    if len(rows) != len(cards):
        raise ValueError("Неполный прогон")
    hits, recalls, full, cited, cited_all, expected = [], [], [], [], [], []
    negative, false_refusals, misses = [], [], []
    for row, card in zip(rows, cards, strict=True):
        if row["id"] != card["id"]:
            raise ValueError("Нарушен порядок ответов")
        gold = set(card.get("expected_doc_ids") or [])
        if gold:
            top = {r["doc_id"] for r in row["retrieved"][:5] if r["source_type"] == "local"}
            sources = {r["doc_id"] for r in row["sources"] if r["source_type"] == "local"}
            hits.append(int(bool(top & gold)))
            recalls.append(len(top & gold) / len(gold))
            full.append(int(gold <= top))
            cited.append(int(bool(sources & gold)))
            cited_all.append(int(gold <= sources))
            if gold - top:
                misses.append({"id": row["id"], "missing": sorted(gold - top)})
        if "expected_status" in card:
            expected.append(int(row["status"] == card["expected_status"]))
            if card["expected_status"] == "insufficient_evidence":
                negative.append(int(row["status"] == "insufficient_evidence"))
            elif row["status"] == "insufficient_evidence":
                false_refusals.append(row["id"])
    ms = sorted(row["latency_ms"] for row in rows)
    return {
        "n": len(rows), "statuses": dict(Counter(r["status"] for r in rows)),
        "with_gold": len(hits), "hit_count": sum(hits), "hit_rate@5": mean(hits) if hits else None,
        "recall@5": mean(recalls) if recalls else None, "retrieved_all": sum(full),
        "sources_any": sum(cited), "sources_all": sum(cited_all), "missing": misses,
        "with_status": len(expected), "status_matches": sum(expected),
        "negative": len(negative), "correct_refusals": sum(negative), "false_refusals": false_refusals,
        "external_used": [r["id"] for r in rows if r["external_source"]["used"]],
        "short_retrieved": [r["id"] for r in rows if len(r["retrieved"]) < 5],
        "p50_ms": median(ms), "p95_ms": ms[ceil(.95 * len(ms)) - 1], "max_ms": max(ms),
    }


def citation_checks(rows, corpus):
    """Проверяем происхождение локальной выдержки, не смысл ответа."""
    local = external = 0
    invalid = []
    for row in rows:
        for number, src in enumerate(row["sources"], 1):
            text = " ".join(src["excerpt"].split())
            if src["source_type"] == "local":
                local += 1
                key = (src.get("chunk") or {}).get("chunk_id")
                idx = corpus.by_id.get(key)
                ok = (idx is not None and src["doc_id"] == corpus.rows[idx]["doc_id"]
                      and text in " ".join(corpus.rows[idx]["text"].split()))
            else:
                external += 1
                ok = (src.get("url") or "").startswith(("https://", "http://"))
            if not ok or not text:
                invalid.append({"id": row["id"], "citation": number})
    return {"local_quotes": local, "external_links": external, "invalid": invalid}


def comparison(cards, baseline, final, path):
    """Одна строка на вопрос, без подстановки эталонов в запрос."""
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(["id", "mode", "question", "expected_status", "reference_answer",
                         "expected_doc_ids", "baseline_status", "baseline_answer",
                         "final_status", "final_answer", "final_sources", "final_top5",
                         "hit5", "recall5", "external_status", "external_used", "latency_ms"])
        for card, base, result in zip(cards, baseline, final, strict=True):
            if card["id"] != base["id"] or card["id"] != result["id"]:
                raise ValueError("Разные идентификаторы вопросов и ответов")
            gold = set(card.get("expected_doc_ids") or [])
            top = [r["doc_id"] for r in result["retrieved"][:5] if r["source_type"] == "local"]
            matched = gold.intersection(top)
            citations = [r.get("url") or r["doc_id"] for r in result["sources"]]
            external = result["external_source"]
            writer.writerow([card["id"], result["mode"], card["question"],
                             card.get("expected_status"), card.get("reference_answer"),
                             " ".join(sorted(gold)), base["status"], base["answer"],
                             result["status"], result["answer"], " | ".join(citations),
                             " ".join(top), int(bool(matched)) if gold else None,
                             len(matched)/len(gold) if gold else None, external["status"],
                             external["used"], result["latency_ms"]])


def run(client, cards, path):
    rows = []
    with path.open("w", encoding="utf-8") as file:
        for q in cards:
            payload = dict(question=q["question"], mode=q.get("mode", "local_only"), top_k=5)
            started = perf_counter()
            request_id = str(q["id"])
            headers = {"X-Request-ID": request_id} if request_id.isascii() and request_id.isprintable() else {}
            response = client.post("/ask", json=payload, headers=headers)
            ms = round(1000 * (perf_counter() - started))
            row = dict(id=q["id"], http=response.status_code, latency_ms=ms, **payload, **response.json())
            if row["status"] not in {"answered", "insufficient_evidence", "error"}:
                raise ValueError(f"{q['id']}: {row}")
            if row["status"] == "answered" and not row["sources"]:
                raise ValueError(f"{q['id']} без источников")
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), file=file, flush=True)
            print(path.stem, row["id"], row["status"], ms, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=ROOT / "scoring/questions/eval_questions_A.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "scoring/runs")
    parser.add_argument("--index", action="store_true", help="Сначала выполнить POST /index для DATA_DIR")
    parser.add_argument("--repeat", type=int, default=0, help="Сколько первых вопросов проверить трижды")
    args = parser.parse_args()
    cards = questions(args.questions)
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = Settings.load()
    summary = {"llm_mode": cfg.model.llm_mode, "external_enabled": cfg.external_enabled,
               "questions_sha256": hashlib.sha256(args.questions.read_bytes()).hexdigest()}
    started = perf_counter()
    with TestClient(create_app(cfg)) as client:
        summary["startup_sec"] = round(perf_counter() - started, 3)
        if args.index:
            response = client.post("/index")
            response.raise_for_status()
            summary["index"] = response.json()
        summary["health"] = client.get("/health").json()
        if not summary["health"]["index_ready"]:
            raise SystemExit("Нужен готовый индекс. Повторите с --index.")
        engine = client.app.state.corpus.engine
        series = {}
        for label, mode in [("baseline", "bm25"), ("final", cfg.search_mode)]:
            client.app.state.corpus = SearchCorpus(engine, mode)
            rows = run(client, cards, args.out / (label + ".jsonl"))
            series[label] = rows
            summary[label] = {"mode": mode, **metrics(rows, cards),
                              "citations": citation_checks(rows, client.app.state.corpus)}
        comparison(cards, series["baseline"], series["final"], args.out / "comparison.csv")
        if args.repeat > 0:
            subset = cards[:args.repeat]
            batches = [rows[:len(subset)]] + [
                run(client, subset, args.out / f"repeat-{n}.jsonl") for n in (2, 3)]
            fields = ("status", "answer", "sources", "retrieved", "external_source")
            changed = [q["id"] for i, q in enumerate(subset) if any(
                other[i][key] != batches[0][i][key] for other in batches[1:] for key in fields)]
            summary["repeat"] = {"n": len(subset), "runs": 3, "changed": changed}
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    (args.out / "summary.json").write_text(text + "\n", "utf8")
    print(text)
    if any(summary[k]["statuses"].get("error") or summary[k]["citations"]["invalid"]
           for k in ("baseline", "final")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
