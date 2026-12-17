"""Из корня проекта: python -B -m task2.evaluate. Не вызывает LLM и внешние API."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from task2.confidence import THRESHOLD, local_signal
from task2.search import TASK1, Corpus, SEARCH_MODES, load_default_corpus
from task1.scripts.search_eval import evaluate as evaluate_docs, METRICS
from task1.scripts.validate_questions import check_card
from task3.agent import VALUE_QUESTION, build_evidence, known_condition

OUT = Path(__file__).resolve().parent / "results"
INDEX = TASK1 / "out" / "dataset_a" / "index" / "chunks.jsonl"
K = 5


def save_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def read_cards(split, chunks):
    path = TASK1 / "eval" / f"questions_{split}.json"
    cards = json.loads(path.read_text(encoding="utf-8"))
    problems = [error for card in cards for error in check_card(card, chunks)]
    if problems:
        raise ValueError(problems)
    return cards


def diversify(hits, cap):
    """Мягкий лимит на документ. Остаток заполняем лучшими из отложенных."""
    first, rest, counts = [], [], Counter()
    for hit in hits:
        (first if counts[hit.doc_id] < cap else rest).append(hit)
        counts[hit.doc_id] += 1
    return [h.model_copy(update={"rank": i}) for i, h in enumerate((first + rest)[:K], 1)]


def fetch(corpus, question, cap):
    hits, weights = corpus.search(question, K if cap is None else 50)
    return (hits if cap is None else diversify(hits, cap)), weights


def inspect(corpus, card, split, cap=None):
    question = card["question"]
    hits, weights = fetch(corpus, question, cap)
    again, _ = fetch(corpus, question, cap)
    docs = [h.doc_id for h in hits]
    ids = [h.chunk["chunk_id"] for h in hits]
    gold = set(card["gold_doc_ids"])
    row = dict(split=split, mode=corpus.mode if cap is None else f"hybrid_cap{cap}",
               qid=card["qid"], kind=card["kind"], question=question,
               answerable=int(card["answerable"]), gold_docs=" ".join(sorted(gold)),
               top_docs=" ".join(docs), gold_chunk=card.get("chunk_id") or "",
               top_chunks=" ".join(ids), repeat_equal=int(hits == again),
               top_score=hits[0].score if hits else None)
    if gold:
        rank = next((i for i, doc in enumerate(docs, 1) if doc in gold), None)
        row.update({f"recall@{k}": len(gold.intersection(docs[:k])) / len(gold)
                    for k in (1, 3, 5)})
        row.update(hit5=int(bool(rank)), rr5=1 / rank if rank else 0.0,
                   chunk5=int(card["chunk_id"] in ids), all5=int(gold.issubset(docs)))
    else:
        row.update({k: None for k in ("recall@1", "recall@3", "recall@5", "hit5", "rr5", "chunk5", "all5")})
    # Путь local_only в текущей версии task3 до генерации, без предложенного фильтра.
    known = known_condition(corpus, question)
    evidence = build_evidence(corpus, question, hits, [], weights,
                              bool(VALUE_QUESTION.search(question))) if known else {}
    row.update(known_condition=int(known), has_context=int(bool(evidence)),
               context_docs=" ".join(x.doc_id for x in evidence.values()), quote_in_context=None)
    if gold and card.get("quote"):
        quote = " ".join(card["quote"].split())
        row["quote_in_context"] = int(any(
            h.doc_id in gold and quote in " ".join(h.excerpt.split()) for h in evidence.values()))
    # Порог калибруем только для действующего режима hybrid при K=5.
    row.update(coverage=None, weak=None)
    if row["mode"] == "hybrid":
        sig = local_signal(corpus, question, hits)
        row.update(coverage=sig.coverage, weak=int(sig.weak()))
    return row


def average(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return round(mean(values), 5) if values else None


def summary(rows):
    a = [r for r in rows if r["answerable"]]
    multi = [r for r in a if r["kind"] == "multi_doc"]
    pp = [r for r in a if r["kind"] == "paraphrase"]
    return dict(split=rows[0]["split"], mode=rows[0]["mode"], n=len(a),
                **{name: average(a, name) for name in ("recall@1", "recall@3", "recall@5")},
                hit_count=sum(r["hit5"] for r in a), hit5=average(a, "hit5"), mrr5=average(a, "rr5"),
                chunk_count=sum(r["chunk5"] for r in a), chunk5=average(a, "chunk5"),
                quote_count=sum(r["quote_in_context"] or 0 for r in a),
                multi_count=len(multi), multi_all=sum(r["all5"] for r in multi),
                paraphrase_count=len(pp), paraphrase_hit=sum(r["hit5"] for r in pp),
                repeat_count=len(rows), repeat_same=sum(r["repeat_equal"] for r in rows))


def refusal_counts(rows, t):
    """Положительное событие — отказ. Это имитация фильтра, а не ответ агента."""
    def reject(r):
        return not r["top_chunks"] or r["coverage"] < t
    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    tp = sum(reject(r) for r in no)
    fp = sum(reject(r) for r in yes)
    return dict(split=rows[0]["split"], threshold=t, correct_refusals=tp,
                no_answer=len(no), false_refusals=fp, answerable=len(yes),
                passed_no_answer=len(no)-tp, passed_answerable=len(yes)-fp,
                extra_false=sum(reject(r) and bool(r["top_chunks"]) for r in yes),
                precision=round(tp/(tp+fp), 5) if tp+fp else None,
                recall=round(tp/len(no), 5) if no else None,
                f1=round(2*tp/(len(no)+tp+fp), 5) if len(no)+tp+fp else None,
                refused_ids=" ".join(r["qid"] for r in rows if reject(r)))


def calibrate(rows):
    if any(r["split"] != "manual" or r["mode"] != "hybrid" for r in rows):
        raise ValueError("Для калибровки допустим только manual / hybrid.")
    grid = [refusal_counts(rows, i/20) for i in range(21)]
    # Не добавлять ложных отказов к пустой выдаче. При равной полноте берём
    # наибольший допустимый порог из сетки, не заглядывая в проверочный блок.
    best = max((x for x in grid if not x["extra_false"]),
               key=lambda x: (x["correct_refusals"], x["threshold"]))
    return best["threshold"], grid


def main():
    OUT.mkdir(exist_ok=True)
    base = load_default_corpus("hybrid")
    chunks = {x["chunk_id"]: x for x in base.rows}
    inputs = [INDEX]
    rows, docs, stats, refusals = [], [], [], []
    mode_map = {m: Corpus(base.engine, m) for m in SEARCH_MODES}
    qids, questions = set(), set()
    for split in ("manual", "blind"):
        cards = read_cards(split, chunks)
        inputs.append(TASK1 / "eval" / f"questions_{split}.json")
        for card in cards:
            if card["qid"] in qids or card["question"] in questions:
                raise ValueError("Дублирование вопроса " + card["qid"])
            qids.add(card["qid"])
            questions.add(card["question"])
        for mode, cap in [*((m, None) for m in SEARCH_MODES), ("hybrid", 1), ("hybrid", 2)]:
            if cap is None:
                source = evaluate_docs(base.engine, cards, mode)
                docs.append(dict(split=split, mode=mode, n=len(source),
                                 **{key: average(source, key) for key in METRICS}))
            batch = [inspect(mode_map[mode], card, split, cap) for card in cards]
            rows.extend(batch)
            stats.append(summary(batch))
            print(split, stats[-1]["mode"], "Hit@5", stats[-1]["hit_count"], "/", stats[-1]["n"],
                  "Recall@5", stats[-1]["recall@5"], "MRR@5", stats[-1]["mrr5"], flush=True)
            if mode == "hybrid" and cap is None:
                if split == "manual":
                    candidate, grid = calibrate(batch)
                    save_csv("calibration_manual.csv", grid)
                    print("manual candidate:", candidate, "fixed:", THRESHOLD, flush=True)
                    if candidate != THRESHOLD:
                        print("Внимание: результат подбора изменился. Оценивается фиксированный порог.")
                refusals.extend(refusal_counts(batch, t) for t in (0.0, THRESHOLD))
    save_csv("questions.csv", rows)
    save_csv("retrieval.csv", stats)
    save_csv("documents.csv", docs)
    save_csv("refusals.csv", refusals)
    report = dict(documents=base.count(), chunks=len(chunks), top_k=K,
                  sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                  manual_candidate=candidate, fixed_threshold=THRESHOLD, mode="hybrid",
                  by_fragment=stats, unique_docs=docs, refusal_simulation=refusals)
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
