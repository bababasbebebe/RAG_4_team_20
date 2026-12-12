"""Индекс и ранжирование по штатным фрагментам task1."""

from collections import Counter, defaultdict
from math import log1p
from pathlib import Path
import re
from threading import Lock
from typing import Literal

from pydantic import BaseModel, Field

# Штатный скрипт task1 подключает его каталог src при импорте.
from task1.scripts.check_question import question_terms
from ragkb.config import load_config
from ragkb.contracts import read_jsonl
from ragkb.external.query import content_words, entities
from ragkb.ingest.pipeline import ingest_dataset
from ragkb.reporting import default_manifest
from ragkb.tokenize import tokenize


ROOT = Path(__file__).resolve().parents[1]
TASK1 = ROOT / "task1"
PROFILE = TASK1 / "configs" / "dataset_a.yaml"
DATASET = TASK1 / "Dataset_A"
TOKENIZER_LOCK = Lock()


class Source(BaseModel):
    doc_id: str
    source_type: Literal["local", "external"] = "local"
    excerpt: str
    url: str | None = None
    chunk: dict | None = Field(default=None, exclude_if=lambda chunk: chunk is None)
    title: str | None = Field(default=None, exclude_if=lambda title: not title)


class Retrieved(Source):
    rank: int
    score: float
    url: str | None = Field(default=None, exclude_if=lambda url: url is None)


class Corpus:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.documents = len({row["doc_id"] for row in rows})
        self.by_order = {(row["doc_id"], row["order"]): i for i, row in enumerate(rows)}
        self.by_id = {row["chunk_id"]: i for i, row in enumerate(rows)}
        self.postings = defaultdict(list)
        self.headings = {}
        self.title_pairs = {}
        self.title_terms = {}

        # Task1 уже загрузил и нарезал документы. Словарь хранит адреса фрагментов для каждой основы.
        counts = []
        for row in rows:
            with TOKENIZER_LOCK:
                counts.append(Counter(tokenize(row["text"])))
                heading = self.heading(row)
                if heading not in self.headings:
                    self.headings[heading] = set(tokenize(" ".join(dict.fromkeys(heading))))
                title = row["title"]
                if title not in self.title_pairs:
                    terms = tokenize(title)
                    self.title_pairs[title] = set(zip(terms, terms[1:]))
                    self.title_terms[title] = set(terms)
        lengths = [sum(count.values()) for count in counts]
        average = sum(lengths) / max(1, len(lengths)) or 1
        for i, count in enumerate(counts):
            length_penalty = 0.8 * (0.7 + 0.3 * lengths[i] / average)
            for term, frequency in count.items():
                self.postings[term].append((i, 1.8 * frequency / (frequency + length_penalty)))
        self.idf = {
            term: log1p((len(rows) - len(matches) + 0.5) / (len(matches) + 0.5))
            for term, matches in self.postings.items()
        }

    @staticmethod
    def heading(row: dict) -> tuple[str, str, str]:
        return row["doc_id"], row["title"], row["section"]

    def count(self) -> int:
        return self.documents

    def item(self, i: int, rank: int, score: float) -> Retrieved:
        row = self.rows[i]
        metadata = {key: row[key] for key in ("chunk_id", "page", "section")}
        return Retrieved(doc_id=row["doc_id"], title=row["title"], excerpt=row["text"],
                         rank=rank, score=round(score, 6), chunk=metadata)

    def search(self, question: str, top_k: int) -> tuple[list[Retrieved], dict[str, float], str | None]:
        with TOKENIZER_LOCK:
            words = tokenize(" ".join(content_words(question, limit=28))) or question_terms(question)
            full = tokenize(question)
            names = [name for name in entities(question, limit=8) if re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_+-]{2,}", name)]
            anchors = set(tokenize(" ".join(names)))
        terms = tuple(dict.fromkeys(words))
        weights = {term: min(4.0, self.idf.get(term, 4.0)) for term in terms}
        scores = Counter()
        for term in terms:
            for i, weight in self.postings.get(term, ()):
                scores[i] += weight * self.idf[term]

        pairs = set(zip(full, full[1:]))
        title_scores = {}
        named_titles = set()
        named_documents = set()
        anchor_documents = set()
        for i in scores:
            row = self.rows[i]
            title = row["title"]
            if title not in title_scores:
                shared = pairs & self.title_pairs[title]
                title_scores[title] = 1.5 * sum(
                    min(self.idf.get(left, 1), self.idf.get(right, 1), 3)
                    for left, right in sorted(shared)
                )
                if len(shared) >= 2:
                    named_titles.add(title)
            if title in named_titles:
                named_documents.add(row["doc_id"])
            if len(anchors) == 1 and anchors <= self.title_terms[title]:
                anchor_documents.add(row["doc_id"])
            scores[i] += title_scores[title] + 0.5 * sum(
                self.idf.get(term, 1) for term in terms if term in self.headings[self.heading(row)]
            )

        # Повторные выдержки одного документа получают меньший вес, чтобы были видны другие источники.
        occurrences = Counter()
        for i in sorted(scores, key=lambda i: (-scores[i], i)):
            doc_id = self.rows[i]["doc_id"]
            scores[i] *= 0.84 ** occurrences[doc_id]
            occurrences[doc_id] += 1
        ranked = sorted(scores, key=lambda i: (-scores[i], i))[:top_k]
        # Явное имя продукта точнее общего совпадения слов в названии.
        if len(anchor_documents) == 1:
            named_documents = anchor_documents
        named = next(iter(named_documents)) if len(named_documents) == 1 else None
        return [self.item(i, rank, scores[i]) for rank, i in enumerate(ranked, 1)], weights, named

    def neighbour(self, entry: Retrieved, weights: dict[str, float]) -> Retrieved | None:
        row = self.rows[self.by_id[entry.chunk["chunk_id"]]]
        candidates = []
        for offset in (-1, 1):
            index = self.by_order.get((row["doc_id"], row["order"] + offset))
            if index is None or self.rows[index]["section"] != row["section"]:
                continue
            terms = text_terms(self.rows[index]["text"])
            strength = sum(weight for term, weight in weights.items() if term in terms)
            if len(terms & weights.keys()) >= 2:
                candidates.append((strength, index))
        if candidates:
            strength, index = max(candidates, key=lambda candidate: candidate[0])
            return self.item(index, rank=entry.rank, score=strength)
        return None


def text_terms(text: str) -> set[str]:
    with TOKENIZER_LOCK:
        return set(tokenize(text))


def prepare_corpus(config_path: Path, folder: Path) -> tuple[Corpus, dict]:
    config = load_config(config_path)
    if folder != config.dataset.documents_path:
        config.dataset.documents_path = folder
        config.dataset.manifest_path = default_manifest(folder)
    if not folder.is_dir():
        raise ValueError("data_dir does not point to a readable directory.")
    result = ingest_dataset(config, verbose=False)
    return Corpus([chunk.to_dict() for chunk in result.chunks]), result.report


def load_default_corpus() -> Corpus:
    rows = read_jsonl(TASK1 / "out" / "dataset_a" / "index" / "chunks.jsonl")
    return Corpus(rows)
