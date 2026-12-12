"""Подключение поискового движка task1 к прототипу."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Literal

from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[1]
TASK1 = ROOT / "task1"
PROFILE = TASK1 / "configs" / "dataset_a.yaml"
DATASET = TASK1 / "Dataset_A"
DEFAULT_SEARCH_MODE = "hybrid"
TOKENIZER_LOCK = Lock()

# Подключаем исходники task1 напрямую из распакованного архива.
sys.path.insert(0, str(TASK1 / "src"))

from ragkb.config import load_config
from ragkb.contracts import write_jsonl
from ragkb.ingest.pipeline import ingest_dataset
from ragkb.reporting import default_manifest
from ragkb.search.engine import MODES as SEARCH_MODES, POOL, SearchEngine
from ragkb.tokenize import tokenize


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
    def __init__(self, engine: SearchEngine | None = None, mode: str = DEFAULT_SEARCH_MODE) -> None:
        self.engine = engine
        self.mode = mode
        self.rows = engine.chunks if engine is not None else []
        self.documents = len({row["doc_id"] for row in self.rows})
        self.by_order = {(row["doc_id"], row["order"]): i for i, row in enumerate(self.rows)}
        self.by_id = {row["chunk_id"]: i for i, row in enumerate(self.rows)}

    @classmethod
    def load(cls, chunks_path: Path, mode: str) -> "Corpus":
        with TOKENIZER_LOCK:
            engine = SearchEngine.load(str(chunks_path))
        return cls(engine, mode)

    def count(self) -> int:
        return self.documents

    def has_term(self, term: str) -> bool:
        if self.engine is None:
            return False
        lexical = self.engine.lexical
        return term in lexical.doc_freq or any(lexical.present(i, term) for i in range(lexical.size))

    def item(self, i: int, rank: int, score: float) -> Retrieved:
        row = self.rows[i]
        metadata = {key: row[key] for key in ("chunk_id", "page", "section")}
        return Retrieved(doc_id=row["doc_id"], title=row["title"], excerpt=row["text"],
                         rank=rank, score=round(score, 6), chunk=metadata)

    def search(self, question: str, top_k: int) -> tuple[list[Retrieved], dict[str, float]]:
        if self.engine is None:
            return [], {}
        with TOKENIZER_LOCK:
            ranking = self.engine.rank(question, self.mode, pool=max(POOL, top_k))
        results = [self.item(i, rank, ranking.scores[i]) for rank, i in enumerate(ranking.positions[:top_k], 1)]
        weights = {term: min(4.0, self.engine.lexical.idf(term)) for term in ranking.query.terms}
        return results, weights

    def neighbours(self, entry: Retrieved) -> list[Retrieved]:
        row = self.rows[self.by_id[entry.chunk["chunk_id"]]]
        neighbours = []
        for offset in (-1, 1):
            index = self.by_order.get((row["doc_id"], row["order"] + offset))
            if index is not None and self.rows[index]["section"] == row["section"]:
                neighbours.append(self.item(index, entry.rank, entry.score))
        return neighbours


def text_terms(text: str) -> set[str]:
    with TOKENIZER_LOCK:
        return set(tokenize(text))


def prepare_corpus(config_path: Path, folder: Path, mode: str = DEFAULT_SEARCH_MODE) -> tuple[Corpus, dict]:
    config = load_config(config_path)
    if folder != config.dataset.documents_path:
        config.dataset.documents_path = folder
        config.dataset.manifest_path = default_manifest(folder)
    if not folder.is_dir():
        raise ValueError("data_dir does not point to a readable directory.")
    result = ingest_dataset(config, verbose=False)
    if not result.chunks:
        return Corpus(mode=mode), result.report
    # Штатный движок загружается из JSONL. После загрузки индекс остаётся в памяти.
    with TemporaryDirectory(prefix="rag-index-") as temporary:
        chunks_path = Path(temporary) / "chunks.jsonl"
        write_jsonl(chunks_path, [chunk.to_dict() for chunk in result.chunks])
        corpus = Corpus.load(chunks_path, mode)
    return corpus, result.report


def load_default_corpus(mode: str = DEFAULT_SEARCH_MODE) -> Corpus:
    return Corpus.load(TASK1 / "out" / "dataset_a" / "index" / "chunks.jsonl", mode)
