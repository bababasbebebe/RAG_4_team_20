"""Единственное место, где движок, ранжирование и агент получают друг друга."""
import asyncio
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic
from uuid import uuid4

import requests

from task4.search import Corpus, DEFAULT_SEARCH_MODE, Retrieved, ROOT, TASK1, PROFILE, DATASET
from task4.answers import Agent, public_query
from task4.generation import ModelSettings
from task3.agent import PUBLIC_TERMS

DEFAULT_INDEX = TASK1 / "out" / "dataset_a" / "index" / "chunks.jsonl"
LOG = logging.getLogger(__name__)

from ragkb.config import load_config
from ragkb.contracts import write_jsonl
from ragkb.external.settings import external_config
from ragkb.external.wiki import WikiSource
from ragkb.ingest.pipeline import ingest_dataset
from ragkb.reporting import default_manifest
from ragkb.search.engine import MODES


def load_env():
    """Параметры стенда имеют приоритет над .env."""
    path = ROOT / ".env"
    if path.is_file():
        for line in path.read_text("utf-8-sig").splitlines():
            key, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and re.fullmatch(r"[a-zA-Z_]\w*", key.strip()):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


@dataclass(frozen=True)
class Settings:
    data_dir: Path | None = None
    index_dir: Path = ROOT / "index"
    role1_config: Path = PROFILE
    search_mode: str = DEFAULT_SEARCH_MODE
    external_enabled: bool = False
    model: ModelSettings = ModelSettings()

    def __post_init__(self):
        if self.search_mode not in MODES:
            raise ValueError(f"RAG_SEARCH_MODE must be one of {MODES}")

    @classmethod
    def load(cls):
        load_env()
        source = os.getenv("DATA_DIR")
        enabled = os.getenv("EXTERNAL_ENABLED", "false").strip().lower()
        if enabled not in {"true", "false"}:
            raise ValueError("EXTERNAL_ENABLED must be true or false")
        return cls(
            data_dir=(ROOT / source).resolve() if source else None,
            index_dir=(ROOT / (os.getenv("INDEX_DIR") or "index")).resolve(),
            role1_config=(ROOT / (os.getenv("ROLE1_CONFIG") or PROFILE)).resolve(),
            search_mode=os.getenv("RAG_SEARCH_MODE", DEFAULT_SEARCH_MODE).strip().lower(),
            external_enabled=enabled == "true",
            model=ModelSettings.load(),
        )


class SearchCorpus(Corpus):
    def candidates(self, question: str, top_k: int):
        """Для оценки сохраняем слабые совпадения отдельно от основного контекста."""
        hits, weights = self.search(question, top_k)
        if self.engine is None or len(hits) >= top_k or not weights:
            return hits, weights, hits
        scores, _ = self.engine.lexical.bm25(list(weights))
        used = {self.by_id[hit.chunk["chunk_id"]] for hit in hits}
        tail = sorted((i for i, score in enumerate(scores) if score > 0 and i not in used),
                      key=lambda i: (-scores[i], self.rows[i]["chunk_id"]))
        ranked = hits.copy()
        for i in tail[:top_k - len(hits)]:
            entry = self.item(i, len(ranked) + 1, scores[i])
            entry.chunk["ranking"] = "bm25_backfill"
            ranked.append(entry)
        return hits, weights, ranked

    def document(self, entry):
        # Идентификаторы повторяются между корпусами. Читаем только этот снимок.
        return [self.item(i, entry.rank, entry.score) for i, row in enumerate(self.rows)
                if row["doc_id"] == entry.doc_id and entry.source_type == "local"]


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Project:
    def __init__(self, settings):
        self.settings = settings
        self.config = load_config(settings.role1_config)
        self.folder = settings.data_dir or self.config.dataset.documents_path
        self.directory = settings.index_dir
        self.pointer = self.directory / "current.json"

    def initial(self):
        if self.pointer.is_file():
            try:
                info = json.loads(self.pointer.read_text("utf8"))
                generation = info["generation"]
                if not re.fullmatch(r"[0-9a-f]{32}", generation):
                    raise ValueError("invalid generation")
                chunks = self.directory / generation / "chunks.jsonl"
                if (self.settings.data_dir and Path(info["folder"]) != self.folder
                        or info["profile"] != checksum(self.settings.role1_config)):
                    return SearchCorpus(mode=self.settings.search_mode)
                if checksum(chunks) != info["sha256"]:
                    raise ValueError("index checksum mismatch")
                return SearchCorpus.load(chunks, self.settings.search_mode)
            except (ValueError, KeyError, TypeError, OSError, RuntimeError):
                LOG.exception("Ошибка чтения индекса. Повторите POST /index.")
                return SearchCorpus(mode=self.settings.search_mode)
        if (self.settings.data_dir is None and self.settings.role1_config == PROFILE
                and self.directory == ROOT / "index" and DEFAULT_INDEX.is_file()
                and self.folder == DATASET / "documents"):
            return SearchCorpus.load(DEFAULT_INDEX, self.settings.search_mode)
        return SearchCorpus(mode=self.settings.search_mode)

    def rebuild(self, folder, deadline):
        if not folder.is_dir():
            raise ValueError("data_dir does not point to a readable directory.")
        cfg = load_config(self.settings.role1_config)
        cfg.dataset.documents_path = folder
        cfg.dataset.manifest_path = default_manifest(folder)
        result = ingest_dataset(cfg, verbose=False)
        # Участник 1 допускает относительные ключи манифеста. HTTP отдаёт ровно stem.
        names = {document.doc_id: Path(document.path).stem for document in result.documents}
        if len(set(names.values())) != len(names):
            raise ValueError("doc_id collision: duplicate DOCX filenames")
        for chunk in result.chunks:
            if names[chunk.doc_id] != chunk.doc_id:
                chunk.doc_id = names[chunk.doc_id]
                chunk.chunk_id = f"{chunk.doc_id}::c{chunk.order:04d}"
        self.directory.mkdir(parents=True, exist_ok=True)
        generation = uuid4().hex
        with TemporaryDirectory(dir=self.directory) as tmp:
            stage = Path(tmp) / generation
            stage.mkdir()
            chunks = stage / "chunks.jsonl"
            write_jsonl(chunks, [c.to_dict() for c in result.chunks])
            prepared = SearchCorpus.load(chunks, self.settings.search_mode)
            if not prepared.count():
                raise ValueError("empty_index")
            (stage / "report.json").write_text(json.dumps(result.report, ensure_ascii=False, indent=2), "utf8")
            info = dict(generation=generation, folder=str(folder), sha256=checksum(chunks),
                        profile=checksum(self.settings.role1_config))
            pointer = Path(tmp) / "current.json"
            pointer.write_text(json.dumps(info, ensure_ascii=False), "utf8")
            if monotonic() >= deadline:
                raise TimeoutError("index_timeout")
            stage.rename(self.directory / generation)
            pointer.replace(self.pointer)
        return prepared, result.report

    def agent(self, client):
        wiki = WikiLookup(self.settings.role1_config) if self.settings.external_enabled else None
        return Agent(self.settings.model, client, wiki)


class PublicWiki(WikiSource):
    """Запрашиваем точные названия для технических терминов из белого списка."""

    def _collect_titles(self, phrases, k, deadline):
        names = phrases[0].split() if phrases else []
        if names and all(name.casefold() in PUBLIC_TERMS for name in names):
            return names[:k], phrases[0]
        return super()._collect_titles(phrases, k, deadline)

    def _get(self, params, deadline=None):
        if params.get("prop") == "extracts":
            params = {**params, "redirects": "1"}
            if "|" in params["titles"]:
                params.update(exintro="1", exlimit="2")
            else:
                params.pop("exintro", None)
                params["exchars"] = "1200"
        return super()._get(params, deadline)


class WikiLookup:
    def __init__(self, profile):
        config = external_config(profile, enabled=True)
        self.session = requests.Session()
        self.session.trust_env = False
        self.source = PublicWiki(config, session=self.session)
        self.timeout = min(4.85, config.timeout_s)
        self.busy = Lock()

    async def search(self, question):
        query = public_query(question)
        if not query:
            return "disabled", []
        try:
            return await asyncio.wait_for(asyncio.to_thread(self.lookup, query), self.timeout)
        except TimeoutError:
            return "timeout", []
        except Exception:
            LOG.exception("Ошибка внешнего поиска")
            return "error", []

    def lookup(self, query):
        if not self.busy.acquire(blocking=False):
            return "unavailable", []
        try:
            result = self.source.search(query)
        finally:
            self.busy.release()
        if result.status == "empty":
            return "ok", []
        if result.status != "ok":
            return ("timeout" if result.status == "timeout" else "unavailable"), []
        return "ok", [
            Retrieved(doc_id=p.title, title=p.title, excerpt=p.text, source_type="external",
                      rank=i, score=p.score, url=p.url)
            for i, p in enumerate(result.passages, 1)
        ]

