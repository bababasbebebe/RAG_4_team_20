# src/ragkb/__init__.py
"""Подготовка данных: загрузка документов, чанкинг, отчёт о качестве и внешний источник."""

from ragkb.config import AppConfig, load_config
from ragkb.contracts import Block, Chunk, Document, read_jsonl, write_jsonl
from ragkb.external.base import ExternalPassage, ExternalStatus
from ragkb.external.wiki import WikiSource
from ragkb.ingest.pipeline import IngestResult, ingest_dataset, save_artifacts

__version__ = "1.1.0"

__all__ = [
    "AppConfig", "Block", "Chunk", "Document", "ExternalPassage", "ExternalStatus",
    "IngestResult", "WikiSource", "ingest_dataset", "load_config", "read_jsonl",
    "save_artifacts", "write_jsonl", "__version__",
]
