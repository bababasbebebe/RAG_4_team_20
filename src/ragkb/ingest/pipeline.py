# src/ragkb/ingest/pipeline.py
"""Пайплайн загрузки: файлы -> документы -> дедуп -> фрагменты -> отчёт."""

from __future__ import annotations

import contextlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ragkb.chunking import chunk_document
from ragkb.config import AppConfig
from ragkb.contracts import Chunk, Document, write_jsonl
from ragkb.ingest.loaders import LOADERS, load_document
from ragkb.normalize import find_boilerplate, junk_ratio, normalize_key, words

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class IngestResult:
    """Результат прогона: документы, фрагменты и отчёт."""

    documents: list[Document] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)


def save_artifacts(result: IngestResult, artifacts_dir: Path) -> dict[str, str]:
    """Пишет documents.jsonl, index/chunks.jsonl и ingest_report.json в папку корпуса."""
    # Фрагменты лежат только в index/: две копии одного файла могли разойтись.
    index_dir = artifacts_dir / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "documents": artifacts_dir / "documents.jsonl",
        "chunks": index_dir / "chunks.jsonl",
        "report": artifacts_dir / "ingest_report.json",
    }
    root = Path(str(result.report.get("documents_path") or "."))
    rows = []
    for document in result.documents:
        row = document.to_dict()
        # Путь относительно корня корпуса: абсолютный путь машины разработчика в артефакте лишний.
        with contextlib.suppress(ValueError):
            row["path"] = Path(document.path).relative_to(root).as_posix()
        rows.append(row)
    write_jsonl(str(paths["documents"]), rows)
    write_jsonl(str(paths["chunks"]), [chunk.to_dict() for chunk in result.chunks])
    paths["report"].write_text(json.dumps(result.report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {key: str(value) for key, value in paths.items()}


def _all_files(root: Path, glob: str) -> list[Path]:
    """Все файлы по маске в стабильном порядке, включая неподдерживаемые форматы."""
    return sorted((path for path in root.glob(glob) if path.is_file()), key=lambda p: str(p))


def _supported(files: list[Path], formats: Iterable[str]) -> list[Path]:
    """Оставляет файлы тех форматов, для которых есть загрузчик."""
    allowed = {str(item).lower().lstrip(".") for item in formats}
    return [path for path in files if path.suffix.lower().lstrip(".") in allowed]


def _load_manifest(path: Path | None) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Читает manifest.jsonl; битая строка попадает в отчёт, а не роняет прогон."""
    if path is None or not path.is_file():
        return {}, []
    manifest: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    # Читаем построчно: битая строка манифеста — это отчёт, а не падение всего build.
    with path.open(encoding="utf-8-sig") as handle:
        lines = list(enumerate(handle, start=1))
    for line_no, raw_line in lines:
        if not raw_line.strip():
            continue
        try:
            row = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            errors.append({"file": path.name, "stage": "manifest", "line": line_no,
                           "error": f"invalid JSON: {exc}", "reason": "битая строка манифеста"})
            continue
        if not isinstance(row, dict):
            errors.append({"file": path.name, "stage": "manifest", "line": line_no,
                           "error": f"строка манифеста не объект, а {type(row).__name__}",
                           "reason": "строка манифеста не объект"})
            continue
        key = str(row.get("id") or row.get("doc_id") or "")
        if key:
            manifest[key] = row
    return manifest, errors


def _candidates(path: Path, root: Path) -> list[str]:
    """Ключи, по которым ищут запись в манифесте: путь от корпуса и имя файла."""
    try:
        relative = path.relative_to(root).with_suffix("").as_posix()
    except ValueError:  # путь вне корпуса — редкий случай
        return [path.stem]
    return [relative, path.stem] if relative != path.stem else [path.stem]


def _doc_id_for(path: Path, manifest: dict[str, dict[str, Any]], root: Path,
                id_from: str) -> tuple[str, dict[str, Any]]:
    """Берёт doc_id из манифеста или из пути; id_from=relpath главнее совпадения по имени."""
    if id_from == "relpath":
        relative = path.relative_to(root).with_suffix("").as_posix().replace("/", "__")
        return relative, manifest.get(relative) or manifest.get(path.stem) or {}
    for key in _candidates(path, root):
        if key in manifest:
            return key, manifest[key]
    return path.stem, {}


def _collisions(documents: list[Document]) -> list[dict[str, Any]]:
    """Документы с одинаковым doc_id: их фрагменты получили бы одинаковые chunk_id."""
    by_id: dict[str, list[str]] = {}
    for document in documents:
        by_id.setdefault(document.doc_id, []).append(document.path)
    return [{"doc_id": doc_id, "files": sorted(paths)}
            for doc_id, paths in sorted(by_id.items()) if len(paths) > 1]


def discover_documents(cfg: AppConfig) -> tuple[list[Document], list[dict[str, Any]], dict[str, Any]]:
    """Загружает все поддерживаемые файлы и собирает ошибки вместо падения прогона."""
    manifest, manifest_errors = _load_manifest(cfg.dataset.manifest_path)
    files = _all_files(cfg.dataset.documents_path, cfg.dataset.glob)
    # Формат из formats без загрузчика — «не поддерживается», а не «файл битый».
    supported = [path for path in _supported(files, cfg.dataset.formats)
                 if path.suffix.lower().lstrip(".") in LOADERS]
    documents: list[Document] = []
    errors: list[dict[str, Any]] = list(manifest_errors)
    # Сообщение подсказывает формат, который действительно поддерживается.
    have = sorted(LOADERS)
    supported_set = set(supported)
    skipped = [
        {"file": path.name, "stage": "load",
         "error": f"формат '.{path.suffix.lstrip('.')}' не поддерживается (есть: {have})",
         "reason": f"формат '.{path.suffix.lstrip('.')}' не поддерживается"}
        for path in files if path not in supported_set
    ]
    logger.info("found %d files in %s, supported %d",
                len(files), cfg.dataset.documents_path, len(supported))

    for path in supported:
        doc_id, meta = _doc_id_for(path, manifest, cfg.dataset.documents_path, cfg.dataset.id_from)
        try:
            documents.append(load_document(path, doc_id=doc_id,
                                           max_file_mb=cfg.dataset.max_file_mb, meta=meta))
        except Exception as exc:  # noqa: BLE001 — любой сбой файла только в отчёт
            logger.warning("failed to load %s: %s", path.name, exc)
            # reason без имени класса: его печатает демо и отчёт для человека.
            errors.append({"file": path.name, "stage": "load",
                           "error": f"{type(exc).__name__}: {exc}", "reason": str(exc)})
    counts = {"n_files_found": len(files), "n_files_supported": len(supported), "skipped": skipped}
    return documents, errors, counts


def _dedup(documents: list[Document]) -> tuple[list[Document], list[dict[str, Any]], list[dict[str, Any]]]:
    """Убирает только копию с тем же doc_id; копия под другим именем - отдельный документ.

    Контракт ищет документ по имени файла: если выбросить копию с другим именем,
    её doc_id никогда не попадёт в выдачу, а documents_indexed окажется меньше числа файлов.
    """
    seen: dict[str, str] = {}
    unique: list[Document] = []
    duplicates: list[dict[str, Any]] = []
    copies: list[dict[str, Any]] = []
    for document in documents:
        if not document.sha256:  # документ без хэша сравнивать не с чем
            unique.append(document)
            continue
        first = seen.get(document.sha256)
        if first == document.doc_id:
            duplicates.append({"doc_id": document.doc_id, "duplicate_of": first})
            continue
        if first is not None:
            copies.append({"doc_id": document.doc_id, "copy_of": first})
        else:
            seen[document.sha256] = document.doc_id
        unique.append(document)
    return unique, duplicates, copies


def _near_duplicate_pairs(chunks: list[Chunk], threshold: float = 0.8,
                          max_pairs: int = 50) -> list[dict[str, Any]]:
    """Пары документов с сильным пересечением пятисловных шинглов (похожие редакции)."""
    shingles: dict[str, set[str]] = {}
    for chunk in chunks:
        tokens = [normalize_key(word) for word in words(chunk.text)]
        shingles.setdefault(chunk.doc_id, set()).update(
            " ".join(tokens[i:i + 5]) for i in range(max(0, len(tokens) - 4))
        )
    pairs: list[dict[str, Any]] = []
    doc_ids = sorted(shingles)
    for i, left in enumerate(doc_ids):
        for right in doc_ids[i + 1:]:
            a, b = shingles[left], shingles[right]
            if not a or not b:
                continue
            jaccard = len(a & b) / len(a | b)
            if jaccard >= threshold:
                pairs.append({"doc_a": left, "doc_b": right, "jaccard": round(jaccard, 4)})
    pairs.sort(key=lambda row: -row["jaccard"])
    return pairs[:max_pairs]


def ingest_dataset(cfg: AppConfig, verbose: bool = True) -> IngestResult:
    """Прогоняет загрузку целиком и собирает отчёт о качестве корпуса."""
    started = time.perf_counter()
    documents, errors, counts = discover_documents(cfg)
    if not documents:
        raise RuntimeError(
            f"no documents loaded from {cfg.dataset.documents_path} "
            f"(glob={cfg.dataset.glob}, formats={cfg.dataset.formats}); errors: {errors[:5]}"
        )

    # Дедупликация раньше проверки коллизий: две копии одного файла — не ошибка конфига.
    documents, duplicates, copies = _dedup(documents)
    collisions = _collisions(documents)
    if collisions:
        # Иначе два файла дают одинаковые chunk_id и один молча вытесняет другой.
        raise RuntimeError(
            "doc_id collision: " + "; ".join(f"{row['doc_id']} <- {', '.join(row['files'])}"
                                             for row in collisions)
            + ". Переименуйте файлы или задайте dataset.id_from: relpath"
        )

    boilerplate: set[str] = set()
    if cfg.ingest.boilerplate_doc_ratio > 0:
        boilerplate = find_boilerplate([doc.text for doc in documents],
                                       doc_ratio=cfg.ingest.boilerplate_doc_ratio,
                                       min_documents=cfg.ingest.boilerplate_min_documents)
        logger.info("detected %d boilerplate sentences", len(boilerplate))

    chunks: list[Chunk] = []
    empty_docs: list[str] = []
    too_short_docs: list[dict[str, Any]] = []
    for document in documents:
        doc_chunks = chunk_document(document, cfg.chunking, drop_boilerplate=boilerplate)
        if not doc_chunks:
            empty_docs.append(document.doc_id)
        elif len(document.text) < cfg.ingest.min_document_chars:
            # Документ-заглушка индексируется, но попадает в отчёт: возможно, нужен повторный OCR.
            too_short_docs.append({"doc_id": document.doc_id, "n_chars": len(document.text),
                                   "path": Path(document.path).name})
        chunks.extend(doc_chunks)

    if not chunks:
        raise RuntimeError("chunking produced no chunks; check chunking config and input documents")

    texts = [chunk.text for chunk in chunks]
    ocr_doc_ids = {document.doc_id for document in documents if document.ocr}
    ocr_chunks = [chunk for chunk in chunks if chunk.doc_id in ocr_doc_ids]
    report: dict[str, Any] = {
        "dataset": cfg.dataset.name,
        "documents_path": str(cfg.dataset.documents_path),
        "manifest_used": cfg.dataset.manifest_path is not None and Path(cfg.dataset.manifest_path).is_file(),
        # Сколько файлов нашлось и куда делся каждый: документы + дубликаты + ошибки должны дать исходное число.
        "n_files_found": counts["n_files_found"],
        "n_files_supported": counts["n_files_supported"],
        "unsupported_files": counts["skipped"],
        "n_documents": len(documents),
        "n_chunks": len(chunks),
        "n_chars_total": sum(len(doc.text) for doc in documents),
        "chunk_chars": {
            "mean": round(sum(len(t) for t in texts) / len(texts), 1),
            "min": min(len(t) for t in texts),
            "max": max(len(t) for t in texts),
        },
        "empty_documents": empty_docs,
        "short_documents": too_short_docs,
        # load_errors — только сбои чтения; неподдерживаемый формат лежит в unsupported_files.
        "load_errors": errors,
        "duplicates": duplicates,
        # Побайтные копии под другим именем: проиндексированы, перечислены для проверки.
        "identical_copies": copies,
        "near_duplicates": _near_duplicate_pairs(chunks),
        "boilerplate_sentences": len(boilerplate),
        "quality": {
            "junk_ratio_all": round(sum(junk_ratio(t) for t in texts) / len(texts), 5),
            "junk_ratio_ocr": (round(sum(junk_ratio(c.text) for c in ocr_chunks) / len(ocr_chunks), 5)
                               if ocr_chunks else None),
            "n_ocr_chunks": len(ocr_chunks),
            "chunks_without_breadcrumb": sum(1 for c in chunks if not c.breadcrumb),
            "chunks_with_page": sum(1 for c in chunks if c.page is not None),
            "chunks_with_table_row": sum(1 for c in chunks if c.has_table),
            "distinct_pages": len({c.page for c in chunks if c.page is not None}),
        },
        "topics": {},
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    for document in documents:
        key = document.topic or "unknown"
        report["topics"][key] = report["topics"].get(key, 0) + 1

    if verbose:
        logger.info("ingested %d docs -> %d chunks in %.2fs",
                    len(documents), len(chunks), report["elapsed_s"])
    return IngestResult(documents=documents, chunks=chunks, report=report)
