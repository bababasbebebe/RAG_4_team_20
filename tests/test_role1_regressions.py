# tests/test_role1_regressions.py
"""Regression tests for review 5: ingest, normalisation, config contract, external policy.

Runs under pytest and as a plain script: ``python tests/test_role1_regressions.py``.
"""

from __future__ import annotations

import contextlib
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterator

# RAGKB_ROOT lets the file run from outside the repo; inside tests/ the default is correct.
ROOT = Path(os.environ.get("RAGKB_ROOT") or Path(__file__).resolve().parents[1])
for _extra in (ROOT / "src", ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

try:
    import pytest
except ImportError:  # the suite must still run as a script
    pytest = None

from ragkb.chunking import chunk_document
from ragkb.config import ChunkingConfig, load_config
from ragkb.contracts import Block, Document, check_chunks
from ragkb.normalize import clean_text, is_dot_leader

# Contract section 6: the external call must not take longer than 5 seconds.
CONTRACT_MAX_EXTERNAL_TIMEOUT_S = 5.0
# Contract section 2: variables that must be listed in .env.example.
CONTRACT_ENV_VARS = ("DATA_DIR", "INDEX_DIR", "EXTERNAL_ENABLED", "EXTERNAL_BASE_URL",
                     "EXTERNAL_TIMEOUT_SEC", "PORT")
# 1000 dots took 6.6 s with the original regex; a linear check needs microseconds.
DOT_RUN = 1000
DOT_LEADER_BUDGET_S = 0.5
# Reference: the original DOT_LEADER_RE, kept verbatim as the slow but trusted oracle.
REFERENCE_DOT_LEADER_RE = re.compile(r"(?:\.{4,}|…{2,}|\s\.{2,}\s)[\.|…\s]*\d*\s*$")
DIFF_SEED = 20240601
DIFF_CASES = 3000


def _parametrize(names: str, cases: list[tuple[Any, ...]]) -> Callable[[Callable[..., None]], Callable[..., None]]:
    """pytest.mark.parametrize when pytest exists; otherwise remembers cases for the script runner."""
    def decorate(func: Callable[..., None]) -> Callable[..., None]:
        func._cases = cases  # type: ignore[attr-defined]
        if not pytest:
            return func
        # One argname: pytest expects bare values, not 1-tuples.
        values = [case[0] for case in cases] if "," not in names else cases
        return pytest.mark.parametrize(names, values)(func)
    return decorate


@contextlib.contextmanager
def _env(**values: str | None) -> Iterator[None]:
    """Temporarily sets (str) or removes (None) environment variables."""
    saved = {name: os.environ.get(name) for name in values}
    try:
        for name, value in values.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextlib.contextmanager
def _attr(obj: Any, name: str, value: Any) -> Iterator[None]:
    """Temporarily replaces a module attribute."""
    saved = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, saved)


def _doc(blocks: list[Block]) -> Document:
    """In-memory document: chunking needs only blocks."""
    return Document(doc_id="X", title="T", text="", path="x.docx", blocks=blocks)


def _write_docx(path: Path) -> None:
    """Minimal readable .docx with a heading and two paragraphs."""
    import docx

    path.parent.mkdir(parents=True, exist_ok=True)
    document = docx.Document()
    document.add_heading("Правила пропуска", level=1)
    document.add_paragraph("Пропуск оформляется за два рабочих дня до визита посетителя.")
    document.add_paragraph("Временный пропуск выдаётся на срок не более тридцати дней.")
    document.save(str(path))


# --- normalize.clean_text: hyphenated line breaks -------------------------------------------

def test_hyphen_break_keeps_numeric_range() -> None:
    """'5.2.1-' + newline + '5.2.4' is a range of clauses, not a wrapped word."""
    text = clean_text("установленном п.п. 5.2.1-\n5.2.4 настоящего Положения.")
    assert "5.2.15.2.4" not in text, text
    assert "5.2.1" in text and "5.2.4" in text, text


def test_hyphen_break_still_joins_wrapped_word() -> None:
    """Ordinary syllable wrap from PDF conversion is still joined."""
    assert clean_text("в соот-\nветствии") == "в соответствии"


@_parametrize("raw, expected", [
    ("Flash-\nнакопители", "Flash-накопители"),
    ("ИТ-\nсопровождения", "ИТ-сопровождения"),
    ("CD-\nDVD", "CD-DVD"),
])
def test_hyphen_break_keeps_abbreviation_compound(raw: str, expected: str) -> None:
    """An abbreviation or a Latin word before the hyphen is part of a compound word."""
    assert clean_text(raw) == expected


def test_chunk_does_not_glue_numeric_range_across_blocks() -> None:
    """Two paragraphs from a PDF-converted .docx must not merge into a fake clause number."""
    chunks = chunk_document(_doc([
        Block(kind="heading", text="Порядок", level=1),
        Block(kind="paragraph", text="Срок установлен в п.п. 5.2.1-"),
        Block(kind="paragraph", text="5.2.4 настоящего Положения."),
    ]), ChunkingConfig())
    text = "\n".join(chunk.text for chunk in chunks)
    assert "5.2.15.2.4" not in text, text
    assert "5.2.4 настоящего" in text, text


# --- normalize.is_dot_leader -----------------------------------------------------------------

def test_dot_leader_is_fast_on_long_dot_run() -> None:
    """A dotted fill line must not trigger catastrophic regex backtracking."""
    line = "Подпись" + "." * DOT_RUN + " Иванов"
    started = time.perf_counter()
    is_dot_leader(line)
    elapsed = time.perf_counter() - started
    assert elapsed < DOT_LEADER_BUDGET_S, f"{elapsed:.2f} s for {DOT_RUN} dots"


@_parametrize("line, expected", [
    ("Раздел 1. Общие положения....................3", True),
    ("Термины и сокращения ................................ 3", True),
    ("Приложение 1……………………………………7", True),
    ("Раздел 2 .. Порядок работы с документами", False),
    ("Обычный абзац текста без точек-заполнителей.", False),
    ("....3", False),
])
def test_dot_leader_examples(line: str, expected: bool) -> None:
    """Known TOC lines are detected, ordinary text is not."""
    assert is_dot_leader(line) is expected


def test_dot_leader_agrees_with_reference_regex() -> None:
    """Differential check against the original regex on short random strings."""
    rng = random.Random(DIFF_SEED)
    alphabet = ". …|1 a\tЙ"
    for _ in range(DIFF_CASES):
        line = "Заголовок раздела " * rng.randint(0, 1) + "".join(
            rng.choice(alphabet) for _ in range(rng.randint(0, 24)))
        stripped = line.strip()
        expected = len(stripped) >= 12 and bool(REFERENCE_DOT_LEADER_RE.search(stripped))
        assert is_dot_leader(line) is expected, repr(line)


# --- contracts.check_chunks ------------------------------------------------------------------

def test_check_chunks_reports_missing_order_instead_of_raising() -> None:
    """The validator must report a broken row, not crash with TypeError."""
    rows = [{"chunk_id": "X::c0", "doc_id": "X", "order": 0, "text": "a", "n_chars": 1},
            {"chunk_id": "X::c1", "doc_id": "X", "text": "b", "n_chars": 1}]
    results = {name: passed for name, passed, _ in check_chunks(rows)}
    assert results["fields_exactly"] is False
    assert results["order_is_monotonic"] is False


# --- configs + ingest_cli: contract variables DATA_DIR / INDEX_DIR ---------------------------

@_parametrize("config_name", [("dataset_a.yaml",), ("dataset_b.yaml",)])
def test_dataset_yaml_honours_data_dir(config_name: str) -> None:
    """Contract: DATA_DIR selects the corpus; the YAML must not ignore it."""
    with tempfile.TemporaryDirectory() as tmp, _env(DATA_DIR=tmp, RAG_DOCUMENTS_PATH=None):
        cfg = load_config(ROOT / "configs" / config_name)
        assert cfg.dataset.documents_path.resolve() == Path(tmp).resolve()


def test_build_writes_chunks_into_index_dir() -> None:
    """Contract: INDEX_DIR is where the index is saved when --out is not given."""
    import ingest_cli

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        _write_docx(base / "corpus" / "documents" / "B-001.docx")
        index_dir = base / "index_dir"
        args = ingest_cli.build_parser().parse_args(
            ["build", "--data-dir", str(base / "corpus" / "documents"), "--quiet"])
        with _env(INDEX_DIR=str(index_dir)), _attr(ingest_cli, "REPO_ROOT", base / "repo"):
            code = ingest_cli.cmd_build(args)
        assert code == 0
        assert (index_dir / "index" / "chunks.jsonl").is_file()


def test_build_with_missing_corpus_returns_bad_input_code() -> None:
    """A corpus path without documents is bad input (exit code 2), not a traceback."""
    import ingest_cli

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        args = ingest_cli.build_parser().parse_args(
            ["build", "--config", str(ROOT / "configs" / "dataset_b.yaml"), "--quiet"])
        with _env(DATA_DIR=str(base / "nope"), RAG_DOCUMENTS_PATH=None, INDEX_DIR=None), \
                _attr(ingest_cli, "REPO_ROOT", base / "repo"):
            code = ingest_cli.cmd_build(args)
        assert code == 2


# --- external.settings: timeout policy -------------------------------------------------------

def test_env_timeout_is_capped_at_contract_limit() -> None:
    """EXTERNAL_TIMEOUT_SEC=30 is clamped to the 5 s contract limit instead of being used as is."""
    from ragkb.external.settings import external_config

    with _env(EXTERNAL_TIMEOUT_SEC="30", EXTERNAL_ENABLED=None, EXTERNAL_BASE_URL=None):
        assert external_config().timeout_s <= CONTRACT_MAX_EXTERNAL_TIMEOUT_S


def test_env_override_is_validated_without_yaml() -> None:
    """Without YAML the env override must pass the same validation as the YAML path."""
    from ragkb.external.settings import external_config

    with tempfile.TemporaryDirectory() as tmp, \
            _env(EXTERNAL_TIMEOUT_SEC="0", EXTERNAL_ENABLED=None, EXTERNAL_BASE_URL=None):
        try:
            external_config(Path(tmp) / "missing.yaml")
        except ValueError as exc:
            assert "timeout_s" in str(exc)
        else:
            raise AssertionError("timeout_s=0 accepted from EXTERNAL_TIMEOUT_SEC")


# --- additions: identical copies, timeout status, .env loader, relative paths ----------------

def test_identical_copy_under_another_name_is_indexed() -> None:
    """A byte copy with a different file name keeps its own doc_id: the contract looks it up by name."""
    from ragkb.config import AppConfig, DatasetConfig, IngestConfig
    from ragkb.ingest.pipeline import ingest_dataset

    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "documents"
        _write_docx(corpus / "B-001.docx")
        (corpus / "B-004.docx").write_bytes((corpus / "B-001.docx").read_bytes())
        report = ingest_dataset(AppConfig(dataset=DatasetConfig(name="t", documents_path=corpus),
                                          ingest=IngestConfig(boilerplate_doc_ratio=0.0)),
                                verbose=False).report
        assert report["n_documents"] == 2, report["n_documents"]
        assert report["identical_copies"] == [{"doc_id": "B-004", "copy_of": "B-001"}]
        assert report["duplicates"] == []


def test_hung_server_reports_timeout_not_unavailable() -> None:
    """A read timeout is its own contract status: 'timeout', not 'unavailable'."""
    import requests

    from ragkb.config import ExternalConfig
    from ragkb.external.wiki import WikiSource

    class _Hung:
        def get(self, *args: object, **kwargs: object) -> None:
            raise requests.ReadTimeout("read timed out")

    status = WikiSource(ExternalConfig(base_url="http://localhost/w/api.php", timeout_s=0.5, retries=1),
                        session=_Hung()).search("Что такое OpenVPN?")
    assert status.status == "timeout", status.status


def test_load_env_file_parses_quotes_comments_bom_and_keeps_existing() -> None:
    """KEY=VALUE, comments, BOM and quotes are parsed; an already set variable wins."""
    from ragkb.config import load_env_file

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / ".env"
        path.write_bytes("\ufeff# comment\nRAGKB_T1=\"a b\"\nRAGKB_T2='x'\nRAGKB_T3=keep\n\nbroken line\n"
                         .encode("utf-8"))
        with _env(RAGKB_T1=None, RAGKB_T2=None, RAGKB_T3="from-env"):
            applied = load_env_file(path)
            assert os.environ["RAGKB_T1"] == "a b" and os.environ["RAGKB_T2"] == "x"
            assert os.environ["RAGKB_T3"] == "from-env"
            assert set(applied) == {"RAGKB_T1", "RAGKB_T2"}
        assert load_env_file(Path(tmp) / "missing.env") == {}


def test_documents_jsonl_stores_path_relative_to_corpus() -> None:
    """documents.jsonl must not carry the developer's absolute path."""
    from ragkb.config import AppConfig, DatasetConfig, IngestConfig
    from ragkb.contracts import read_jsonl
    from ragkb.ingest.pipeline import ingest_dataset, save_artifacts

    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "documents"
        _write_docx(corpus / "sub" / "B-001.docx")
        result = ingest_dataset(AppConfig(dataset=DatasetConfig(name="t", documents_path=corpus),
                                          ingest=IngestConfig(boilerplate_doc_ratio=0.0)), verbose=False)
        paths = save_artifacts(result, Path(tmp) / "out")
        assert [row["path"] for row in read_jsonl(paths["documents"])] == ["sub/B-001.docx"]


def _run_as_script() -> int:
    """Runs every test function, expands parametrised cases, prints a summary."""
    passed = failed = 0
    for name, func in sorted(globals().items()):
        if not (name.startswith("test_") and callable(func)):
            continue
        for case in getattr(func, "_cases", [()]):
            label = f"{name}{list(case) if case else ''}"
            try:
                func(*case)
            except Exception as exc:  # noqa: BLE001 - the runner reports every failure
                failed += 1
                print(f"FAIL {label}: {type(exc).__name__}: {str(exc)[:160]}")
            else:
                passed += 1
                print(f"PASS {label}")
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_as_script())
