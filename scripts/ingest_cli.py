"""Инструмент подготовки данных: собрать корпус, проверить качество, дёрнуть внешний источник.

    python scripts/ingest_cli.py build    --data-dir Dataset_A/documents
    python scripts/ingest_cli.py build    --config configs/dataset_b.yaml --out out/dataset_b
    python scripts/ingest_cli.py validate --report out/dataset_a/ingest_report.json
    python scripts/ingest_cli.py external "Что такое OpenVPN?"
    python scripts/ingest_cli.py external "Что такое OpenVPN?" --base-url http://127.0.0.1:1
    python scripts/ingest_cli.py smoke

Коды возврата: 0 — успех, 1 — проверка не прошла, 2 — неверный ввод.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ragkb.reporting import (build_config as _config,
                             checks as _checks,
                             default_corpus as _default_corpus,
                             report_markdown as _report_markdown,
                             summary as _summary,
                             synthetic_corpus)


def cmd_build(args: argparse.Namespace) -> int:
    """Строит фрагменты и отчёт по указанному корпусу."""
    from ragkb.config import load_config
    from ragkb.ingest.pipeline import ingest_dataset, save_artifacts

    try:
        if args.config:
            # Переход на Dataset B: путь берётся из YAML, код ядра не меняется.
            cfg = load_config(args.config)
        else:
            cfg = _config(Path(args.data_dir) if args.data_dir else _default_corpus(),
                          Path(args.manifest) if args.manifest else None,
                          (args.target_chars, args.min_chars, args.max_chars), args.overlap_chars,
                          args.keep_boilerplate, snap_sentences=args.snap_sentences)
    except (ValueError, FileNotFoundError) as exc:
        # Неверный ввод — код 2 из докстринга, без трейсбека.
        print(f"неверный конфиг: {exc}", file=sys.stderr)
        return 2
    if not cfg.dataset.documents_path.is_dir():
        print(f"папка с документами не найдена: {cfg.dataset.documents_path}", file=sys.stderr)
        return 2
    started = time.perf_counter()
    try:
        result = ingest_dataset(cfg, verbose=not args.quiet)
    except RuntimeError as exc:
        # Папка есть, но читаемых документов в ней нет, или doc_id совпали.
        print(f"сборка не удалась: {exc}", file=sys.stderr)
        return 2
    # Контракт: индекс сохраняется в INDEX_DIR, если --out не задан явно.
    out_dir = Path(args.out or os.environ.get("INDEX_DIR") or Path("out") / cfg.dataset.name)
    out_dir = out_dir if out_dir.is_absolute() else REPO_ROOT / out_dir
    paths = save_artifacts(result, out_dir)

    summary = _summary(result.report)
    (out_dir / "ingest_report.md").write_text(_report_markdown(result.report, summary), encoding="utf-8")
    print(json.dumps({
        "ok": True, "summary": summary, "manifest_used": result.report["manifest_used"],
        "out_dir": str(out_dir), "files": paths,
        "wall_clock_s": round(time.perf_counter() - started, 2),
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Сверяет отчёт с порогами приёмки."""
    from ragkb.contracts import read_jsonl

    report_path = Path(args.report)
    if not report_path.is_file():
        print(f"not found: {report_path}", file=sys.stderr)
        return 2
    report = json.loads(report_path.read_text(encoding="utf-8"))
    chunks_path = Path(args.chunks) if args.chunks else report_path.parent / "index" / "chunks.jsonl"
    if not chunks_path.is_file():
        print(f"not found: {chunks_path}", file=sys.stderr)
        return 2
    chunks = read_jsonl(str(chunks_path))

    checks = _checks(report, chunks)
    for name, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL'}  {name:28s} {detail}")
    failed = [name for name, passed, _ in checks if not passed]
    print(f"\n{'OK' if not failed else 'FAILED: ' + ', '.join(failed)}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(
            {"ok": not failed, "checks": {name: passed for name, passed, _ in checks}},
            ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if not failed else 1


def cmd_external(args: argparse.Namespace) -> int:
    """Один запрос к внешнему источнику, в том числе при искусственном сбое."""
    from ragkb.external.settings import external_config
    from ragkb.external.wiki import WikiSource

    question = (args.question or "").strip()
    if not question:
        print("нужен текст вопроса", file=sys.stderr)
        return 2
    # Политика берётся из конфига и переменных окружения; аргументы её перекрывают.
    # None означает «флаг не задан»: тогда действуют EXTERNAL_TIMEOUT_SEC и YAML.
    cfg = external_config(args.config, enabled=False if args.disabled else None,
                          base_url=args.base_url,
                          timeout_s=None if args.timeout is None else min(args.timeout, 5.0),
                          max_results=args.k, retries=args.retries,
                          cache_ttl_s=0.0 if args.no_cache else None,
                          min_relevance=args.min_relevance)
    source = WikiSource(cfg)
    started = time.perf_counter()
    status = source.search(question, k=cfg.max_results)
    elapsed = (time.perf_counter() - started) * 1000

    print(f"status      {status.status}")
    print(f"provider    {status.provider}")
    print(f"latency     {elapsed:.0f} мс (по данным адаптера {status.latency_ms} мс)")
    print(f"запрос      {status.query_used!r}")
    print(f"уверенность {status.confidence:.2f} ({status.confidence_label})")
    print(f"попыток     {status.attempts}")
    print(f"detail      {status.detail}")
    for passage in status.passages:
        print(f"\n[{passage.title}] уверенность {passage.score:.2f} {passage.url}")
        print(f"  {passage.text[:400]}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(status.to_dict(), ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    # «unavailable» — ожидаемый итог демонстрации сбоя, а не ошибка запуска.
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    """Собирает синтетический корпус с битыми файлами и проверяет его целиком."""
    from ragkb.ingest.pipeline import ingest_dataset

    with tempfile.TemporaryDirectory(prefix="ragkb_smoke_") as tmp:
        root = Path(tmp) / "dataset_b" / "documents"
        expected = synthetic_corpus(root)
        # В smoke есть .txt: он проверяет, что неподдерживаемый формат не теряется молча.
        result = ingest_dataset(_config(root, None, (900, 250, 1400), 150, False,
                                        formats=("docx", "txt")), verbose=False)
        report = result.report
        chunk_rows = [chunk.to_dict() for chunk in result.chunks]
        ids = {chunk["doc_id"] for chunk in chunk_rows}
        checks = [
            ("readable documents kept", report["n_documents"] == len(expected)),
            ("broken file reported", any("broken" in row["file"] for row in report["load_errors"])),
            ("unsupported format reported", any(row["file"] == "scan.xlsx"
                                                for row in report["unsupported_files"])),
            ("nested file indexed", "Реестр контрагентов" in ids),
            ("txt file indexed", "notes" in ids),
            ("no manifest needed", report["manifest_used"] is False),
        ] + [(name, passed) for name, passed, _ in _checks(report, chunk_rows)]
        for name, passed in checks:
            print(f"{'PASS' if passed else 'FAIL'}  {name}")
        ok = all(passed for _, passed in checks)
        print(f"\n{'SMOKE OK' if ok else 'SMOKE FAILED'} — {report['n_documents']} документов, "
              f"{report['n_chunks']} фрагментов, файлов найдено {report['n_files_found']}")
        return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    """Собирает CLI с четырьмя подкомандами."""
    parser = argparse.ArgumentParser(prog="ingest_cli", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log-level", default="WARNING")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="индексация корпуса: фрагменты + отчёт")
    build.add_argument("--data-dir", default=None, help="папка с .docx (по умолчанию Dataset_A рядом)")
    build.add_argument("--config", default=None, help="YAML-конфиг датасета (Dataset B без правок кода)")
    build.add_argument("--manifest", default=None, help="необязательный manifest.jsonl")
    build.add_argument("--out", default=None, help="куда писать (по умолчанию INDEX_DIR или out/<датасет>)")
    build.add_argument("--target-chars", type=int, default=1200)
    build.add_argument("--min-chars", type=int, default=250)
    build.add_argument("--max-chars", type=int, default=1900)
    build.add_argument("--overlap-chars", type=int, default=200)
    # Границы фрагментов сдвигаются к концу предложения; отключается для сравнения сборок.
    build.add_argument("--no-snap-sentences", dest="snap_sentences", action="store_false")
    build.add_argument("--keep-boilerplate", action="store_true",
                       help="не удалять фразы, повторяющиеся в 80%% документов")
    build.add_argument("--quiet", action="store_true")
    build.set_defaults(func=cmd_build)

    validate = sub.add_parser("validate", help="проверить отчёт по порогам приёмки")
    validate.add_argument("--report", required=True)
    validate.add_argument("--chunks", default=None)
    validate.add_argument("--json-out", default=None)
    validate.set_defaults(func=cmd_validate)

    external = sub.add_parser("external", help="один запрос к внешнему источнику")
    external.add_argument("question", nargs="?", default="", help="текст вопроса")
    external.add_argument("--config", default=None, help="YAML с секцией external")
    external.add_argument("--base-url", default=None, help="эндпоинт MediaWiki")
    external.add_argument("--k", type=int, default=None, help="сколько статей брать")
    external.add_argument("--timeout", type=float, default=None,
                          help="по умолчанию из EXTERNAL_TIMEOUT_SEC или YAML")
    external.add_argument("--retries", type=int, default=None)
    external.add_argument("--min-relevance", type=float, default=None)
    external.add_argument("--no-cache", action="store_true")
    external.add_argument("--disabled", action="store_true", help="путь EXTERNAL_ENABLED=false")
    external.add_argument("--json-out", default=None)
    external.set_defaults(func=cmd_external)

    smoke = sub.add_parser("smoke", help="синтетический корпус с битыми файлами")
    smoke.set_defaults(func=cmd_smoke)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI."""
    from ragkb.config import load_env_file

    # .env из корня проекта: уже заданные переменные окружения главнее файла.
    load_env_file(REPO_ROOT / ".env")
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.WARNING),
                        format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
