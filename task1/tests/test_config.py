"""Конфиг: типы полей, опечатки и formats строкой — самые тихие источники ошибок."""

from __future__ import annotations

import pytest

from ragkb.config import load_config


def _write(tmp_path, body: str):
    """Пишет YAML-конфиг во временную папку."""
    path = tmp_path / "config.yaml"
    path.write_text(body, encoding="utf-8")
    return path


BASE = """
dataset:
  name: t
  documents_path: documents
  formats: {formats}
ingest:
  boilerplate_doc_ratio: {ratio}
chunking:
  target_chars: 900
"""


def test_single_format_string_is_not_split_into_letters(tmp_path):
    """`formats: docx` — это один формат, а не кортеж из четырёх букв."""
    cfg = load_config(_write(tmp_path, BASE.format(formats="docx", ratio=0.8)))
    assert cfg.dataset.formats == ("docx",)


def test_format_list_and_dots_are_normalised(tmp_path):
    """`[".DOCX"]` и `[docx]` должны означать одно и то же."""
    cfg = load_config(_write(tmp_path, BASE.format(formats='[".DOCX"]', ratio=0.8)))
    assert cfg.dataset.formats == ("docx",)


def test_unknown_key_is_an_error_not_a_default(tmp_path):
    """Опечатка в ключе не должна молча оставлять значение по умолчанию."""
    body = """
dataset:
  name: t
  documents_path: documents
chunking:
  targt_chars: 111
"""
    with pytest.raises(ValueError, match="unknown keys"):
        load_config(_write(tmp_path, body))


def test_unknown_section_is_an_error(tmp_path):
    """Опечатка в имени секции тоже должна падать, а не игнорироваться."""
    body = """
dataset:
  name: t
  documents_path: documents
retrieval:
  top_k: 5
"""
    with pytest.raises(ValueError, match="unknown sections"):
        load_config(_write(tmp_path, body))


def test_boolean_from_env_is_coerced(tmp_path, monkeypatch):
    """EXTERNAL_ENABLED=false должен выключать источник, а не оставаться строкой."""
    monkeypatch.setenv("EXTERNAL_ENABLED", "false")
    body = BASE.format(formats="docx", ratio=0.8) + """
external:
  enabled: ${EXTERNAL_ENABLED:-true}
  timeout_s: ${EXTERNAL_TIMEOUT_SEC:-5}
"""
    cfg = load_config(_write(tmp_path, body))
    assert cfg.external.enabled is False
    assert cfg.external.timeout_s == 5.0


def test_bad_boolean_names_the_field(tmp_path):
    """Нечисловое значение bool — ошибка с именем поля, а не тихий False."""
    body = BASE.format(formats="docx", ratio=0.8) + """
external:
  enabled: maybe
"""
    with pytest.raises(ValueError, match="'enabled'"):
        load_config(_write(tmp_path, body))


def test_id_from_is_validated(tmp_path):
    """Неизвестный id_from не должен тихо вести себя как stem."""
    body = """
dataset:
  name: t
  documents_path: documents
  id_from: fullpath
"""
    with pytest.raises(ValueError, match="id_from"):
        load_config(_write(tmp_path, body))
