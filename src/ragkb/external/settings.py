# src/ragkb/external/settings.py
"""Политика внешнего источника: значения по умолчанию, YAML и переменные контракта."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from ragkb.config import ExternalConfig, _coerce, load_config

# Переменные, которые контракт разрешает менять на приёмке.
ENV_VARIABLES = ("EXTERNAL_ENABLED", "EXTERNAL_BASE_URL", "EXTERNAL_TIMEOUT_SEC")
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "dataset_a.yaml"


def _apply_env(cfg: ExternalConfig) -> ExternalConfig:
    """Переменные окружения главнее файла: их разрешено менять после фиксации версии."""
    changes: dict[str, object] = {}
    for name in ENV_VARIABLES:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            continue
        field_name = {"EXTERNAL_ENABLED": "enabled", "EXTERNAL_BASE_URL": "base_url",
                      "EXTERNAL_TIMEOUT_SEC": "timeout_s"}[name]
        target = {"enabled": bool, "base_url": str, "timeout_s": float}[field_name]
        changes[field_name] = _coerce(raw, target, field_name)
    # replace() заново вызывает __post_init__: значение из окружения проходит ту же проверку.
    return replace(cfg, **changes)


def external_config(config_path: str | Path | None = None, **overrides: object) -> ExternalConfig:
    """Конфиг внешнего источника: YAML (если есть) -> переменные окружения -> аргументы."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    base = load_config(path).external if path.is_file() else ExternalConfig()
    cfg = _apply_env(base)
    return replace(cfg, **{key: value for key, value in overrides.items() if value is not None})
