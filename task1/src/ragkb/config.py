"""Конфиг подготовки данных: YAML с подстановкой переменных окружения."""

from __future__ import annotations

import logging
import os
import re
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_ENV_PATTERN = re.compile(r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-?(?P<default>[^}]*))?\}")
logger = logging.getLogger(__name__)

# Только docx: по условию Dataset B приходит в том же формате, что и Dataset A.
DEFAULT_FORMATS = ("docx",)
# Контракт, раздел 6: обращение к внешнему источнику - не более 5 секунд.
MAX_EXTERNAL_TIMEOUT_S = 5.0


def _expand_env(value: Any) -> Any:
    """Рекурсивно подставляет ${VAR} и ${VAR:-значение} по всему конфигу."""
    if isinstance(value, str):
        def repl(match: re.Match[str]) -> str:
            name, default = match.group("name"), match.group("default")
            current = os.environ.get(name, "")
            if current or default is None:
                return current
            return default
        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    return value


@dataclass(slots=True)
class DatasetConfig:
    """Где лежат документы и откуда берётся doc_id."""

    name: str
    documents_path: Path
    manifest_path: Path | None = None
    glob: str = "**/*"
    formats: tuple[str, ...] = DEFAULT_FORMATS
    max_file_mb: float = 50.0
    id_from: str = "stem"


@dataclass(slots=True)
class IngestConfig:
    """Правила чистки корпуса при загрузке."""

    boilerplate_doc_ratio: float = 0.8
    min_document_chars: int = 80
    boilerplate_min_documents: int = 3


@dataclass(slots=True)
class ChunkingConfig:
    """Размеры фрагментов в символах."""

    target_chars: int = 1200
    min_chars: int = 250
    max_chars: int = 1900
    overlap_chars: int = 200
    breadcrumb: bool = True
    # Границы фрагмента сдвигаются к концу предложения: иначе цитата начинается с обрывка.
    snap_sentences: bool = True

    def __post_init__(self) -> None:
        """Отсекает размеры, на которых чанкинг зацикливается или теряет смысл."""
        if self.max_chars <= 0 or self.target_chars <= 0:
            raise ValueError(f"chunking: target_chars и max_chars должны быть > 0, "
                             f"получено {self.target_chars} и {self.max_chars}")
        if self.target_chars > self.max_chars:
            raise ValueError(f"chunking: target_chars ({self.target_chars}) больше "
                             f"max_chars ({self.max_chars})")
        if not 0 <= self.min_chars <= self.max_chars:
            raise ValueError(f"chunking: нужно 0 <= min_chars <= max_chars, "
                             f"получено {self.min_chars} и {self.max_chars}")
        if self.overlap_chars < 0:
            raise ValueError(f"chunking: overlap_chars не может быть отрицательным, "
                             f"получено {self.overlap_chars}")
        # Перекрытие занимает больше половины фрагмента — под текст не остаётся места.
        if self.overlap_chars > self.max_chars // 2:
            raise ValueError(f"chunking: overlap_chars ({self.overlap_chars}) больше половины "
                             f"max_chars ({self.max_chars // 2}); уменьшите перекрытие")


@dataclass(slots=True)
class ExternalConfig:
    """Политика обращения к внешнему источнику."""

    enabled: bool = True
    base_url: str = "https://ru.wikipedia.org/w/api.php"
    timeout_s: float = 5.0
    max_results: int = 2
    retries: int = 2
    breaker_failures: int = 3
    breaker_cooldown_s: float = 60.0
    # Отсев шума: статья, где не нашлось ни одного слова вопроса, ниже этого порога.
    min_relevance: float = 0.20
    max_passage_chars: int = 1200
    cache_ttl_s: float = 900.0
    # Кэш живёт в процессе: предел записей не даёт ему расти бесконечно.
    cache_max_entries: int = 256
    language: str = "ru"

    def __post_init__(self) -> None:
        """Отсекает политику, при которой источник заведомо не работает."""
        if not 0 < self.timeout_s:
            raise ValueError(f"external: timeout_s должен быть > 0, получено {self.timeout_s}")
        # Больше 5 с контракт не разрешает: урезаем с предупреждением, а не роняем стенд.
        if self.timeout_s > MAX_EXTERNAL_TIMEOUT_S:
            logger.warning("external: timeout_s=%s урезан до %s с по контракту",
                           self.timeout_s, MAX_EXTERNAL_TIMEOUT_S)
            self.timeout_s = MAX_EXTERNAL_TIMEOUT_S
        if self.retries < 0:
            raise ValueError(f"external: retries не может быть отрицательным, получено {self.retries}")
        if self.breaker_failures < 1:
            raise ValueError(f"external: breaker_failures должен быть >= 1, "
                             f"получено {self.breaker_failures}")
        if not 0.0 <= self.min_relevance <= 1.0:
            raise ValueError(f"external: min_relevance должен быть в [0, 1], "
                             f"получено {self.min_relevance}")
        if self.max_results < 1 or self.cache_max_entries < 0:
            raise ValueError(f"external: max_results >= 1 и cache_max_entries >= 0, "
                             f"получено {self.max_results} и {self.cache_max_entries}")


@dataclass(slots=True)
class AppConfig:
    """Полный конфиг прогона: датасет, загрузка, чанкинг, внешний источник."""

    dataset: DatasetConfig
    ingest: IngestConfig = field(default_factory=IngestConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    external: ExternalConfig = field(default_factory=ExternalConfig)


_TRUE_TOKENS = frozenset({"1", "true", "yes", "on", "y", "t"})
_FALSE_TOKENS = frozenset({"0", "false", "no", "off", "n", "f"})


def _coerce(value: Any, target: type, field_name: str) -> Any:
    """Приводит подставленную строку к типу поля, иначе EXTERNAL_ENABLED=false останется строкой."""
    if not isinstance(value, str):
        return value
    if target is bool:
        token = value.strip().lower()
        if token in _TRUE_TOKENS:
            return True
        if token in _FALSE_TOKENS:
            return False
        raise ValueError(f"config field {field_name!r}: {value!r} is not a boolean")
    if target is float:
        try:
            return float(value)
        except ValueError as exc:
            raise ValueError(f"config field {field_name!r}: {value!r} is not a float") from exc
    if target is int:
        try:
            return int(float(value))
        except ValueError as exc:
            raise ValueError(f"config field {field_name!r}: {value!r} is not an int") from exc
    if target is Path:
        return Path(value)
    return value


def _formats(value: Any) -> tuple[str, ...]:
    """Список форматов; одиночная строка не должна превращаться в кортеж из букв."""
    if isinstance(value, str):
        value = [value]
    return tuple(str(item).lower().lstrip(".") for item in value if str(item).strip())


def _build(cls: type, payload: dict[str, Any] | None, section: str) -> Any:
    """Создаёт dataclass из словаря; неизвестный ключ — ошибка, а не тихий дефолт."""
    payload = {} if payload is None else payload
    if not isinstance(payload, dict):
        raise ValueError(f"config section {section!r}: ожидался словарь, получено {type(payload).__name__}")
    hints = typing.get_type_hints(cls)
    unknown = sorted(set(payload) - set(hints))
    if unknown:
        raise ValueError(f"config section {section!r}: unknown keys {unknown}; "
                         f"known keys: {sorted(hints)}")
    kwargs: dict[str, Any] = {}
    for key, value in payload.items():
        hint = hints[key]
        inner = [arg for arg in getattr(hint, "__args__", ()) if arg is not type(None)]
        kwargs[key] = _coerce(value, inner[0] if inner else hint, key)
    return cls(**kwargs)


def load_env_file(path: str | Path) -> dict[str, str]:
    """Читает KEY=VALUE из .env; уже заданные переменные окружения не перекрывает."""
    env_path = Path(path)
    applied: dict[str, str] = {}
    if not env_path.is_file():
        return applied
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        value = value.strip()
        # Кавычки вокруг значения снимаем только парные: 'a' и "a".
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name and name not in os.environ:
            os.environ[name] = value
            applied[name] = value
    return applied


def load_config(path: str | Path) -> AppConfig:
    """Читает YAML, подставляет env и разрешает пути относительно файла конфига."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"config not found: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        raw = _expand_env(yaml.safe_load(handle) or {})
    if not isinstance(raw, dict) or "dataset" not in raw:
        raise ValueError(f"{config_path}: missing 'dataset' section")

    base_dir = config_path.parent

    def resolve(value: str | None) -> Path | None:
        """Абсолютный путь оставляем, относительный считаем от папки конфига."""
        if not value:
            return None
        candidate = Path(value).expanduser()
        return candidate if candidate.is_absolute() else (base_dir / candidate).resolve()

    known_sections = {"dataset", "ingest", "chunking", "external"}
    unknown = sorted(set(raw) - known_sections)
    if unknown:
        raise ValueError(f"{config_path}: unknown sections {unknown}; known: {sorted(known_sections)}")

    if not isinstance(raw["dataset"], dict):
        raise ValueError(f"{config_path}: раздел 'dataset' должен быть словарём, "
                         f"получено {type(raw['dataset']).__name__}")
    ds_raw = dict(raw["dataset"])
    ds_raw["documents_path"] = resolve(ds_raw.get("documents_path", "documents"))
    ds_raw["manifest_path"] = resolve(ds_raw.get("manifest_path"))
    ds_raw["formats"] = _formats(ds_raw.get("formats", DEFAULT_FORMATS))
    dataset = _build(DatasetConfig, ds_raw, "dataset")
    if dataset.documents_path is None:
        raise ValueError(f"{config_path}: dataset.documents_path is not set")
    if dataset.id_from not in {"stem", "relpath"}:
        raise ValueError(f"{config_path}: dataset.id_from must be 'stem' or 'relpath', "
                         f"got {dataset.id_from!r}")

    return AppConfig(
        dataset=dataset,
        ingest=_build(IngestConfig, raw.get("ingest"), "ingest"),
        chunking=_build(ChunkingConfig, raw.get("chunking"), "chunking"),
        external=_build(ExternalConfig, raw.get("external"), "external"),
    )
