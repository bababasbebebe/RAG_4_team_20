"""Политика стенда для OpenAI-совместимого клиента из task3."""
from dataclasses import dataclass, field, replace
import logging
import os
from time import monotonic
from urllib.parse import urlsplit

import httpx

from task3 import agent


def _headers(key):
    return {"Authorization": f"Bearer {key}"} if key else {}


def _mode(url, name, key):
    choice = os.getenv("RAG_LLM", "0").lower().strip()
    if choice in {"0", "off", "false", "no"}:
        return "extractive"
    if choice in {"1", "on", "true", "yes"}:
        return "llm"
    if choice != "auto":
        raise ValueError("RAG_LLM must be 0, 1 or auto")
    # Проба выполняется один раз при старте и не содержит данных пользователя.
    limit = min(15.0, max(0.1, float(os.getenv("RAG_LLM_MAX_SECONDS", "12"))))
    with httpx.Client(timeout=limit, trust_env=False) as client:
        try:
            started = monotonic()
            response = client.post(url + "/chat/completions", headers=_headers(key), json={
                "model": name, "temperature": 0, "max_tokens": 64, "stream": False,
                "messages": [{"role": "user", "content": agent._LLM_PROBE_FILLER +
                              "\nКратко опишите условия труда одним предложением."}],
            })
            response.raise_for_status()
            if response.json()["choices"][0]["message"]["content"] and monotonic() - started <= limit:
                return "llm"
        except (httpx.HTTPError, KeyError, TypeError, IndexError, ValueError):
            logging.getLogger(__name__).warning("Проба LLM не прошла, активирован отбор цитат.")
    return "extractive"


@dataclass(frozen=True)
class ModelSettings:
    llm_base_url: str = "http://127.0.0.1:8081/v1"
    llm_model: str = "qwen3.5-2b"
    llm_api_key: str = field(default="", repr=False)
    llm_json_schema: bool = True
    llm_reasoning_effort: str = ""
    llm_mode: str = "extractive"
    deadline: float = 45.0

    @classmethod
    def load(cls):
        defaults = cls()
        base = os.getenv("LLM_BASE_URL", "").rstrip("/") or defaults.llm_base_url
        url = urlsplit(base)
        if (url.scheme not in ("http", "https") or not url.hostname
                or url.username or url.password or url.query or url.fragment):
            raise ValueError("LLM_BASE_URL must be a plain http(s) URL without credentials/query.")
        if not agent._is_local_llm(base) and (url.scheme != "https" or not agent.env_flag("TRUSTED_LLM")):
            raise ValueError("Non-local LLM requires HTTPS and TRUSTED_LLM=true")
        name = os.getenv("LLM_MODEL") or defaults.llm_model
        key = os.getenv("LLM_API_KEY", "")
        return cls(
            deadline=min(50.0, max(1.0, float(os.getenv("RAG_LLM_DEADLINE", "45")))),
            llm_base_url=base, llm_model=name, llm_api_key=key,
            llm_json_schema=agent.env_flag("LLM_JSON_SCHEMA", "true"),
            llm_reasoning_effort=os.getenv("LLM_REASONING_EFFORT", ""),
            llm_mode=_mode(base, name, key),
        )


class ModelAPI:
    """Авторизация Bearer через один клиент. Доступ к OAuth провайдера не нужен."""

    def __init__(self, client, settings):
        self.client = client
        self.address = settings.llm_base_url + "/chat/completions"
        self.headers = _headers(settings.llm_api_key)
        self.settings = replace(settings, llm_api_key="")

    async def post(self, url, *, json, headers):
        if url != self.address:
            raise ValueError("unexpected model URL")
        # Два лимита токенов в одном запросе поддерживают не все серверы.
        payload = {k: v for k, v in json.items() if k != "max_completion_tokens"}
        return await self.client.post(url, json=payload, headers=self.headers)

    async def complete(self, question, evidence, quotes):
        return await agent.complete(self, self.settings, question, evidence, quotes)

