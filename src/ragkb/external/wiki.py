# src/ragkb/external/wiki.py
"""Адаптер MediaWiki: запрос по предмету вопроса, релевантность, breaker, кэш."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, replace

import requests

from ragkb.config import ExternalConfig
from ragkb.external.base import ExternalPassage, ExternalStatus
from ragkb.external.query import asks_for_number, content_words, is_year, search_phrases
from ragkb.normalize import clean_text, split_sentences
from ragkb.tokenize import same_term, tokenize

logger = logging.getLogger(__name__)

USER_AGENT = "ragkb-student-project/1.0 (contact: organizer@example.org)"

# Границы словесной оценки уверенности: ниже первой — шум, выше второй — статья по теме.
CONFIDENCE_PARTIAL = 0.34
CONFIDENCE_STRONG = 0.67
# Год есть у сотен статей, поэтому совпадение по нему весит меньше обычного слова.
YEAR_WEIGHT = 0.25
# Статья по теме, но без нужного года или числа: половина уверенности, не ноль.
MISSING_FACT_FACTOR = 0.6
# Статья, которая заметно слабее лучшей, только засоряет выдачу.
RELATIVE_CUTOFF = 0.6
# Минимальный остаток бюджета: меньше него новая попытка уже не имеет смысла.
MIN_REMAINING_S = 0.2

_DIGIT_RE = re.compile(r"\d")
_YEAR_RE = re.compile(r"(?:19|20)\d{2}")


class _ClientError(requests.HTTPError):
    """Ошибка самого запроса (4xx или error в ответе API), а не недоступность источника."""


def confidence_label(value: float) -> str:
    """Словесная оценка уверенности, чтобы вызывающий код не зависел от чисел адаптера."""
    if value >= CONFIDENCE_STRONG:
        return "strong"
    if value >= CONFIDENCE_PARTIAL:
        return "partial"
    return "weak"


@dataclass(slots=True)
class _BreakerState:
    """Предохранитель: после N сбоев источник не трогают T секунд."""

    failures: int = 0
    opened_at: float | None = None

    def is_open(self, cooldown_s: float) -> bool:
        """Открыт ли предохранитель прямо сейчас."""
        if self.opened_at is None:
            return False
        if time.time() - self.opened_at >= cooldown_s:
            self.failures = 0
            self.opened_at = None
            return False
        return True

    def record_success(self) -> None:
        """Сбрасывает счётчик сбоев после удачного запроса."""
        self.failures = 0
        self.opened_at = None

    def record_failure(self, threshold: int) -> None:
        """Считает сбой и при достижении порога открывает предохранитель."""
        self.failures += 1
        if self.failures >= threshold and self.opened_at is None:
            self.opened_at = time.time()
            logger.warning("external source circuit breaker opened after %d failures", self.failures)


def _copy_status(status: ExternalStatus) -> ExternalStatus:
    """Независимая копия ответа: вызывающий код не испортит кэш, изменив свой объект."""
    return replace(status, passages=[replace(passage) for passage in status.passages])


class WikiSource:
    """Поиск и выдержки из статьи MediaWiki с кэшем и дедлайном."""

    name = "wiki"

    def __init__(self, cfg: ExternalConfig, session: requests.Session | None = None) -> None:
        self.cfg = cfg
        self.session = session or requests.Session()
        self.breaker = _BreakerState()
        self.article_base_url = f"{cfg.base_url.split('/w/')[0]}/wiki"
        # Сколько попыток заняла последняя неудача: это видно в статусе и на демо.
        self.attempts = 0
        self._cache: dict[tuple[str, int], tuple[float, ExternalStatus]] = {}

    def _cache_get(self, query: str, k: int) -> ExternalStatus | None:
        """Готовый ответ на тот же вопрос в пределах cache_ttl_s."""
        ttl = float(self.cfg.cache_ttl_s or 0)
        if ttl <= 0:
            return None
        entry = self._cache.get((query, k))
        if entry is None:
            return None
        stored_at, status = entry
        if time.monotonic() - stored_at > ttl:
            self._cache.pop((query, k), None)
            return None
        cached = _copy_status(status)
        cached.detail = f"cached: {status.detail}" if status.detail else "cached"
        cached.latency_ms, cached.attempts = 0, 0
        return cached

    def _cache_put(self, query: str, k: int, status: ExternalStatus) -> None:
        """Кэширует только удачный ответ: сбой и пустую выдачу нужно повторить."""
        if (status.status != "ok" or float(self.cfg.cache_ttl_s or 0) <= 0
                or self.cfg.cache_max_entries <= 0):
            return
        # Мусор в кэше не переживает перезапуск: держим не больше cache_max_entries записей.
        if len(self._cache) >= self.cfg.cache_max_entries:
            oldest = min(self._cache, key=lambda key: self._cache[key][0])
            self._cache.pop(oldest, None)
        self._cache[(query, k)] = (time.monotonic(), _copy_status(status))

    def _pause(self, attempt: int, deadline: float | None) -> bool:
        """Пауза перед повтором; False, если бюджет уже не позволяет ждать."""
        pause = min(0.5 * (attempt + 1), 1.0)
        if deadline is not None and time.monotonic() + pause >= deadline:
            return False
        time.sleep(pause)
        return True

    def _get(self, params: dict, deadline: float | None = None) -> dict:
        """GET с повторами; deadline ограничивает весь поход, а не одну попытку."""
        last_error: Exception | None = None
        for attempt in range(self.cfg.retries + 1):
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= MIN_REMAINING_S:
                break
            attempt_timeout = self.cfg.timeout_s if remaining is None else min(self.cfg.timeout_s, remaining)
            try:
                response = self.session.get(
                    self.cfg.base_url,
                    params=params,
                    headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                    timeout=attempt_timeout,
                )
            except requests.RequestException as exc:
                last_error = exc
                self.attempts = attempt + 1
                logger.debug("wiki request failed (attempt %d): %s", attempt + 1, exc)
                if not self._pause(attempt, deadline):
                    break
                continue
            if response.status_code == 429 or response.status_code >= 500:
                last_error = requests.HTTPError(f"HTTP {response.status_code}")
                self.attempts = attempt + 1
                logger.debug("wiki returned %d (attempt %d)", response.status_code, attempt + 1)
                # Пауза после 5xx тоже упирается в общий дедлайн, иначе лимит 5 с не держится.
                if not self._pause(attempt, deadline):
                    break
                continue
            if response.status_code >= 400:
                raise _ClientError(f"HTTP {response.status_code}: {response.text[:200]}")
            self.attempts = attempt + 1
            payload = response.json()
            # MediaWiki сообщает об ошибке кодом 200 и полем error: это не «пустая выдача».
            if isinstance(payload, dict) and payload.get("error"):
                raise _ClientError(f"MediaWiki error: {payload['error']}"[:300])
            return payload
        # Таймаут и исчерпанный бюджет - отдельный статус контракта, а не «недоступен».
        if last_error is None or isinstance(last_error, requests.Timeout):
            raise requests.Timeout(str(last_error) if last_error else "deadline exceeded")
        raise requests.RequestException(str(last_error))

    def search(self, query: str, k: int = 2) -> ExternalStatus:
        """Ищет статью по предмету вопроса и возвращает статус вместо исключения."""
        if not self.cfg.enabled:
            return ExternalStatus(status="disabled", provider=self.name)
        if not (query or "").strip():
            return ExternalStatus(status="empty", provider=self.name, detail="empty query")
        # В сеть не ходили: кэш проверяется до предохранителя, иначе готовый ответ пропадёт.
        cached = self._cache_get(query, k)
        if cached is not None:
            return cached
        if self.breaker.is_open(self.cfg.breaker_cooldown_s):
            return ExternalStatus(status="unavailable", provider=self.name, detail="circuit breaker open")

        started = time.perf_counter()
        deadline = time.monotonic() + max(0.5, float(self.cfg.timeout_s))
        self.attempts = 0
        phrases = search_phrases(query)
        query_used = phrases[0] if phrases else query.strip()
        try:
            titles, query_used = self._collect_titles(phrases, k, deadline)
            if not titles:
                self.breaker.record_success()
                return ExternalStatus(status="empty", provider=self.name, detail="no search hits",
                                      latency_ms=int((time.perf_counter() - started) * 1000),
                                      attempts=max(1, self.attempts), query_used=query_used,
                                      confidence_label="weak")
            payload = self._get({
                "action": "query", "prop": "extracts", "explaintext": "1",
                "exsectionformat": "plain", "exintro": "0", "titles": "|".join(titles),
                "format": "json", "utf8": "1",
            }, deadline=deadline)
            result = self._passages(payload, query, k, started, query_used)
            self.breaker.record_success()
            self._cache_put(query, k, result)
            return result
        except Exception as exc:
            # Ошибка самого запроса не говорит о том, что источник лежит.
            if not isinstance(exc, _ClientError):
                self.breaker.record_failure(self.cfg.breaker_failures)
            status_name = "timeout" if isinstance(exc, requests.Timeout) else "unavailable"
            logger.warning("external source %s after %d attempts: %s",
                           status_name, max(1, self.attempts), str(exc).split(":")[0])
            return ExternalStatus(status=status_name, provider=self.name,
                                  detail=f"{type(exc).__name__}: {exc}"[:300],
                                  latency_ms=int((time.perf_counter() - started) * 1000),
                                  attempts=max(1, self.attempts), query_used=query_used,
                                  confidence_label="weak")

    def _passages(self, payload: dict, query: str, k: int, started: float,
                  query_used: str) -> ExternalStatus:
        """Отбирает статьи по релевантности и собирает итоговый статус."""
        wanted_years = set(_YEAR_RE.findall(query))
        need_number = asks_for_number(query)
        missing: list[str] = []
        passages: list[ExternalPassage] = []
        for page in ((payload.get("query") or {}).get("pages") or {}).values():
            title = page.get("title", "")
            extract = clean_text(page.get("extract") or "")
            if not extract:
                continue
            score = self.relevance(query, title, extract)
            # Статья по теме вопроса, но нужного факта в ней нет — это не шум и не ответ.
            if wanted_years and not wanted_years & set(_YEAR_RE.findall(title + " " + extract)):
                score *= MISSING_FACT_FACTOR
                missing.append(f"{title}: нет {', '.join(sorted(wanted_years))}")
            if need_number and not _DIGIT_RE.search(extract):
                score *= MISSING_FACT_FACTOR
                missing.append(f"{title}: нет числового ответа")
            # Ниже min_relevance в статье не нашлось ни одного слова вопроса.
            if score < float(self.cfg.min_relevance or 0.0):
                logger.info("external hit rejected as noise: %r (%.2f)", title, score)
                continue
            passages.append(ExternalPassage(
                source=self.name,
                title=title,
                text=self._shorten(extract, limit_chars=self.cfg.max_passage_chars),
                url=f"{self.article_base_url}/{requests.utils.quote(title.replace(' ', '_'))}",
                lang=self.cfg.language,
                score=score,
            ))
        passages.sort(key=lambda passage: (-passage.score, len(passage.title)))
        best = passages[0].score if passages else 0.0
        # Оставляем статьи, сопоставимые с лучшей: остальное — соседние по слову темы.
        passages = [passage for passage in passages if passage.score >= RELATIVE_CUTOFF * best]
        passages = passages[:max(1, min(k, self.cfg.max_results))]
        detail = f"{len(passages)} passages"
        if not passages:
            detail = "nothing above min_relevance among found articles"
        elif missing:
            detail = f"{detail}; ограничение: {'; '.join(missing[:2])}"
        return ExternalStatus(status="ok" if passages else "empty", provider=self.name, detail=detail,
                              latency_ms=int((time.perf_counter() - started) * 1000),
                              attempts=max(1, self.attempts), passages=passages, confidence=best,
                              confidence_label=confidence_label(best), query_used=query_used)

    def not_needed(self) -> ExternalStatus:
        """Ответ не понадобился: локальный контекст закрыл вопрос, наружу не ходили."""
        return ExternalStatus(status="not_needed", provider=self.name, detail="local context is enough")

    def _collect_titles(self, phrases: list[str], k: int,
                        deadline: float | None) -> tuple[list[str], str]:
        """Перебирает варианты запроса, пока заголовок не назовёт предмет полностью."""
        titles: list[str] = []
        for phrase in phrases:
            try:
                found = self._search_titles(phrase, k, deadline)
            except Exception as exc:  # noqa: BLE001 — уже найденные заголовки дороже уточнения
                if titles:
                    logger.info("external: phrase %r failed, keeping %d titles: %s",
                                phrase, len(titles), str(exc).split(":")[0])
                    break
                raise
            for title in found:
                if title not in titles:
                    titles.append(title)
            # Уточнять дальше нечего: заголовок первого кандидата содержит все слова запроса.
            if titles and self.relevance(phrase, titles[0], "") >= 1.0:
                return titles[:8], phrase
        return titles[:8], phrases[0] if phrases else ""

    def _search_titles(self, phrase: str, k: int, deadline: float | None = None) -> list[str]:
        """Заголовки выдачи по одному запросу."""
        payload = self._get({
            "action": "query", "list": "search", "srsearch": phrase,
            "srlimit": str(max(2, k)), "format": "json", "utf8": "1",
        }, deadline=deadline)
        return [hit["title"] for hit in (payload.get("query") or {}).get("search") or []
                if hit.get("title")]

    @classmethod
    def relevance(cls, query: str, title: str, extract: str) -> float:
        """Доля слов вопроса, названных в заголовке или первом абзаце статьи."""
        words = content_words(query)
        if not words:
            return 0.0
        title_stems = set(tokenize(title))
        lead_stems = set(tokenize(extract[:300]))
        total = 0.0
        score = 0.0
        for word in words:
            word_stems = set(tokenize(word))
            if not word_stems:
                continue
            weight = YEAR_WEIGHT if is_year(word) else 1.0
            total += weight
            # Сравнение по основе, а не по равенству: Snowball даёт «отпускн» против «отпуск».
            if any(same_term(stem, other) for stem in word_stems for other in title_stems):
                score += weight
            elif any(same_term(stem, other) for stem in word_stems for other in lead_stems):
                score += weight * 0.5
        return score / total if total else 0.0

    @staticmethod
    def _shorten(text: str, limit_chars: int = 1200) -> str:
        """Оставляет ведущие целые предложения в пределах limit_chars."""
        if len(text) <= limit_chars:
            return text
        buffer: list[str] = []
        total = 0
        for sentence in split_sentences(text):
            # Пробел между предложениями тоже занимает место в лимите.
            separator = 1 if buffer else 0
            if total + separator + len(sentence) > limit_chars:
                break
            buffer.append(sentence)
            total += separator + len(sentence)
        return " ".join(buffer) or text[:limit_chars]
