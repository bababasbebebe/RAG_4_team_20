"""Координация поиска, отбора источников и проверки модели в одном снимке."""
import asyncio
import logging
import re

import httpx
from pydantic import ValidationError

from task2.confidence import local_signal
from task3 import agent as upstream, guards as _guards, select as _select
from task3.agent import (
    AskResponse, ASK_TIMEOUT, InvalidModelOutput, ModelUnavailable,
    REFUSAL, UnsupportedClaim, VALUE_QUESTION, build_evidence, known_condition,
    measure, verify_quotes, _SELF_ACTION_Q, _THIRD_PARTY, _NUMERIC_Q,
    _question_terms, _split_any_sentences, _sentence_score, _is_noise_line, _has_number_unit,
)
from task3.constraints import check_statement
from task4.generation import ModelAPI, ModelSettings
from task4.passages import conflicting_durations, specific_passages, render, with_external
from task4.search import Corpus, Retrieved, Source

LOG = logging.getLogger(__name__)


def public_query(question):
    """Только публичные ключи из вопроса. Почтовые адреса и ссылки пропускаем."""
    query = re.sub(r"(?:https?://|www\.)\S+|\S+@\S+", " ", question, flags=re.I)
    return upstream.public_query(query)


def checked_answer(content, evidence, question):
    """Сохраняем проверки автора, включая привязку к источнику, и сверяем условия."""
    try:
        answer = upstream.MODEL_ANSWER.validate_json(content)
    except ValidationError as error:
        raise InvalidModelOutput() from error
    for claim in answer.claims:
        if any(key not in evidence for key in claim.evidence_ids):
            raise InvalidModelOutput()
        if not any(check_statement(claim.text, evidence[key].excerpt).ok
                   and _guards.attribution_ok(claim.text, evidence[key].excerpt)
                   for key in claim.evidence_ids):
            raise UnsupportedClaim()
    return upstream.verify_answer(content, evidence, question)


def extractive_fallback(corpus: Corpus, question: str, evidence: dict[str, Retrieved],
                        quotes: bool, local: list[Retrieved], external: list[Retrieved],
                        candidates: list[Retrieved]) -> tuple[str, list[Source]]:
    """Детерминированный ответ без вызова модели.

    Для вопросов о собственном действии ("как уволиться") предложения
    оцениваются баллами: приоритет у фраз о собственной инициативе работника
    с явным сроком; перечни и фразы про третью сторону отбрасываются.
    """
    if not evidence:
        return "", []

    items = sorted(
        (x for x in evidence.values() if x.source_type == "local"),
        key=lambda item: (getattr(item, "rank", 0) or 0, str(getattr(item, "doc_id", ""))),
    )

    docs: list[tuple[str, Retrieved]] = []
    seen_docs: set[str] = set()
    for item in items:
        if item.doc_id in seen_docs:
            continue
        seen_docs.add(item.doc_id)
        docs.append((item.doc_id, item))
    docs = docs[:3]

    picked: list[tuple[str, Retrieved]] = []
    self_action = bool(_SELF_ACTION_Q.search(question or ""))
    terms = _question_terms(question)

    if self_action:
        best = None
        for doc_index, (_, doc_item) in enumerate(docs):
            for entry in corpus.document(doc_item):
                for sentence in _split_any_sentences(entry.excerpt):
                    score = _sentence_score(sentence, terms)
                    if score < 4:
                        continue
                    key = (-score, doc_index, len(sentence))
                    if best is None or key < best[0]:
                        best = (key, sentence, entry)
        if best is not None:
            picked.append((best[1], best[2]))

    if not picked and quotes and evidence:
        # evidence уже отобран quote_evidence — не переотбираем, только чистим.

        _numeric_prefer = bool(_NUMERIC_Q.search(question or ""))
        _candidates: list[tuple[int, int, str, Retrieved]] = []
        for item in items:
            for sentence in _split_any_sentences(item.excerpt):
                text = _guards.clean_text(sentence)
                if not text or len(text) < 40:
                    continue
                if _is_noise_line(text):
                    continue
                has_value = 1 if (_numeric_prefer and _has_number_unit(text)) else 0
                _candidates.append((has_value, len(text), sentence, item))
        if _numeric_prefer:
            _candidates.sort(key=lambda entry: (-entry[0], entry[1]))
        for has_value, _, text, item in _candidates:
            if _numeric_prefer and has_value == 0 and picked:
                continue
            picked.append((text, item))
            if len(picked) >= 3:
                break

    if not picked:
        hits = [
            {
                "doc_id": item.doc_id,
                "text": item.excerpt,
                "rank": getattr(item, "rank", 0) or 0,
                "score": getattr(item, "score", 0.0) or 0.0,
            }
            for item in items
        ]
        result = _select.select_answer(question, hits, max_sentences=2)
        if result.ok:
            for sentence in result.sentences:
                item = next((i for i in items if i.doc_id == sentence.doc_id
                             and i.rank == sentence.hit_rank and sentence.text in i.excerpt), None)
                if item is None:
                    continue
                text = _guards.clean_text(sentence.text)
                if not text:
                    continue
                # select уже применил свои фильтры: не отбрасываем повторно
                if self_action and _THIRD_PARTY.search(text):
                    continue
                if self_action and question and _guards.actor_inversion(question, text):
                    continue
                if _is_noise_line(text):
                    continue
                picked.append((sentence.text, item))

    extra = specific_passages(question, corpus, local, evidence, picked, candidates)
    if extra:
        picked = extra
    if external:
        picked = with_external(question, picked, candidates, external)
    return render(picked)


class Agent:
    def __init__(self, settings: ModelSettings, client: httpx.AsyncClient, wiki) -> None:
        self.settings = settings
        self.model = ModelAPI(client, settings)
        self.wiki = wiki
        self.generation_slot = asyncio.Lock()

    async def ask(self, corpus: Corpus, question: str, mode: str, top_k: int) -> tuple[AskResponse, dict]:
        phases = {}
        tokens = {}
        rejected_claims = 0
        quotes = bool(VALUE_QUESTION.search(question))
        refusal_reason = None
        local, external = [], []
        evidence: dict = {}
        result = AskResponse(status="insufficient_evidence", answer=REFUSAL,
                            llm_mode=self.settings.llm_mode)

        async def extract():
            return await asyncio.to_thread(extractive_fallback, corpus, question, evidence, quotes,
                                           local, external, result.retrieved)

        async def run() -> None:
            nonlocal rejected_claims, refusal_reason, evidence, local, external
            with measure(phases, "search"):
                local, weights, result.retrieved = await asyncio.to_thread(corpus.candidates, question, top_k)
            conflict = conflicting_durations(question, local[:5])
            if conflict is not None:
                text, sources = conflict
                if sources:
                    result.status, result.answer, result.sources = "answered", text, sources
                else:
                    refusal_reason = "conflicting_durations"
                return
            external = []
            if self.wiki and mode == "local_plus_external":
                with measure(phases, "external"):
                    result.external_source.status, external = await self.wiki.search(question)
            if not external and not await asyncio.to_thread(known_condition, corpus, question):
                refusal_reason = "condition_not_found"
                return
            if not external:
                # На коротких вопросах доля совпадений нестабильна. Для длинных
                # используем калибровку участника 2 на первичных результатах.
                signal = await asyncio.to_thread(local_signal, corpus, question, local[:5])
                if signal.terms >= 3 and signal.weak():
                    refusal_reason = "low_local_coverage"
                    return
                term = public_query(question)
                if term and re.match(r"что (такое|означает)\b", question, re.I):
                    definition = re.compile(rf"\b{re.escape(term)}\b\s*(?:[—–(-]|это\b)", re.I)
                    if not any(definition.search(hit.excerpt) for hit in local[:5]):
                        refusal_reason = "no_definition"
                        return
            with measure(phases, "context"):
                evidence = await asyncio.to_thread(build_evidence, corpus, question,
                                                   local, external, weights, quotes)
            if not evidence:
                return
            if self.settings.llm_mode != "llm":
                with measure(phases, "extractive"):
                    answer, sources = await extract()
                if answer:
                    result.status, result.answer, result.sources = "answered", answer, sources
                else:
                    result.status, result.answer = "insufficient_evidence", REFUSAL
                refusal_reason = None if answer else "no_supported_sentence"
                return
            with measure(phases, "queue"):
                await self.generation_slot.acquire()
            try:
                with measure(phases, "generation"):
                    content, usage = await asyncio.wait_for(
                        self.model.complete(question, evidence, quotes),
                        timeout=self.settings.deadline,
                    )
                    tokens.update(usage)
            finally:
                self.generation_slot.release()
            try:
                with measure(phases, "verification"):
                    if quotes:
                        result.status, result.answer, result.sources, rejected_claims = verify_quotes(
                            content, evidence)
                    else:
                        result.status, result.answer, result.sources, rejected_claims = checked_answer(
                            content, evidence, question)
            except UnsupportedClaim:
                refusal_reason = "claims_not_supported_extractive"
            if result.status == "insufficient_evidence" and evidence:

                fb_answer, fb_sources = await extract()
                if fb_answer:
                    result.status = "answered"
                    result.answer = fb_answer
                    result.sources = fb_sources
                    if refusal_reason is None:
                        refusal_reason = "model_declined_extractive"

        code = None
        if not corpus.rows:
            code = "index_not_ready"
        else:
            try:
                await asyncio.wait_for(run(), timeout=ASK_TIMEOUT)
            except TimeoutError:
                code = "timeout"
            except ModelUnavailable:
                code = "llm_unavailable"
            except InvalidModelOutput:
                code = "invalid_llm_output"
            except Exception:
                LOG.exception("Ошибка обработки вопроса")
                code = "internal_error"
        if code:
            result.status, result.answer, result.error_message = "error", "", code
            result.sources = []
        result.external_source.used = any(s.source_type == "external" for s in result.sources)
        method = "quote" if quotes else "generation"
        if self.settings.llm_mode == "extractive":
            method = "extractive"
        elif refusal_reason and "extractive" in refusal_reason:
            method = "extractive_fallback"
        return result, {
            "timings_ms": phases, "model_tokens": tokens, "rejected_claims": rejected_claims,
            "answer_method": method, "refusal_reason": refusal_reason,
        }

