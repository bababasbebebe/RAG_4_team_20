"""HTTP-контракт и публикация интерфейса."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
import re
from threading import Lock
from time import monotonic
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
import httpx
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints
import uvicorn

from task2.search import Corpus, DATASET, PROFILE, ROOT, load_default_corpus, prepare_corpus
from task3.agent import Agent, ASK_TIMEOUT, AskResponse, Settings, WikiLookup, elapsed_ms
from task4.journal import RunLog
from ragkb.config import load_config


INDEX_TIMEOUT = 285


def request_id(request: Request) -> str:
    supplied = request.headers.get("X-Request-ID", "")
    if re.fullmatch(r"[a-zA-Z0-9._-]{1,80}", supplied):
        return supplied
    return uuid4().hex


class IndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    data_dir: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = None


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    index_ready: bool
    documents_indexed: int
    external_enabled: bool = False


class IndexResult(BaseModel):
    status: Literal["ok"] = "ok"
    documents_indexed: int
    chunks_indexed: int
    elapsed_sec: float


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)]
    mode: Literal["local_only", "local_plus_external"] = "local_only"
    top_k: Annotated[StrictInt, Field(gt=0)] = 5


def create_app(
    settings: Settings | None = None, transport: httpx.AsyncBaseTransport | None = None,
    journal: RunLog | None = None,
) -> FastAPI:
    journal = journal or RunLog()
    try:
        settings = settings or Settings.load()
        config = load_config(settings.role1_config)
    except Exception as error:
        journal.write("startup_error", status="error", error_message=str(error), latency_ms=elapsed_ms(journal.started))
        raise
    default_folder = settings.data_dir or config.dataset.documents_path
    writer = Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        started = monotonic()
        try:
            if (settings.role1_config == PROFILE and default_folder == DATASET / "documents"
                    and config.dataset.manifest_path == DATASET / "manifest.jsonl"):
                corpus = load_default_corpus(settings.search_mode)
            else:
                corpus = Corpus(mode=settings.search_mode)
            wiki = WikiLookup(settings.role1_config) if settings.external_enabled else None
        except Exception as error:
            journal.write("startup_error", status="error", error_message=str(error), latency_ms=elapsed_ms(journal.started))
            raise

        app.state.corpus = corpus
        try:
            async with httpx.AsyncClient(transport=transport, trust_env=False, timeout=ASK_TIMEOUT) as client:
                app.state.agent = Agent(settings, client, wiki)
                journal.write("ready", status="ok", latency_ms=elapsed_ms(journal.started),
                              corpus_load_ms=elapsed_ms(started), model=settings.llm_model,
                              search_mode=settings.search_mode,
                              data_dir=str(default_folder), documents_indexed=corpus.count(),
                              chunks_indexed=len(corpus.rows), external_enabled=settings.external_enabled)
                yield
        finally:
            if wiki:
                wiki.session.close()
            journal.write("stop", status="ok", uptime_ms=elapsed_ms(journal.started))

    app = FastAPI(title="Ответы по документам", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        response = await request_validation_exception_handler(request, error)
        ident = request_id(request)
        journal.write("invalid_request", id=ident, route=request.url.path, status="error",
                      http_status=response.status_code, error_message="invalid_request")
        response.headers["X-Request-ID"] = ident
        return response

    @app.get("/", response_class=FileResponse, include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).with_name("index.html"), media_type="text/html; charset=utf-8")

    @app.get("/health")
    def health(request: Request) -> Health:
        count = request.app.state.corpus.count()
        return Health(index_ready=count > 0, documents_indexed=count, external_enabled=settings.external_enabled)

    @app.post("/index", response_model=IndexResult)
    def rebuild(request: Request, body: IndexRequest | None = None) -> JSONResponse:
        started = monotonic()
        ident = request_id(request)
        folder = (ROOT / body.data_dir).resolve() if body and body.data_dir else default_folder
        if not writer.acquire(blocking=False):
            journal.write("index", id=ident, status="error", data_dir=str(folder), http_status=409,
                          latency_ms=elapsed_ms(started), error_message="index_busy")
            raise HTTPException(409, "index_busy", headers={"X-Request-ID": ident})
        try:
            prepared, report = prepare_corpus(settings.role1_config, folder, settings.search_mode)
            elapsed = monotonic() - started
            if elapsed >= INDEX_TIMEOUT:
                raise HTTPException(503, "index_timeout")
            request.app.state.corpus = prepared
            result = IndexResult(documents_indexed=prepared.count(), chunks_indexed=len(prepared.rows),
                                 elapsed_sec=round(elapsed, 4))
            journal.write("index", id=ident, data_dir=str(folder), http_status=200, latency_ms=elapsed_ms(started),
                          search_mode=settings.search_mode, **result.model_dump(), load_errors=report.get("load_errors", []))
            return JSONResponse(result.model_dump(), headers={"X-Request-ID": ident})
        except (OSError, ValueError, RuntimeError) as exc:
            journal.write("index", id=ident, status="error", data_dir=str(folder), http_status=400,
                          latency_ms=elapsed_ms(started), error_message=str(exc))
            raise HTTPException(400, str(exc), headers={"X-Request-ID": ident}) from exc
        except HTTPException as error:
            journal.write("index", id=ident, status="error", data_dir=str(folder), http_status=error.status_code,
                          latency_ms=elapsed_ms(started), error_message=error.detail)
            error.headers = {"X-Request-ID": ident}
            raise
        finally:
            writer.release()

    @app.post("/ask", response_model=AskResponse, responses={503: {"model": AskResponse}})
    async def ask(body: AskRequest, request: Request) -> JSONResponse:
        started = monotonic()
        ident = request_id(request)
        state = request.app.state
        result, diagnostics = await state.agent.ask(state.corpus, body.question, body.mode, body.top_k)
        http_status = 503 if result.status == "error" else 200
        payload = result.model_dump(exclude={"error_message"} if http_status == 200 else None)
        journal.write("ask", id=ident, question=body.question, mode=body.mode, top_k=body.top_k,
                      search_mode=settings.search_mode, latency_ms=elapsed_ms(started),
                      http_status=http_status, **diagnostics, **payload)
        return JSONResponse(payload, status_code=http_status, headers={"X-Request-ID": ident})

    return app


def main() -> None:
    uvicorn.run(create_app(), host="127.0.0.1", port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()
