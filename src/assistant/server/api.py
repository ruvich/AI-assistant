"""HTTP API единственного владельца и поток событий всех его сессий."""

import asyncio
import secrets
import signal
import threading
from collections.abc import AsyncIterator
from contextlib import ExitStack, aclosing, asynccontextmanager, contextmanager, suppress
from importlib.metadata import version
from typing import Annotated

import asyncpg
import httpx
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, StrictBool
from starlette.exceptions import HTTPException as HTTPError
from starlette.types import ASGIApp, Receive, Scope, Send

from assistant.app import App, build_app
from assistant.config import Settings, get_settings
from assistant.contracts import Channel, MemoryItem
from assistant.observability.logging import get_logger

PREFIX = "/api/v1"
PING_SECONDS = 15
router = APIRouter(prefix=PREFIX)
log = get_logger(__name__)


class ErrorDto(BaseModel):
    error: str
    message: str


class CreateSession(BaseModel):
    channel: Channel
    title: str | None = None


class SubmitTask(BaseModel):
    session_id: str
    text: str
    channel: Channel


class Decision(BaseModel):
    allowed: StrictBool


def failure(status: int, message: str) -> JSONResponse:
    codes = {
        400: "bad_request",
        401: "unauthorized",
        404: "not_found",
        405: "method_not_allowed",
        409: "conflict",
    }
    body = ErrorDto(error=codes.get(status, "internal_error"), message=message)
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
    return JSONResponse(body.model_dump(), status_code=status, headers=headers)


class BearerAuth:
    def __init__(self, app: ASGIApp, token: bytes):
        self.app = app
        self.token = token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] != PREFIX + "/health":
            auth = dict(scope["headers"]).get(b"authorization", b"")
            scheme, _, token = auth.partition(b" ")
            if scheme.lower() != b"bearer" or not secrets.compare_digest(token, self.token):
                await failure(401, "Unauthorized")(scope, receive, send)
                return
        await self.app(scope, receive, send)


async def services(request: Request) -> App:
    return request.app.state.services


Runtime = Annotated[App, Depends(services)]


@contextmanager
def close_streams_on_signal(closing: asyncio.Event):
    # Uvicorn ждёт окончания HTTP-ответов до выхода из lifespan.
    # Разбудим SSE и передадим сигнал штатному обработчику сервера.
    loop = asyncio.get_running_loop()
    with ExitStack() as restore:
        if threading.current_thread() is threading.main_thread():
            signals = [signal.SIGINT, signal.SIGTERM]
            if hasattr(signal, "SIGBREAK"):
                signals.append(signal.SIGBREAK)
            for sig in signals:
                previous = signal.getsignal(sig)
                if callable(previous):

                    def stop(signum, frame, handler=previous):
                        loop.call_soon_threadsafe(closing.set)
                        handler(signum, frame)

                    signal.signal(sig, stop)
                    restore.callback(signal.signal, sig, previous)
        yield


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(server: FastAPI):
        app = await build_app(settings)
        try:
            server.state.services = app
            await app.start()
            server.state.closing = asyncio.Event()
            with close_streams_on_signal(server.state.closing):
                yield
        finally:
            await app.aclose()

    server = FastAPI(
        title=settings.app.name,
        version=version("assistant"),
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    server.add_middleware(BearerAuth, token=settings.secret("ASSISTANT_API_TOKEN").encode())
    server.include_router(router)

    @server.exception_handler(HTTPError)
    async def http_error(request: Request, exc: HTTPError):
        return failure(exc.status_code, str(exc.detail))

    @server.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        return failure(400, "Некорректные параметры запроса")

    @server.exception_handler(Exception)
    async def internal(request: Request, exc: Exception):
        log.error("api.failed", error_type=type(exc).__name__)
        return failure(500, "Внутренняя ошибка сервера")

    return server


@router.get("/health")
async def health(request: Request, app: Runtime):
    try:
        async with asyncio.timeout(2):
            db = await app.pool.fetchval("SELECT 1") == 1
    except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError):
        db = False
    try:
        async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
            base = app.settings.llm.base_url.rstrip("/").removesuffix("/v1")
            response = await client.get(base + "/health/liveliness")
            gateway = response.is_success
    except httpx.HTTPError:
        gateway = False
    return {
        "ok": True,
        "app": app.settings.app.name,
        "version": request.app.version,
        "db": db,
        "llm_gateway": gateway,
    }


async def require_session(app: App, sid: str):
    session = await app.sessions.get(sid)
    if session is None or session.user_id != app.settings.owner.user_id:
        raise HTTPException(404, "Session not found")
    return session


@router.post("/sessions", status_code=201)
async def create_session(body: CreateSession, app: Runtime):
    sid = await app.sessions.create(app.settings.owner.user_id, body.channel, body.title)
    return await require_session(app, sid)


@router.get("/sessions")
async def sessions(app: Runtime, limit: Annotated[int, Query(ge=1)] = 20):
    return {"content": await app.sessions.list(app.settings.owner.user_id, limit)}


@router.get("/sessions/latest")
async def latest(app: Runtime):
    session = await app.sessions.latest(app.settings.owner.user_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    return session


@router.get("/sessions/{session_id}/messages")
async def messages(session_id: str, app: Runtime):
    await require_session(app, session_id)
    return {"content": await app.sessions.load_history(session_id)}


@router.get("/sessions/{session_id}/context")
async def context(session_id: str, app: Runtime):
    await require_session(app, session_id)
    return await app.agent.context_breakdown(session_id)


@router.post("/sessions/{session_id}/compact")
async def compact(session_id: str, app: Runtime):
    await require_session(app, session_id)
    if await app.pool.fetchval(
        "SELECT EXISTS(SELECT 1 FROM tasks WHERE session_id=$1 AND status='running')", session_id
    ):
        raise HTTPException(409, "Session is busy")
    return await app.agent.compact(session_id)


@router.post("/tasks", status_code=202)
async def submit(body: SubmitTask, app: Runtime):
    if not body.text.strip() or len(body.text) > 20000:
        raise HTTPException(400, "Текст должен содержать от 1 до 20 000 символов")
    await require_session(app, body.session_id)
    key = await app.queue.submit(app.settings.owner.user_id, body.session_id, body.channel, body.text)
    return {"task_id": key, "status": "queued"}


@router.get("/tasks/{task_id}")
async def task(task_id: str, app: Runtime):
    row = await app.pool.fetchrow(
        """SELECT id,session_id,channel,text,status,result,error,usage,created_at,started_at,finished_at
           FROM tasks WHERE id=$1 AND user_id=$2""",
        task_id,
        app.settings.owner.user_id,
    )
    if row is None:
        raise HTTPException(404, "Task not found")
    return dict(row)


@router.post("/tasks/{task_id}/cancel")
async def cancel(task_id: str, app: Runtime):
    await task(task_id, app)
    if not await app.queue.cancel(task_id):
        raise HTTPException(409, "Task already finished")
    return {"cancelled": True}


async def frames(app: App, closing: asyncio.Event) -> AsyncIterator[str]:
    # Один anext переживает несколько ping. Отмена на каждом таймауте закрыла бы подписку.
    stream = app.bus.subscribe(app.settings.owner.user_id)
    pending = asyncio.ensure_future(anext(stream))
    shutdown = asyncio.create_task(closing.wait())
    try:
        # CLI подключается только после старта воркера и пропускает уведомления о перезапуске.
        for event in app.worker.recovered:
            if event.user_id == app.settings.owner.user_id:
                yield f"event: {event.type}\ndata: {event.model_dump_json()}\n\n"
        while True:
            done, _ = await asyncio.wait(
                [pending, shutdown], timeout=PING_SECONDS, return_when=asyncio.FIRST_COMPLETED
            )
            if shutdown in done:
                return
            if not done:
                yield ": ping\n\n"
                continue
            try:
                event = pending.result()
            except StopAsyncIteration:
                return
            pending = asyncio.ensure_future(anext(stream))
            yield f"event: {event.type}\ndata: {event.model_dump_json()}\n\n"
    finally:
        shutdown.cancel()
        pending.cancel()
        await asyncio.gather(shutdown, return_exceptions=True)
        with suppress(asyncio.CancelledError, StopAsyncIteration):
            await pending
        await stream.aclose()


class EventStream(StreamingResponse):
    async def stream_response(self, send: Send) -> None:
        # При разрыве во время send генератор может остаться на yield.
        async with aclosing(self.body_iterator):
            await super().stream_response(send)


@router.get("/events")
async def events(request: Request, app: Runtime):
    return EventStream(
        frames(app, request.app.state.closing),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/approvals/{request_id}")
async def approve(request_id: str, body: Decision, app: Runtime):
    if not await app.pool.fetchval(
        "SELECT 1 FROM approvals WHERE id=$1 AND user_id=$2", request_id, app.settings.owner.user_id
    ):
        raise HTTPException(404, "Approval not found")
    if not await app.approvals.resolve(request_id, body.allowed, "cli"):
        raise HTTPException(409, "Approval already resolved")
    return {"ok": True}


@router.get("/memories")
async def memories(app: Runtime, q: str = "", k: Annotated[int, Query(ge=1)] = 5):
    owner = app.settings.owner.user_id
    if q and app.memory is not None:
        return {"content": await app.memory.recall(owner, q, k)}
    if q:
        # До SRV-07 доступен полнотекстовый поиск по индексу из 001_init.
        rows = await app.pool.fetch(
            """SELECT id,text,tags,created_at,ts_rank(to_tsvector('russian',text),query) AS score
               FROM memories, plainto_tsquery('russian',$2) AS query
               WHERE user_id=$1 AND to_tsvector('russian',text) @@ query
               ORDER BY score DESC,created_at DESC LIMIT $3""",
            owner,
            q,
            k,
        )
    else:
        rows = await app.pool.fetch(
            "SELECT id,text,tags,created_at FROM memories WHERE user_id=$1 ORDER BY created_at DESC,id DESC LIMIT 20",
            owner,
        )
    return {"content": [MemoryItem(**row) for row in rows]}


@router.delete("/memories/{id}", status_code=204)
async def forget(id: int, app: Runtime):
    owner = app.settings.owner.user_id
    if app.memory is not None:
        deleted = await app.memory.forget(owner, id)
    else:
        deleted = await app.pool.fetchval(
            "DELETE FROM memories WHERE id=$1 AND user_id=$2 RETURNING true", id, owner
        )
    if not deleted:
        raise HTTPException(404, "Memory not found")
    return Response(status_code=204)


@router.get("/jobs")
async def jobs(app: Runtime):
    rows = await app.pool.fetch(
        """SELECT id,kind,payload,cron,timezone,next_run_at,status FROM jobs
           WHERE user_id=$1 AND status='active' ORDER BY next_run_at,id""",
        app.settings.owner.user_id,
    )
    return {"content": [dict(row) for row in rows]}
