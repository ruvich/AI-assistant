import asyncio
import signal
import sys
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from aiogram.exceptions import TelegramNetworkError, TelegramRetryAfter
from aiogram.methods import SendMessage
from rich.console import Console

from assistant.channels import cli, telegram_bot
from assistant.contracts import AgentEvent, LLMError
from assistant.runtime import queue
from assistant.runtime.approvals import PgApprovalService
from assistant.runtime.bus import InProcessEventBus
from assistant.sandbox.docker_executor import DockerExecutorError
from assistant.server.api import close_streams_on_signal, frames, health
from assistant.storage.sessions import PgSessionStore
from tests.fakes import FakeRunner


def worker_for(pool, runner):
    bus = InProcessEventBus()
    return queue.Worker(queue.PgTaskQueue(pool), runner, bus, PgApprovalService(pool, bus))


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (LLMError("private", 503), "Шлюз моделей недоступен"),
        (LLMError("private budget", 429), "бюджет"),
        (LLMError("Шлюз моделей недоступен: ReadTimeout", retryable=True), "время ожидания"),
        (TimeoutError("private"), "время ожидания"),
        (DockerExecutorError("private"), "песочницу"),
    ],
)
async def test_safe_errors(exc, expected, capsys):
    message = queue._error_message(exc, "trace")
    assert expected in message and "private" not in message
    event = AgentEvent(type="error", user_id="u", session_id="s", task_id="t", data={"message": message})
    async with httpx.AsyncClient() as client:
        chat = cli.Chat(client, Console(width=150))
        chat.session_id = "s"
        chat.handle(event)
        assert message in capsys.readouterr().out
    channel = SimpleNamespace(bot=AsyncMock(), owner=1, replies={})
    reply = telegram_bot._Reply(channel, "t")
    channel.replies["t"] = reply
    await telegram_bot.TelegramBot._event(channel, event)
    await asyncio.wait_for(reply.run(), 1)
    assert message in channel.bot.send_message.await_args.args[1]


async def test_stream_backoff(monkeypatch):
    delays = []

    async def pause(seconds):
        delays.append(seconds)
        if len(delays) == 6:
            raise asyncio.CancelledError

    def respond(request):
        if len(delays) == 5:
            return httpx.Response(
                200, text='data: {"type":"notification","user_id":"u","data":{"text":"ok"}}\n\n'
            )
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(cli.asyncio, "sleep", pause)
    async with httpx.AsyncClient(base_url="http://test/", transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(asyncio.CancelledError):
            await cli.Chat(client, Console()).listen()
    assert delays == [1, 2, 4, 8, 8, 1]


async def test_telegram_retry(monkeypatch):
    method = SendMessage(chat_id=1, text="test")
    send = AsyncMock(
        side_effect=[TelegramNetworkError(method, "offline"), TelegramRetryAfter(method, "wait", 13), True]
    )
    pause = AsyncMock()
    monkeypatch.setattr(telegram_bot.asyncio, "sleep", pause)
    settings = SimpleNamespace(owner=SimpleNamespace(user_id="u"), secret=lambda _: "1")
    channel = telegram_bot.TelegramBot(SimpleNamespace(settings=settings), "123:test")
    monkeypatch.setattr(channel.bot.session, "make_request", send)
    try:
        await channel.send("test")
    finally:
        await channel.close()
    assert [call.args[0] for call in pause.await_args_list] == [1, 13]


async def test_health_recovers(monkeypatch):
    app = SimpleNamespace(
        pool=AsyncMock(),
        settings=SimpleNamespace(
            app=SimpleNamespace(name="test"), llm=SimpleNamespace(base_url="http://test/v1/")
        ),
    )
    app.pool.fetchval.side_effect = [OSError(), 1, 1]
    monkeypatch.setattr(
        httpx.AsyncClient,
        "get",
        AsyncMock(side_effect=[httpx.Response(200), httpx.ConnectError("offline"), httpx.Response(200)]),
    )
    for expected in [(False, True), (True, False), (True, True)]:
        result = await health(SimpleNamespace(app=SimpleNamespace(version="1")), app)
        assert (result["db"], result["llm_gateway"]) == expected
        httpx.AsyncClient.get.assert_awaited_with("http://test/health/liveliness")


async def test_shutdown_closes_idle_stream(monkeypatch):
    calls = []

    def original(sig, frame):
        calls.append(sig)

    handlers = {signal.SIGTERM: original}
    monkeypatch.setattr(signal, "getsignal", handlers.get)
    monkeypatch.setattr(signal, "signal", handlers.__setitem__)
    app = SimpleNamespace(
        worker=SimpleNamespace(recovered=[]),
        bus=InProcessEventBus(),
        settings=SimpleNamespace(owner=SimpleNamespace(user_id="u")),
    )
    closing = asyncio.Event()
    with close_streams_on_signal(closing):
        stream = frames(app, closing)
        pending = asyncio.create_task(anext(stream, None))
        await asyncio.sleep(0)
        handlers[signal.SIGTERM](signal.SIGTERM, None)
        assert await asyncio.wait_for(pending, 1) is None
    assert calls == [signal.SIGTERM] and handlers[signal.SIGTERM] is original


async def test_four_sessions(db_pool):
    worker = worker_for(db_pool, FakeRunner(delay_s=0.03))
    sessions = [await PgSessionStore(db_pool).create("u", "cli") for _ in range(4)]
    keys = await asyncio.gather(
        *(worker.queue.submit("u", sid, "cli", str(i)) for sid in sessions for i in range(3))
    )
    stream = worker.bus.subscribe("u")
    seen = defaultdict(list)
    await worker.start()
    try:
        async with asyncio.timeout(10):
            for _ in range(36):
                event = await anext(stream)
                seen[event.task_id].append(event.type)
        assert seen == {key: ["task_started", "text_delta", "final"] for key in keys}
        assert (
            await db_pool.fetchval(
                "SELECT count(*) FROM tasks WHERE status='done' AND finished_at IS NOT NULL"
            )
            == 12
        )
    finally:
        await stream.aclose()
        await worker.stop()


@pytest.mark.parametrize(("delay", "expected"), [(0.05, "done"), (60, "cancelled")])
async def test_stop(db_pool, delay, expected):
    worker = worker_for(db_pool, FakeRunner(delay_s=delay))
    sid = await PgSessionStore(db_pool).create("u", "cli")
    key = await worker.queue.submit("u", sid, "cli", "first")
    await worker.queue.submit("u", sid, "cli", "second")
    stream = worker.bus.subscribe("u")
    await worker.start()
    try:
        assert (await asyncio.wait_for(anext(stream), 3)).task_id == key
    finally:
        await stream.aclose()
        start = asyncio.get_running_loop().time()
        await asyncio.wait_for(worker.stop(), 15)
        if expected == "cancelled":
            assert asyncio.get_running_loop().time() - start >= 9.9
    assert await db_pool.fetchval("SELECT status FROM tasks WHERE id=$1", key) == expected
    assert await db_pool.fetchval("SELECT count(*) FROM tasks WHERE status='queued'") == 1


async def test_restart_after_process_kill(db_pool):
    worker = worker_for(db_pool, FakeRunner())
    sid = await PgSessionStore(db_pool).create("u", "cli")
    key = await worker.queue.submit("u", sid, "cli", "private")
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        """
import asyncio
from assistant.config import get_settings
from assistant.storage.db import create_pool
from tests.runtime.test_resilience import worker_for, FakeRunner
async def run():
    pool=await create_pool(get_settings())
    worker=worker_for(pool,FakeRunner(delay_s=120))
    await worker.start()
    await asyncio.Event().wait()
asyncio.run(run())
""",
    )
    try:
        async with asyncio.timeout(20):
            while not await db_pool.fetchval("SELECT status='running' FROM tasks WHERE id=$1", key):
                assert child.returncode is None
                await asyncio.sleep(0.05)
    finally:
        if child.returncode is None:
            child.kill()
        await child.wait()
    stream = worker.bus.subscribe("u")
    live = asyncio.create_task(anext(stream))
    await asyncio.sleep(0)
    await worker.start()
    try:
        event = await asyncio.wait_for(live, 2)
        assert event.type == "notification" and event.task_id == key and "private" not in event.data["text"]
        assert await db_pool.fetchval("SELECT status FROM tasks WHERE id=$1", key) == "failed"
        bot = SimpleNamespace(notify=AsyncMock())
        await telegram_bot.TelegramBot._event(bot, event)
        bot.notify.assert_awaited_once_with("u", event.data["text"], "system")
        app = SimpleNamespace(
            worker=worker, bus=worker.bus, settings=SimpleNamespace(owner=SimpleNamespace(user_id="u"))
        )
        replay = frames(app, asyncio.Event())
        try:
            assert key in await asyncio.wait_for(anext(replay), 2)
        finally:
            await replay.aclose()
    finally:
        await stream.aclose()
        await worker.stop()
