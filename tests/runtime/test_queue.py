import asyncio
from unittest.mock import AsyncMock

import pytest

from assistant.contracts import LLMError
from assistant.runtime.approvals import PgApprovalService
from assistant.runtime.bus import InProcessEventBus
from assistant.runtime.queue import PgTaskQueue, Worker
from assistant.storage.sessions import PgSessionStore
from tests.fakes import FakeRunner


async def finished(pool, key):
    async with asyncio.timeout(5):
        while True:
            row = await pool.fetchrow("SELECT * FROM tasks WHERE id=$1", key)
            if row["finished_at"]:
                return row
            await asyncio.sleep(0.01)


async def test_parallel_limit_and_session_order(db_pool):
    queue = PgTaskQueue(db_pool)
    bus = InProcessEventBus()
    entered = asyncio.Queue()
    release = asyncio.Event()

    class Runner(FakeRunner):
        async def run_task(self, task, emit, approve, cancel):
            await entered.put(task.text)
            await release.wait()
            return await super().run_task(task, emit, approve, cancel)

    worker = Worker(queue, Runner(), bus, PgApprovalService(db_pool, bus))
    sessions = [await PgSessionStore(db_pool).create("u", "cli") for _ in range(5)]
    ids = [await queue.submit("u", sessions[i], "cli", str(n)) for n, i in enumerate([0, 0, 1, 2, 3, 4])]
    await worker.start()
    try:
        async with asyncio.timeout(5):
            assert {await entered.get() for _ in range(4)} == {"0", "2", "3", "4"}
            assert await db_pool.fetchval("SELECT count(*) FROM tasks WHERE status='running'") == 4
            release.set()
            for key in ids:
                row = await finished(db_pool, key)
                assert row["status"] == "done" and row["result"] and row["usage"]
    finally:
        release.set()
        await worker.stop()


async def test_cancel_and_recovery(db_pool):
    queue = PgTaskQueue(db_pool)
    bus = InProcessEventBus()
    sid = await PgSessionStore(db_pool).create("u", "cli")
    old, queued, active = [await queue.submit("u", sid, "cli", "test") for _ in range(3)]
    await db_pool.execute("UPDATE tasks SET status='running' WHERE id=$1", old)
    assert await queue.cancel(queued)
    assert (await finished(db_pool, queued))["status"] == "cancelled"
    worker = Worker(queue, FakeRunner(delay_s=30), bus, PgApprovalService(db_pool, bus))
    stream = bus.subscribe("u")
    await worker.start()
    try:
        async with asyncio.timeout(5):
            assert (await anext(stream)).task_id == active
            assert await queue.cancel(active)
            assert (await finished(db_pool, active))["status"] == "cancelled"
            assert not await queue.cancel(active)
            row = await finished(db_pool, old)
            assert row["status"] == "failed" and row["error"] == "прервано перезапуском сервера"
    finally:
        await stream.aclose()
        await worker.stop()


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (LLMError("Budget exceeded", status=429), "Превышен бюджет ключа LLM-шлюза"),
        (LLMError("offline", status=503), "Шлюз моделей недоступен"),
        (ValueError("private"), "Внутренняя ошибка, см. лог (trace_id "),
    ],
)
async def test_failure_event(db_pool, error, message):
    bus = InProcessEventBus()
    queue = PgTaskQueue(db_pool)
    runner = AsyncMock()
    runner.run_task.side_effect = error
    worker = Worker(queue, runner, bus, PgApprovalService(db_pool, bus))
    sid = await PgSessionStore(db_pool).create("u", "cli")
    stream = bus.subscribe("u")
    await worker.start()
    try:
        key = await queue.submit("u", sid, "cli", "test")
        async with asyncio.timeout(5):
            assert (await anext(stream)).type == "task_started"
            event = await anext(stream)
        row = await finished(db_pool, key)
        assert event.type == "error" and row["status"] == "failed"
        assert event.data["message"] == row["error"]
        assert row["error"].startswith(message) and "private" not in row["error"]
    finally:
        await stream.aclose()
        await worker.stop()


async def test_events_and_memory(db_pool):
    bus = InProcessEventBus()
    queue = PgTaskQueue(db_pool)
    memory = AsyncMock()
    worker = Worker(queue, FakeRunner(), bus, PgApprovalService(db_pool, bus), memory=memory)
    sid = await PgSessionStore(db_pool).create("u", "cli")
    stream = bus.subscribe("u")
    await worker.start()
    try:
        key = await queue.submit("u", sid, "cli", "test")
        async with asyncio.timeout(5):
            assert [(await anext(stream)).type for _ in range(3)] == ["task_started", "text_delta", "final"]
        assert await db_pool.fetchval("SELECT status FROM tasks WHERE id=$1", key) == "done"
    finally:
        await stream.aclose()
        await worker.stop()
    memory.extract_from_session.assert_awaited_once_with("u", sid)


async def test_worker_approval_from_another_channel(db_pool):
    class Runner(FakeRunner):
        async def run_task(self, task, emit, approve, cancel):
            assert await approve("Подтвердить", {"action": "test"})
            return await super().run_task(task, emit, approve, cancel)

    bus = InProcessEventBus()
    queue = PgTaskQueue(db_pool)
    approvals = PgApprovalService(db_pool, bus)
    worker = Worker(queue, Runner(), bus, approvals, approval_timeout_s=3)
    sid = await PgSessionStore(db_pool).create("u", "cli")
    key = await queue.submit("u", sid, "cli", "test")
    stream = bus.subscribe("u")
    await worker.start()
    try:
        async with asyncio.timeout(5):
            assert (await anext(stream)).type == "task_started"
            request = await anext(stream)
            assert request.type == "approval_request"
            assert (request.session_id, request.task_id) == (sid, key)
            assert await approvals.resolve(request.data["request_id"], True, "telegram")
            assert (await anext(stream)).type == "approval_resolved"
            assert (await finished(db_pool, key))["status"] == "done"
    finally:
        await stream.aclose()
        await worker.stop()
