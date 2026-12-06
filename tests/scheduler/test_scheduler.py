from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from assistant.config import OwnerCfg, Settings
from assistant.contracts import ToolContext
from assistant.scheduler.scheduler import Scheduler
from assistant.tools.reminders import ReminderCancelTool, ReminderCreateTool, ReminderListTool
from tests.fakes import FakeExecutor, InMemorySessionStore, approve_yes


async def _dummy_emit(_event: object) -> None:
    return None


def _make_ctx() -> ToolContext:
    return ToolContext(
        user_id="owner",
        session_id="s_test",
        task_id="t_test",
        workspace=Path("."),
        executor=FakeExecutor(),
        approve=approve_yes,
        emit=_dummy_emit,
    )


class _FakeNotifier:
    def __init__(self) -> None:
        self.messages: list[tuple[str, str, str]] = []

    async def notify(self, user_id: str, text: str, source: str = "reminder") -> None:
        self.messages.append((user_id, text, source))


class _FakeQueue:
    def __init__(self) -> None:
        self.submitted: list[tuple[str, str, str, str]] = []

    async def submit(self, user_id: str, session_id: str, channel: Any, text: str) -> str:
        self.submitted.append((user_id, session_id, str(channel), text))
        return "t_sched"

    async def cancel(self, task_id: str) -> bool:
        return True


class _FakeConn:
    def __init__(self, jobs: list[dict[str, Any]]):
        self._jobs = jobs

    @asynccontextmanager
    async def transaction(self) -> Any:
        yield

    async def execute(self, query: str, *args: Any) -> str:
        q = " ".join(query.split())
        if q.startswith("INSERT INTO jobs"):
            job_id, user_id, payload, cron, tz_name, next_run_at = args
            self._jobs.append(
                {
                    "id": job_id,
                    "user_id": user_id,
                    "kind": "reminder",
                    "payload": payload,
                    "cron": cron,
                    "timezone": tz_name,
                    "next_run_at": next_run_at,
                    "last_run_at": None,
                    "status": "active",
                }
            )
            return "INSERT 0 1"

        if "SET next_run_at = $1, last_run_at = $2" in q:
            next_utc, last_utc, job_id = args
            for job in self._jobs:
                if job["id"] == job_id:
                    job["next_run_at"] = next_utc
                    job["last_run_at"] = last_utc
                    return "UPDATE 1"
            return "UPDATE 0"

        if "SET status = 'done', last_run_at = $1" in q:
            last_utc, job_id = args
            for job in self._jobs:
                if job["id"] == job_id:
                    job["status"] = "done"
                    job["last_run_at"] = last_utc
                    return "UPDATE 1"
            return "UPDATE 0"

        if "SET status = 'cancelled'" in q:
            job_id, user_id = args
            for job in self._jobs:
                if job["id"] == job_id and job["user_id"] == user_id and job["status"] == "active":
                    job["status"] = "cancelled"
                    return "UPDATE 1"
            return "UPDATE 0"

        return "OK"

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        q = " ".join(query.split())
        if "next_run_at <= $1" in q:
            now_utc = args[0]
            due = [dict(j) for j in self._jobs if j["status"] == "active" and j["next_run_at"] <= now_utc]
            due.sort(key=lambda x: x["next_run_at"])
            return due[:20]

        if "WHERE user_id = $1 AND status = 'active'" in q:
            user_id = args[0]
            res = [dict(j) for j in self._jobs if j["user_id"] == user_id and j["status"] == "active"]
            res.sort(key=lambda x: x["next_run_at"])
            return res

        return []


class _FakePool:
    def __init__(self) -> None:
        self.jobs: list[dict[str, Any]] = []

    @asynccontextmanager
    async def acquire(self) -> Any:
        yield _FakeConn(self.jobs)


async def test_reminder_tools_and_one_shot_scheduler() -> None:
    pool = _FakePool()
    settings = Settings(owner=OwnerCfg(timezone="Asia/Tomsk"))
    notifier = _FakeNotifier()
    queue = _FakeQueue()
    sessions = InMemorySessionStore()

    create_tool = ReminderCreateTool(pool, settings)
    list_tool = ReminderListTool(pool, settings)
    cancel_tool = ReminderCancelTool(pool)
    ctx = _make_ctx()

    bad = await create_tool.run({"text": "Тест"}, ctx)
    assert bad.ok is False

    res = await create_tool.run({"text": "Выпить воды", "in_minutes": 10}, ctx)
    assert res.ok is True
    assert "Напоминание j_" in res.content

    listed = await list_tool.run({}, ctx)
    assert "Выпить воды" in listed.content

    scheduler = Scheduler(pool, notifier, queue, sessions, settings)
    future_now = datetime.now(UTC) + timedelta(minutes=11)
    fired = await scheduler.tick(now_utc=future_now)
    assert fired == 1
    assert len(notifier.messages) == 1
    assert "Напоминание: Выпить воды" in notifier.messages[0][1]

    # Повторный прогон не должен сработать повторно
    assert await scheduler.tick(now_utc=future_now + timedelta(seconds=10)) == 0

    # Проверка отмены
    res2 = await create_tool.run({"text": "Позвонить", "in_minutes": 30}, ctx)
    job_id = res2.content.split()[1]
    canceled = await cancel_tool.run({"id": job_id}, ctx)
    assert canceled.ok is True


async def test_cron_scheduler_advances_next_run_and_marks_late() -> None:
    pool = _FakePool()
    settings = Settings(owner=OwnerCfg(timezone="Asia/Tomsk"))
    notifier = _FakeNotifier()
    queue = _FakeQueue()
    sessions = InMemorySessionStore()

    create_tool = ReminderCreateTool(pool, settings)
    await create_tool.run({"text": "Зарядка", "cron": "*/5 * * * *"}, _make_ctx())

    first_run = pool.jobs[0]["next_run_at"]
    scheduler = Scheduler(pool, notifier, queue, sessions, settings)

    # Имитируем запуск с опозданием на 3 минуты
    late_now = first_run + timedelta(minutes=3)
    fired = await scheduler.tick(now_utc=late_now)
    assert fired == 1
    assert "с опозданием" in notifier.messages[0][1]
    assert pool.jobs[0]["status"] == "active"
    assert pool.jobs[0]["next_run_at"] > late_now
