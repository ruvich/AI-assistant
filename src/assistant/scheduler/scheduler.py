from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from croniter import croniter

from assistant.config import Settings
from assistant.contracts import Notifier, SessionStore, TaskQueue
from assistant.observability.logging import get_logger

log = get_logger(__name__)

_LATE_THRESHOLD = timedelta(minutes=2)


def compute_next_cron_utc(cron_expr: str, tz_name: str, base_utc: datetime) -> datetime:
    tz = ZoneInfo(tz_name)
    local_base = base_utc.astimezone(tz)
    itr = croniter(cron_expr, local_base)
    next_local: datetime = itr.get_next(datetime)
    if next_local.tzinfo is None:
        next_local = next_local.replace(tzinfo=tz)
    return next_local.astimezone(UTC)


class Scheduler:
    def __init__(
        self,
        pool: Any,
        notifier: Notifier,
        queue: TaskQueue,
        sessions: SessionStore,
        settings: Settings,
        poll_interval_s: float = 5.0,
    ):
        self._pool = pool
        self._notifier = notifier
        self._queue = queue
        self._sessions = sessions
        self._settings = settings
        self._poll_interval_s = poll_interval_s
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._loop(), name="assistant-scheduler")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.tick()
            except Exception as exc:  # noqa: BLE001
                log.error("scheduler.tick_error", error=str(exc))

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._poll_interval_s)
            except TimeoutError:
                continue

    async def tick(self, now_utc: datetime | None = None) -> int:
        current = now_utc or datetime.now(UTC)
        fired_count = 0

        async with self._pool.acquire() as conn, conn.transaction():
            rows = await conn.fetch(
                """
                SELECT id, user_id, kind, payload, cron, timezone, next_run_at
                FROM jobs
                WHERE status = 'active' AND next_run_at <= $1
                ORDER BY next_run_at ASC
                FOR UPDATE SKIP LOCKED
                LIMIT 20
                """,
                current,
            )

            for row in rows:
                job_id = str(row["id"])
                user_id = str(row["user_id"])
                kind = str(row["kind"])
                payload: dict[str, Any] = dict(row["payload"] or {})
                cron_expr: str | None = row["cron"]
                tz_name = str(row["timezone"] or self._settings.owner.timezone)
                scheduled_utc: datetime = row["next_run_at"]
                if scheduled_utc.tzinfo is None:
                    scheduled_utc = scheduled_utc.replace(tzinfo=UTC)

                late_suffix = ""
                if (current - scheduled_utc) > _LATE_THRESHOLD:
                    local_sched = scheduled_utc.astimezone(ZoneInfo(tz_name))
                    late_suffix = f" (с опозданием, должно было быть в {local_sched:%H:%M})"

                if kind == "reminder":
                    text = str(payload.get("text", "")).strip()
                    await self._notifier.notify(
                        user_id,
                        f"Напоминание: {text}{late_suffix}",
                        source="reminder",
                    )
                elif kind == "agent_task":
                    prompt = str(payload.get("prompt", "")).strip()
                    session_id = payload.get("session_id")
                    if not session_id:
                        session_id = await self._sessions.create(
                            user_id=user_id,
                            channel="scheduler",
                            title=prompt[:60] or "Задание планировщика",
                        )
                    await self._queue.submit(
                        user_id=user_id,
                        session_id=str(session_id),
                        channel="scheduler",
                        text=f"{prompt}{late_suffix}",
                    )

                if cron_expr:
                    next_utc = compute_next_cron_utc(cron_expr, tz_name, current)
                    await conn.execute(
                        """
                        UPDATE jobs
                        SET next_run_at = $1, last_run_at = $2
                        WHERE id = $3
                        """,
                        next_utc,
                        current,
                        job_id,
                    )
                else:
                    await conn.execute(
                        """
                        UPDATE jobs
                        SET status = 'done', last_run_at = $1
                        WHERE id = $2
                        """,
                        current,
                        job_id,
                    )

                log.info("job.fired", job_id=job_id, kind=kind, user_id=user_id)
                fired_count += 1

        return fired_count
