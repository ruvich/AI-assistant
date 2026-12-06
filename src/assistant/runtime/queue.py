"""Очередь PostgreSQL и один диспетчер задач на процесс ассистента."""

import asyncio
from typing import Any
from uuid import uuid4

import asyncpg
import httpx

from assistant.config import get_settings
from assistant.contracts import (
    AgentEvent,
    AgentRunner,
    ApprovalService,
    Channel,
    EventBus,
    LLMError,
    LongTermMemory,
    Task,
    TaskCancelled,
    new_id,
)
from assistant.observability.logging import get_logger
from assistant.observability.tracing import current_trace_id, span
from assistant.sandbox.docker_executor import DockerExecutorError

log = get_logger(__name__)
SHUTDOWN_SECONDS = 10


class PgTaskQueue:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self.pool = pool
        self.wakeup = asyncio.Event()
        self.running: dict[str, asyncio.Event] = {}
        # Отмена должна увидеть либо queued в БД, либо уже зарегистрированный Event.
        self._lock = asyncio.Lock()

    async def submit(self, user_id: str, session_id: str, channel: Channel, text: str) -> str:
        key = new_id("t")
        await self.pool.execute(
            "INSERT INTO tasks (id,user_id,session_id,channel,text) VALUES ($1,$2,$3,$4,$5)",
            key,
            user_id,
            session_id,
            channel,
            text,
        )
        self.wakeup.set()
        return key

    async def cancel(self, task_id: str) -> bool:
        async with self._lock:
            cancel = self.running.get(task_id)
            if cancel is not None:
                cancel.set()
                return True
            return (
                await self.pool.fetchval(
                    """UPDATE tasks SET status='cancelled',finished_at=now()
                   WHERE id=$1 AND status='queued' RETURNING true""",
                    task_id,
                )
                is True
            )

    async def claim(self, busy: list[str]) -> Task | None:
        async with self._lock:
            row = await self.pool.fetchrow(
                """UPDATE tasks SET status='running',started_at=now() WHERE id=(
                       SELECT id FROM tasks WHERE status='queued' AND session_id <> ALL($1::text[])
                       ORDER BY created_at,id FOR UPDATE SKIP LOCKED LIMIT 1
                   ) RETURNING *""",
                busy,
            )
            if row is None:
                return None
            task = Task(**row)
            self.running[task.id] = asyncio.Event()
            return task


def _error_message(exc: Exception, trace_id: str) -> str:
    if isinstance(exc, DockerExecutorError):
        return "Не удалось запустить песочницу. Проверьте Docker и образ песочницы."
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return "Истекло время ожидания. Повторите запрос."
    if isinstance(exc, LLMError):
        message = str(exc).lower()
        if "budget" in message or "бюджет" in message or exc.status == 402:
            return "Превышен бюджет ключа LLM-шлюза"
        if exc.status in (408, 504) or "timeout" in message or "timed out" in message:
            return "Истекло время ожидания ответа шлюза моделей. Повторите запрос."
        if exc.retryable or exc.status in (502, 503) or "недоступен" in message or "обрыв ответа" in message:
            return "Шлюз моделей недоступен"
    return f"Внутренняя ошибка, см. лог (trace_id {trace_id})"


class Worker:
    def __init__(
        self,
        queue: PgTaskQueue,
        runner: AgentRunner,
        bus: EventBus,
        approvals: ApprovalService,
        memory: LongTermMemory | None = None,
        approval_timeout_s: int | None = None,
    ) -> None:
        self.queue = queue
        self.runner = runner
        self.bus = bus
        self.approvals = approvals
        self.memory = memory
        self.timeout = (
            get_settings().agent.approval_timeout_s if approval_timeout_s is None else approval_timeout_s
        )
        self.recovered: list[AgentEvent] = []
        self._active: dict[str, tuple[str, asyncio.Task[None]]] = {}
        self._background: set[asyncio.Task[None]] = set()
        self._dispatcher: asyncio.Task[None] | None = None
        self._stopping = False

    async def start(self) -> None:
        if self._dispatcher is not None:
            return
        rows = await self.queue.pool.fetch(
            """UPDATE tasks SET status='failed',error='прервано перезапуском сервера',finished_at=now()
               WHERE status='running' RETURNING id AS task_id,user_id,session_id"""
        )
        self.recovered.clear()
        for row in rows:
            text = f"Задача {row['task_id']} прервана перезапуском сервера. Повторите запрос."
            event = AgentEvent(type="notification", **row, data={"source": "system", "text": text})
            self.recovered.append(event)
            await self.bus.publish(event)
        self._stopping = False
        self._dispatcher = asyncio.create_task(self._dispatch())

    async def stop(self) -> None:
        if self._dispatcher is None:
            return
        self._stopping = True
        self.queue.wakeup.set()
        await self._dispatcher
        loop = asyncio.get_running_loop()
        deadline = loop.time() + SHUTDOWN_SECONDS
        active = [job for _, job in self._active.values()]
        if active:
            await asyncio.wait(active, timeout=SHUTDOWN_SECONDS)
            for key, job in self._active.values():
                # Не прерываем запись уже полученного результата в БД.
                if cancel := self.queue.running.get(key):
                    cancel.set()
                    job.cancel()
            await asyncio.gather(*active)
        # Завершившиеся задачи могли запустить извлечение памяти.
        if self._background:
            _, pending = await asyncio.wait(self._background, timeout=max(0, deadline - loop.time()))
            for job in pending:
                job.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        self._dispatcher = None

    async def _dispatch(self) -> None:
        while not self._stopping:
            self.queue.wakeup.clear()
            while not self._stopping and len(self._active) < 4:
                try:
                    task = await self.queue.claim(list(self._active))
                except (asyncpg.PostgresError, OSError) as exc:
                    log.error("queue.claim_failed", error_type=type(exc).__name__)
                    break
                if task is None:
                    break
                self._active[task.session_id] = task.id, asyncio.create_task(self._run(task))
            if not self._stopping:
                # Повторяем выборку и для строк, пропущенных из-за SKIP LOCKED.
                try:
                    await asyncio.wait_for(self.queue.wakeup.wait(), 1)
                except TimeoutError:
                    pass

    async def _run(self, task: Task) -> None:
        try:
            async with span(
                "worker.run", kind="CHAIN", attrs={"task_id": task.id, "session_id": task.session_id}
            ):
                await self._execute(task)
        except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError) as exc:
            log.error("queue.worker_failed", task_id=task.id, error_type=type(exc).__name__)
        finally:
            self.queue.running.pop(task.id, None)
            self._active.pop(task.session_id, None)
            self.queue.wakeup.set()

    async def _execute(self, task: Task) -> None:
        cancel = self.queue.running[task.id]
        ids = {"user_id": task.user_id, "session_id": task.session_id, "task_id": task.id}
        final = None

        async def approve(summary: str, details: dict[str, Any]) -> bool:
            return await self.approvals.request(
                task.user_id, task.id, summary, details, timeout_s=self.timeout
            )

        async def emit(event: AgentEvent) -> None:
            nonlocal final
            # FakeRunner также присылает task_started. За начало отвечает только воркер.
            # Получатель final уже должен видеть сохранённый результат.
            if event.type == "final":
                final = event
            elif event.type != "task_started":
                await self.bus.publish(event)

        result = error = usage = None
        try:
            await self.bus.publish(
                AgentEvent(type="task_started", **ids, data={"text": task.text, "channel": task.channel})
            )
            answer = await self.runner.run_task(task, emit=emit, approve=approve, cancel=cancel)
            if cancel.is_set():
                raise TaskCancelled(task.id)
            status = "done"
            result = answer.text
            usage = answer.usage.model_dump()
        except (TaskCancelled, asyncio.CancelledError):
            status = "cancelled"
        except Exception as exc:  # noqa: BLE001 — любой сбой агента завершает только эту задачу
            status = "failed"
            trace_id = current_trace_id()
            if trace_id == "-":
                trace_id = uuid4().hex
            error = _error_message(exc, trace_id)
            log.error("queue.task_failed", task_id=task.id, trace_id=trace_id, error_type=type(exc).__name__)

        self.queue.running.pop(task.id, None)
        await self.queue.pool.execute(
            """UPDATE tasks SET status=$2,result=$3,error=$4,usage=$5,finished_at=now() WHERE id=$1""",
            task.id,
            status,
            result,
            error,
            usage,
        )
        if error:
            await self.bus.publish(AgentEvent(type="error", **ids, data={"message": error}))
        if status == "done" and final is not None:
            await self.bus.publish(final)
        if status == "done" and self.memory is not None:
            job = asyncio.create_task(self._extract(self.memory, task))
            self._background.add(job)
            job.add_done_callback(self._background.discard)

    async def _extract(self, memory: LongTermMemory, task: Task) -> None:
        try:
            await memory.extract_from_session(task.user_id, task.session_id)
        except Exception as exc:  # noqa: BLE001 — сбой фоновой памяти не меняет результат задачи
            log.warning("queue.memory_failed", task_id=task.id, error_type=type(exc).__name__)
