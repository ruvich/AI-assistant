"""Фейки и заглушки по контрактам из assistant.contracts — для тестов без сети, БД и Docker."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import Any, Literal

from assistant.contracts import (
    AgentEvent,
    ApproveFn,
    Channel,
    EmitFn,
    ExecResult,
    FinalResult,
    Message,
    SessionInfo,
    Shell,
    Task,
    TaskCancelled,
    ToolContext,
    ToolResult,
    ToolSpec,
    Usage,
    new_id,
    utcnow,
)

STORED_KINDS = ("normal", "summary")


# ---------- SessionStore ----------


class InMemorySessionStore:
    """Полная реализация SessionStore в памяти; поведение совпадает с PgSessionStore (SRV-02)."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionInfo] = {}
        # (порядковый id как BIGSERIAL, сообщение, archived)
        self._messages: dict[str, list[tuple[int, Message, bool]]] = {}
        self._seq = 0
        self._last_ts: datetime | None = None
        self.skipped: list[Message] = []  # сообщения с kind, которые не сохраняются

    def _now(self) -> datetime:
        # строго возрастающее время, чтобы сортировка по updated_at была детерминированной
        now = utcnow()
        if self._last_ts is not None and now <= self._last_ts:
            now = self._last_ts + timedelta(microseconds=1)
        self._last_ts = now
        return now

    def _require(self, session_id: str) -> SessionInfo:
        info = self._sessions.get(session_id)
        if info is None:
            raise KeyError(f"Session not found: {session_id}")
        return info

    def _touch(self, session_id: str, **changes: Any) -> None:
        info = self._require(session_id)
        self._sessions[session_id] = info.model_copy(update={"updated_at": self._now(), **changes})

    async def create(self, user_id: str, channel: Channel, title: str | None = None) -> str:
        sid = new_id("s")
        now = self._now()
        self._sessions[sid] = SessionInfo(
            id=sid, user_id=user_id, title=title, channel=channel, created_at=now, updated_at=now
        )
        self._messages[sid] = []
        return sid

    async def get(self, session_id: str) -> SessionInfo | None:
        info = self._sessions.get(session_id)
        return info.model_copy() if info else None

    async def list(self, user_id: str, limit: int = 20) -> list[SessionInfo]:
        items = [s for s in self._sessions.values() if s.user_id == user_id]
        items.sort(key=lambda s: s.updated_at, reverse=True)
        return [s.model_copy() for s in items[:limit]]

    async def latest(self, user_id: str) -> SessionInfo | None:
        items = await self.list(user_id, limit=1)
        return items[0] if items else None

    def _active(self, session_id: str) -> list[tuple[int, Message, bool]]:
        rows = [r for r in self._messages[session_id] if not r[2]]
        # ORDER BY (kind <> 'summary'), id — активная summary всегда первая
        rows.sort(key=lambda r: (r[1].kind != "summary", r[0]))
        return rows

    async def load_history(self, session_id: str) -> list[Message]:
        self._require(session_id)
        return [m.model_copy(deep=True) for _, m, _ in self._active(session_id)]

    async def append(self, session_id: str, messages: list[Message]) -> None:
        info = self._require(session_id)
        title = info.title
        for m in messages:
            if m.kind not in STORED_KINDS:
                self.skipped.append(m)
                continue
            self._seq += 1
            self._messages[session_id].append((self._seq, m.model_copy(deep=True), False))
            if title is None and m.role == "user" and m.content:
                title = m.content[:60]
        self._touch(session_id, title=title)

    async def compact(self, session_id: str, summary: Message, keep_from_index: int) -> None:
        self._require(session_id)
        to_archive = {row_id for row_id, _, _ in self._active(session_id)[:keep_from_index]}
        self._messages[session_id] = [
            (row_id, m, archived or row_id in to_archive)
            for row_id, m, archived in self._messages[session_id]
        ]
        self._seq += 1
        self._messages[session_id].append((self._seq, summary.model_copy(deep=True), False))
        self._touch(session_id)

    async def set_title(self, session_id: str, title: str) -> None:
        self._touch(session_id, title=title)

    # Хелперы для проверок в тестах
    def all_messages(self, session_id: str) -> list[tuple[Message, bool]]:
        """Все сообщения сессии в порядке вставки с флагом archived."""
        return [(m.model_copy(deep=True), archived) for _, m, archived in self._messages[session_id]]


# ---------- AgentRunner ----------


class FakeRunner:
    """task_started → text_delta «Эхо: <text>» → final. Если передан sessions — пишет историю."""

    def __init__(self, sessions: InMemorySessionStore | None = None, delay_s: float = 0.0) -> None:
        self.sessions = sessions
        self.delay_s = delay_s
        self.tasks: list[Task] = []

    async def run_task(
        self, task: Task, emit: EmitFn, approve: ApproveFn, cancel: asyncio.Event
    ) -> FinalResult:
        self.tasks.append(task)

        def event(type_: Any, data: dict[str, Any]) -> AgentEvent:
            return AgentEvent(
                type=type_, user_id=task.user_id, session_id=task.session_id, task_id=task.id, data=data
            )

        await emit(event("task_started", {"text": task.text, "channel": task.channel}))
        if self.delay_s:
            try:
                await asyncio.wait_for(cancel.wait(), timeout=self.delay_s)
            except TimeoutError:
                pass
        if cancel.is_set():
            raise TaskCancelled(task.id)
        text = f"Эхо: {task.text}"
        await emit(event("text_delta", {"text": text}))
        if self.sessions is not None:
            await self.sessions.append(
                task.session_id,
                [Message(role="user", content=task.text), Message(role="assistant", content=text)],
            )
        usage = Usage()
        await emit(event("final", {"text": text, "usage": usage.model_dump(), "steps": 1}))
        return FinalResult(text=text, usage=usage, steps=1)

    async def compact(self, session_id: str) -> dict[str, int]:
        return {"before": 0, "after": 0}

    async def context_breakdown(self, session_id: str) -> dict[str, int]:
        return {
            "system": 0,
            "tools": 0,
            "agents_md": 0,
            "skills": 0,
            "history": 0,
            "total": 0,
            "window": 128000,
        }


# ---------- Executor ----------


class FakeExecutor:
    """Записывает команды и возвращает заданный ExecResult."""

    def __init__(
        self,
        result: ExecResult | None = None,
        kind: Literal["docker", "local"] = "docker",
        shells: tuple[Shell, ...] = ("bash", "pwsh"),
    ) -> None:
        self.kind = kind
        self.shells = shells
        self.result = result or ExecResult(stdout="", stderr="", exit_code=0, duration_ms=1)
        self.commands: list[dict[str, Any]] = []
        self.closed = False

    async def exec(
        self, cmd: str, shell: Shell = "bash", cwd: str = ".", timeout_s: int = 60, network: bool = False
    ) -> ExecResult:
        self.commands.append(
            {"cmd": cmd, "shell": shell, "cwd": cwd, "timeout_s": timeout_s, "network": network}
        )
        return self.result.model_copy()

    async def close(self) -> None:
        self.closed = True


class FakeExecutorFactory:
    """Один FakeExecutor на сессию."""

    def __init__(self, result: ExecResult | None = None) -> None:
        self.result = result
        self.executors: dict[str, FakeExecutor] = {}

    async def for_session(self, user_id: str, session_id: str) -> FakeExecutor:
        if session_id not in self.executors:
            self.executors[session_id] = FakeExecutor(self.result)
        return self.executors[session_id]

    async def close_all(self) -> None:
        for ex in self.executors.values():
            await ex.close()
        self.executors.clear()


# ---------- Инструменты ----------


class EchoTool:
    spec = ToolSpec(
        name="echo",
        description="Возвращает переданный текст. Используй для проверки вызова инструментов.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string", "description": "Текст для повтора"}},
            "required": ["text"],
            "additionalProperties": False,
        },
        read_only=True,
    )

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.calls.append(args)
        return ToolResult(ok=True, content=str(args["text"]))


# ---------- approve / emit ----------


async def approve_yes(summary: str, details: dict[str, Any]) -> bool:
    return True


async def approve_no(summary: str, details: dict[str, Any]) -> bool:
    return False


def collect_events() -> tuple[EmitFn, list[AgentEvent]]:
    """emit, который складывает события в список."""
    events: list[AgentEvent] = []

    async def emit(event: AgentEvent) -> None:
        events.append(event)

    return emit, events
