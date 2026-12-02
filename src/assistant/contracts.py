from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:  # new_id("s") -> "s_1a2b3c4d5e6f"
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


# ---------- Сообщения ----------

Role = Literal["system", "user", "assistant", "tool"]
MsgKind = Literal["normal", "summary", "agents_md", "skill", "memory", "env"]


class ToolCall(BaseModel):
    id: str  # id от модели, например "call_abc"
    name: str
    arguments: dict[str, Any]  # распарсенный JSON; не распарсился -> {"__raw__": "<строка>"}


class Message(BaseModel):
    role: Role
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)  # только у assistant
    tool_call_id: str | None = None  # только у tool
    name: str | None = None  # имя инструмента у tool
    kind: MsgKind = "normal"  # служебные вставки; в БД хранятся только normal и summary


class Usage(BaseModel):
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None  # из заголовка x-litellm-response-cost

    def add(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=(self.cost_usd or 0) + (other.cost_usd or 0),
        )


# ---------- LLM ----------


class TextDelta(BaseModel):
    type: Literal["text"] = "text"
    text: str


class LLMDone(BaseModel):
    type: Literal["done"] = "done"
    message: Message  # role="assistant": content + tool_calls
    usage: Usage
    finish_reason: str  # "stop" | "tool_calls" | "length" | ...


LLMEvent = TextDelta | LLMDone


class LLMError(Exception):
    def __init__(self, message: str, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class LLMClient(Protocol):  # CORE-02 (реальный), CORE-01 (mock)
    def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        model: str = "main",
        trace_meta: dict[str, str] | None = None,
    ) -> AsyncIterator[LLMEvent]: ...

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        model: str = "cheap",
        trace_meta: dict[str, str] | None = None,
    ) -> LLMDone: ...

    async def embed(self, texts: list[str], model: str = "embed") -> list[list[float]]: ...


# ---------- Инструменты ----------


class ToolSpec(BaseModel):
    name: str  # ^[a-z][a-z0-9_]{1,63}$ ; MCP: "mcp__<server>__<tool>"
    description: str  # 1–3 предложения: что делает и КОГДА вызывать
    parameters: dict[str, Any]  # JSON Schema object, "additionalProperties": false
    read_only: bool = False
    destructive: bool = False  # True -> ядро вызывает ctx.approve(...) ДО run()
    source: str = "builtin"  # "builtin" | "mcp:<server>"


class ToolResult(BaseModel):
    ok: bool
    content: str  # текст для модели; ядро обрезает до agent.tool_output_limit
    data: dict[str, Any] = Field(default_factory=dict)  # для UI и логов, модели не отдаётся


ApproveFn = Callable[[str, dict[str, Any]], Awaitable[bool]]  # (краткое описание, детали) -> разрешено?
EmitFn = Callable[["AgentEvent"], Awaitable[None]]


class ToolContext(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    user_id: str
    session_id: str
    task_id: str
    workspace: Path  # абсолютный путь на хосте: <workspace_root>/<user_id>
    executor: Executor
    approve: ApproveFn
    emit: EmitFn


@runtime_checkable
class Tool(Protocol):
    spec: ToolSpec

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult: ...


# ---------- Песочница ----------

Shell = Literal["bash", "pwsh", "zsh"]


class ExecResult(BaseModel):
    stdout: str
    stderr: str
    exit_code: int
    duration_ms: int
    timed_out: bool = False
    truncated: bool = False  # вывод обрезан до 100 000 символов


@runtime_checkable  # нужен pydantic для поля ToolContext.executor (isinstance-проверка)
class Executor(Protocol):  # PLAT-03 (docker), PLAT-04 (local)
    kind: Literal["docker", "local"]
    shells: tuple[Shell, ...]  # docker -> ("bash", "pwsh"); local -> ("pwsh",) или ("zsh", "bash")

    async def exec(
        self,
        cmd: str,
        shell: Shell = "bash",
        cwd: str = ".",
        timeout_s: int = 60,
        network: bool = False,
    ) -> ExecResult: ...  # cwd — относительно workspace

    async def close(self) -> None: ...


class ExecutorFactory(Protocol):  # PLAT-03
    async def for_session(self, user_id: str, session_id: str) -> Executor: ...

    async def close_all(self) -> None: ...


class PolicyDecision(BaseModel):  # PLAT-04
    action: Literal["allow", "ask", "deny"]
    reason: str


# ---------- События ----------

EventType = Literal[
    "task_started",
    "text_delta",
    "tool_started",
    "tool_finished",
    "approval_request",
    "approval_resolved",
    "final",
    "error",
    "notification",
]


class AgentEvent(BaseModel):
    type: EventType
    user_id: str
    session_id: str | None = None
    task_id: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)  # формат data — в разделе 5.3
    ts: datetime = Field(default_factory=utcnow)


# ---------- Задачи и рантайм ----------

Channel = Literal["cli", "telegram", "scheduler", "api"]
TaskStatus = Literal["queued", "running", "done", "failed", "cancelled"]


class Task(BaseModel):
    id: str
    user_id: str
    session_id: str
    channel: Channel
    text: str
    status: TaskStatus = "queued"
    created_at: datetime = Field(default_factory=utcnow)


class FinalResult(BaseModel):
    text: str
    usage: Usage
    steps: int


class TaskCancelled(Exception): ...


class AgentRunner(Protocol):  # CORE-03 реализует, SRV-03/SRV-04 вызывают
    async def run_task(
        self, task: Task, emit: EmitFn, approve: ApproveFn, cancel: asyncio.Event
    ) -> FinalResult: ...  # при cancel бросает TaskCancelled

    async def compact(self, session_id: str) -> dict[str, int]: ...  # {"before": N, "after": M} токенов

    async def context_breakdown(self, session_id: str) -> dict[str, int]: ...

    # {"system", "tools", "agents_md", "skills", "history", "total", "window"}


class TaskQueue(Protocol):  # SRV-03
    async def submit(self, user_id: str, session_id: str, channel: Channel, text: str) -> str: ...

    async def cancel(self, task_id: str) -> bool: ...


class EventBus(Protocol):  # SRV-03
    async def publish(self, event: AgentEvent) -> None: ...

    def subscribe(self, user_id: str) -> AsyncIterator[AgentEvent]: ...


class ApprovalService(Protocol):  # SRV-03
    async def request(
        self, user_id: str, task_id: str, summary: str, details: dict[str, Any], timeout_s: int = 300
    ) -> bool: ...  # публикует approval_request и ждёт; таймаут = False

    async def resolve(self, request_id: str, allowed: bool, by: str) -> bool: ...


class Notifier(Protocol):  # SRV-03 (база), SRV-06 (Telegram)
    async def notify(self, user_id: str, text: str, source: str = "reminder") -> None: ...


# ---------- Хранилище ----------


class SessionInfo(BaseModel):
    id: str
    user_id: str
    title: str | None
    channel: Channel
    created_at: datetime
    updated_at: datetime


class SessionStore(Protocol):  # SRV-02
    async def create(self, user_id: str, channel: Channel, title: str | None = None) -> str: ...

    async def get(self, session_id: str) -> SessionInfo | None: ...

    async def list(self, user_id: str, limit: int = 20) -> list[SessionInfo]: ...

    async def latest(self, user_id: str) -> SessionInfo | None: ...

    async def load_history(self, session_id: str) -> list[Message]: ...  # неархивные, по id

    async def append(self, session_id: str, messages: list[Message]) -> None: ...

    async def compact(self, session_id: str, summary: Message, keep_from_index: int) -> None: ...

    # архивирует load_history()[:keep_from_index] и ставит summary перед оставшимися

    async def set_title(self, session_id: str, title: str) -> None: ...


class MemoryItem(BaseModel):
    id: int
    text: str
    tags: list[str]
    score: float | None = None
    created_at: datetime


class LongTermMemory(Protocol):  # SRV-07
    async def remember(self, user_id: str, text: str, tags: list[str] | None = None) -> int: ...

    async def recall(self, user_id: str, query: str, k: int = 5) -> list[MemoryItem]: ...

    async def forget(self, user_id: str, memory_id: int) -> bool: ...

    async def extract_from_session(self, user_id: str, session_id: str) -> int: ...
