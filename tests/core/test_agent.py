from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from assistant.config import AgentCfg, AppCfg, OwnerCfg, Settings
from assistant.contracts import (
    AgentEvent,
    LLMDone,
    Message,
    Task,
    TaskCancelled,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolSpec,
    Usage,
)
from assistant.core.agent import DENIED_TEXT, Agent, truncate_output
from assistant.core.context import ContextBuilder
from assistant.llm.mock import MockLLMClient, tool_call
from assistant.tools.registry import ToolRegistry
from tests.fakes import (
    EchoTool,
    FakeExecutorFactory,
    InMemorySessionStore,
    approve_no,
    approve_yes,
    collect_events,
)

# ---------- Тестовые инструменты ----------

_OBJ = {"type": "object", "properties": {}, "additionalProperties": False}


class DangerTool:
    spec = ToolSpec(name="danger", description="Опасное действие", parameters=_OBJ, destructive=True)

    def __init__(self) -> None:
        self.runs = 0

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.runs += 1
        return ToolResult(ok=True, content="сделано")


class BoomTool:
    spec = ToolSpec(name="boom", description="Падает", parameters=_OBJ)

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raise RuntimeError("boom")


class BigTool:
    spec = ToolSpec(name="big", description="Большой вывод", parameters=_OBJ, read_only=True)

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult(ok=True, content="A" * 700 + "B" * 300)


class SlowTool:
    spec = ToolSpec(name="slow", description="Долгий", parameters=_OBJ)

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        await asyncio.sleep(10)
        return ToolResult(ok=True, content="не дождались")


class CancelsTaskTool:
    """Имитирует нажатие «стоп» владельцем, пока инструмент работает."""

    spec = ToolSpec(name="stopper", description="Отменяет задачу", parameters=_OBJ)

    def __init__(self, cancel: asyncio.Event) -> None:
        self.cancel = cancel

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.cancel.set()
        await asyncio.sleep(10)
        return ToolResult(ok=True, content="не дождались")


class CtxSpyTool:
    spec = ToolSpec(name="spy", description="Запоминает контекст", parameters=_OBJ, read_only=True)

    def __init__(self) -> None:
        self.ctx: ToolContext | None = None

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.ctx = ctx
        return ToolResult(ok=True, content="ok")


# ---------- Обвязка ----------


def calls_done(*calls: tuple[str, dict[str, Any]]) -> LLMDone:
    """Ответ модели с несколькими tool calls сразу."""
    return LLMDone(
        message=Message(
            role="assistant",
            tool_calls=[ToolCall(id=f"call_{i}", name=n, arguments=a) for i, (n, a) in enumerate(calls)],
        ),
        usage=Usage(input_tokens=10, output_tokens=5),
        finish_reason="tool_calls",
    )


class Harness:
    def __init__(
        self, tmp_path: Path, script: list[Any], *tools: Any, max_steps: int = 30, limit: int = 20000
    ):
        self.settings = Settings(
            app=AppCfg(name="ТестБот"),
            owner=OwnerCfg(timezone="Europe/Amsterdam"),
            agent=AgentCfg(max_steps=max_steps, tool_output_limit=limit),
            workspace_root=tmp_path / "workspaces",
        )
        self.llm = MockLLMClient(script)
        self.registry = ToolRegistry()
        self.echo = EchoTool()
        for tool in (self.echo, *tools):
            self.registry.register(tool)
        self.sessions = InMemorySessionStore()
        self.executors = FakeExecutorFactory()
        fixed = datetime(2026, 12, 3, 7, 5, tzinfo=UTC)
        self.agent = Agent(
            self.llm,
            self.registry,
            self.sessions,
            self.executors,
            self.settings,
            context=ContextBuilder(self.settings, now=lambda: fixed),
        )
        self.emit, self.events = collect_events()
        self.cancel = asyncio.Event()
        self.approvals: list[tuple[str, dict[str, Any]]] = []

    async def run(self, text: str = "привет", approve: Any = approve_yes) -> tuple[Task, Any]:
        sid = await self.sessions.create("owner", "cli")
        task = Task(id="t_1", user_id="owner", session_id=sid, channel="cli", text=text)

        async def recording_approve(summary: str, details: dict[str, Any]) -> bool:
            self.approvals.append((summary, details))
            return await approve(summary, details)

        result = await self.agent.run_task(task, self.emit, recording_approve, self.cancel)
        return task, result

    def types(self) -> list[str]:
        return [e.type for e in self.events]

    def of(self, type_: str) -> list[AgentEvent]:
        return [e for e in self.events if e.type == type_]


def tool_messages(messages: list[Message]) -> list[Message]:
    return [m for m in messages if m.role == "tool"]


# ---------- Проверка из тикета ----------


async def test_text_answer(tmp_path: Path) -> None:
    h = Harness(tmp_path, ["Здравствуйте! Чем помочь?"])
    task, result = await h.run()
    assert result.text == "Здравствуйте! Чем помочь?" and result.steps == 1
    history = await h.sessions.load_history(task.session_id)
    assert [(m.role, m.content) for m in history] == [
        ("user", "привет"),
        ("assistant", "Здравствуйте! Чем помочь?"),
    ]
    assert h.types()[-1] == "final"
    assert "".join(e.data["text"] for e in h.of("text_delta")) == "Здравствуйте! Чем помочь?"
    final = h.of("final")[0].data
    assert final["text"] == result.text and final["steps"] == 1 and final["usage"]["input_tokens"] == 10

    # контекст первого вызова: системный промпт с названием, блок env с датой, затем user
    messages, tools = h.llm.calls[0]
    assert messages[0].role == "system" and "ТестБот" in (messages[0].content or "")
    assert messages[1].kind == "env" and "2026-12-03 08:05, Europe/Amsterdam" in (messages[1].content or "")
    assert messages[2] == Message(role="user", content="привет")
    assert tools is not None and [t.name for t in tools] == ["echo"]
    assert h.llm.models == ["main"]


async def test_echo_tool_then_final(tmp_path: Path) -> None:
    h = Harness(tmp_path, [tool_call("echo", text="hi"), "Готово"])
    task, result = await h.run()
    assert result.text == "Готово" and result.steps == 2
    assert h.echo.calls == [{"text": "hi"}]

    second_call_messages = h.llm.calls[1][0]
    tool_msg = second_call_messages[-1]
    assert tool_msg.role == "tool" and tool_msg.content == "hi" and tool_msg.name == "echo"
    assert tool_msg.tool_call_id == second_call_messages[-2].tool_calls[0].id

    assert h.types() == ["tool_started", "tool_finished", "text_delta", "final"]
    started, finished = h.of("tool_started")[0].data, h.of("tool_finished")[0].data
    assert started["name"] == "echo" and started["arguments"] == {"text": "hi"}
    assert finished == {"call_id": started["call_id"], "name": "echo", "ok": True, "preview": "hi"}
    assert len(await h.sessions.load_history(task.session_id)) == 4  # user, assistant+call, tool, assistant
    assert h.of("final")[0].data["usage"]["input_tokens"] == 20  # usage суммируется по шагам


async def test_two_tool_calls_in_order(tmp_path: Path) -> None:
    h = Harness(tmp_path, [calls_done(("echo", {"text": "первый"}), ("echo", {"text": "второй"})), "Ок"])
    task, _ = await h.run()
    assert h.echo.calls == [{"text": "первый"}, {"text": "второй"}]
    history = await h.sessions.load_history(task.session_id)
    assert [m.content for m in tool_messages(history)] == ["первый", "второй"]
    assert [m.tool_call_id for m in tool_messages(history)] == ["call_0", "call_1"]
    assert [e.data["call_id"] for e in h.of("tool_started")] == ["call_0", "call_1"]


async def test_destructive_denied(tmp_path: Path) -> None:
    danger = DangerTool()
    h = Harness(tmp_path, [tool_call("danger"), "Понял, не делаю"], danger)
    task, result = await h.run(approve=approve_no)
    assert danger.runs == 0
    assert h.approvals == [("danger: {}", {})]
    tool_msg = tool_messages(await h.sessions.load_history(task.session_id))[0]
    assert tool_msg.content == DENIED_TEXT
    assert h.of("tool_finished")[0].data["ok"] is False
    assert result.text == "Понял, не делаю"


async def test_destructive_allowed(tmp_path: Path) -> None:
    danger = DangerTool()
    h = Harness(tmp_path, [tool_call("danger"), "Сделал"], danger)
    await h.run(approve=approve_yes)
    assert danger.runs == 1


async def test_errors_do_not_break_loop(tmp_path: Path) -> None:
    raw = LLMDone(
        message=Message(
            role="assistant", tool_calls=[ToolCall(id="c_raw", name="echo", arguments={"__raw__": "{"})]
        ),
        usage=Usage(),
        finish_reason="tool_calls",
    )
    h = Harness(
        tmp_path,
        [tool_call("nope", x=1), tool_call("echo"), raw, tool_call("boom"), "Всё равно отвечаю"],
        BoomTool(),
    )
    task, result = await h.run()
    assert result.text == "Всё равно отвечаю" and result.steps == 5
    contents = [m.content or "" for m in tool_messages(await h.sessions.load_history(task.session_id))]
    assert "инструмент nope не найден" in contents[0] and "echo" in contents[0] and "boom" in contents[0]
    assert "поле text: обязательное" in contents[1]
    assert "не являются валидным JSON" in contents[2]
    assert contents[3] == "Ошибка: RuntimeError: boom"
    assert h.echo.calls == []


async def test_max_steps(tmp_path: Path) -> None:
    h = Harness(tmp_path, [tool_call("echo", text="1"), tool_call("echo", text="2")], max_steps=2)
    _, result = await h.run()
    assert result.text == "Остановлено: достигнут лимит шагов (2)" and result.steps == 2
    assert len(h.llm.calls) == 2  # лишнего вызова модели нет
    assert h.of("final")[0].data["text"] == result.text


async def test_cancel_before_start(tmp_path: Path) -> None:
    h = Harness(tmp_path, ["не должно быть вызвано"])
    h.cancel.set()
    with pytest.raises(TaskCancelled):
        await h.run()
    assert h.llm.calls == []


# ---------- Дополнительно ----------


async def test_cancel_during_tool_keeps_history_consistent(tmp_path: Path) -> None:
    h = Harness(tmp_path, [calls_done(("stopper", {}), ("echo", {"text": "x"}))])
    h.registry.register(CancelsTaskTool(h.cancel))
    sid = await h.sessions.create("owner", "cli")
    task = Task(id="t_1", user_id="owner", session_id=sid, channel="cli", text="go")
    with pytest.raises(TaskCancelled):
        await asyncio.wait_for(h.agent.run_task(task, h.emit, approve_yes, h.cancel), timeout=2)
    history = await h.sessions.load_history(sid)
    # на оба tool_call есть ответы role=tool — история пригодна для следующего запроса к модели
    assert [m.tool_call_id for m in tool_messages(history)] == ["call_0", "call_1"]
    assert h.echo.calls == []


async def test_tool_timeout(tmp_path: Path) -> None:
    h = Harness(tmp_path, [tool_call("slow"), "Ок"], SlowTool())
    h.agent.tool_timeout_s = 0.05
    task, _ = await h.run()
    content = tool_messages(await h.sessions.load_history(task.session_id))[0].content or ""
    assert content.startswith("Ошибка: TimeoutError")


async def test_output_truncation_and_preview(tmp_path: Path) -> None:
    h = Harness(tmp_path, [tool_call("big"), "Ок"], BigTool(), limit=100)
    task, _ = await h.run()
    content = tool_messages(await h.sessions.load_history(task.session_id))[0].content or ""
    assert content.startswith("A" * 70) and content.endswith("B" * 30)
    assert "[… обрезано 900 символов …]" in content
    assert len(h.of("tool_finished")[0].data["preview"]) <= 300


def test_truncate_output() -> None:
    assert truncate_output("short", 100) == "short"
    out = truncate_output("x" * 50 + "y" * 50, 10)
    assert out == "xxxxxxx\n[… обрезано 90 символов …]\nyyy"


async def test_workspace_and_tool_context(tmp_path: Path) -> None:
    spy = CtxSpyTool()
    h = Harness(tmp_path, [tool_call("spy"), "Ок"], spy)
    task, _ = await h.run()
    assert spy.ctx is not None
    assert spy.ctx.workspace == (tmp_path / "workspaces" / "owner").resolve()
    assert spy.ctx.workspace.is_dir()
    assert spy.ctx.executor is h.executors.executors[task.session_id]
    assert (spy.ctx.session_id, spy.ctx.task_id, spy.ctx.user_id) == (task.session_id, "t_1", "owner")


@pytest.mark.parametrize("context_window", [8192, 128000])
async def test_context_breakdown_and_compact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, context_window: int
) -> None:
    monkeypatch.setenv("ASSISTANT__LLM__CONTEXT_WINDOW", str(context_window))
    h = Harness(tmp_path, ["Ответ"])
    task, _ = await h.run()
    breakdown = await h.agent.context_breakdown(task.session_id)
    assert set(breakdown) == {"system", "tools", "agents_md", "skills", "history", "total", "window"}
    assert breakdown["system"] > 0 and breakdown["tools"] > 0 and breakdown["history"] > 0
    assert breakdown["total"] == breakdown["system"] + breakdown["tools"] + breakdown["history"]
    assert breakdown["window"] == context_window
    with pytest.raises(KeyError):
        await h.agent.context_breakdown("s_missing")
    result = await h.agent.compact(task.session_id)  # 2 сообщения — сжимать нечего
    assert result["before"] == result["after"] > 0


async def test_real_fs_tools_create_and_read(tmp_path: Path) -> None:
    """Сквозной сценарий из «живой» проверки, но с MockLLM: создать a.txt и прочитать его."""
    from assistant.tools.fs import fs_tools

    h = Harness(
        tmp_path,
        [
            tool_call("write_file", path="a.txt", content="1"),
            tool_call("read_file", path="a.txt"),
            "В файле: 1",
        ],
        *fs_tools(),
    )
    task, result = await h.run("создай файл a.txt с текстом 1 и прочитай его")
    assert (tmp_path / "workspaces" / "owner" / "a.txt").read_text(encoding="utf-8") == "1"
    contents = [m.content for m in tool_messages(await h.sessions.load_history(task.session_id))]
    assert contents == ["Файл a.txt создан (1 байт)", "     1\t1\n(строки 1–1 из 1)"]
    assert result.text == "В файле: 1"
