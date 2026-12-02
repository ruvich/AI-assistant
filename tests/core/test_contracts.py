from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

import pytest

from assistant.config import Settings, get_settings
from assistant.contracts import (
    AgentRunner,
    ExecutorFactory,
    LLMDone,
    Message,
    SessionStore,
    Task,
    TaskCancelled,
    TextDelta,
    Tool,
    ToolContext,
    ToolResult,
    ToolSpec,
    Usage,
    new_id,
)
from assistant.llm.mock import MockLLMClient, tool_call
from assistant.tools.registry import ToolRegistry
from tests.fakes import (
    EchoTool,
    FakeExecutor,
    FakeExecutorFactory,
    FakeRunner,
    InMemorySessionStore,
    approve_no,
    approve_yes,
    collect_events,
)

ROOT = Path(__file__).resolve().parents[2]


class ReadFileStub:
    """Заглушка с ToolSpec read_file из каталога 4.6."""

    spec = ToolSpec(
        name="read_file",
        description="Читает текстовый файл из рабочей папки.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "offset": {"type": "integer", "minimum": 1, "default": 1},
                "limit": {"type": "integer", "minimum": 1, "default": 400},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        read_only=True,
    )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult(ok=True, content="")


# ---------- contracts ----------


def test_new_id_and_usage_add() -> None:
    sid = new_id("s")
    assert sid.startswith("s_") and len(sid) == 14
    total = Usage(input_tokens=1, output_tokens=2).add(Usage(input_tokens=3, cached_tokens=1, cost_usd=0.5))
    assert (total.input_tokens, total.cached_tokens, total.output_tokens, total.cost_usd) == (4, 1, 2, 0.5)


def test_tool_context_accepts_fakes(tmp_path: Path) -> None:
    emit, _ = collect_events()
    ctx = ToolContext(
        user_id="owner",
        session_id="s_1",
        task_id="t_1",
        workspace=tmp_path,
        executor=FakeExecutor(),
        approve=approve_yes,
        emit=emit,
    )
    assert ctx.workspace == tmp_path


def test_fakes_match_protocols() -> None:
    assert isinstance(EchoTool(), Tool)
    # статическая совместимость с Protocol проверяется присваиванием
    store: SessionStore = InMemorySessionStore()
    runner: AgentRunner = FakeRunner()
    factory: ExecutorFactory = FakeExecutorFactory()
    assert store and runner and factory


# ---------- config ----------


def test_settings_from_project_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASSISTANT_CONFIG", str(ROOT / "config.yaml"))
    get_settings.cache_clear()
    try:
        s = get_settings()
        assert s.llm.main_model == "main"
        assert s.app.name == "Ассистент"
        assert s.owner.timezone == "Europe/Amsterdam"
        assert [m.name for m in s.mcp_servers] == ["demo", "demo_http"]
        assert s.mcp_servers[0].transport == "stdio" and s.mcp_servers[0].command
        assert s.integrations.external_calendars[0].url_env == "SCHEDULE_ICS_URL"
        assert get_settings() is s  # кэш
    finally:
        get_settings.cache_clear()


def test_settings_custom_yaml_and_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("app:\n  name: Тест\nagent:\n  max_steps: 3\n", encoding="utf-8")
    monkeypatch.setenv("ASSISTANT_CONFIG", str(cfg))
    monkeypatch.chdir(tmp_path)  # чтобы не подхватить .env проекта
    s = Settings()
    assert s.app.name == "Тест" and s.agent.max_steps == 3
    assert s.llm.context_window == 128000  # значение по умолчанию

    monkeypatch.setenv("SOME_TOKEN", "abc")
    assert s.secret("SOME_TOKEN") == "abc"
    monkeypatch.delenv("NOPE_VAR", raising=False)
    with pytest.raises(RuntimeError, match="Не задана переменная NOPE_VAR"):
        s.secret("NOPE_VAR")

    (tmp_path / ".env").write_text("FROM_DOTENV=xyz\n", encoding="utf-8")
    assert s.secret("FROM_DOTENV") == "xyz"


# ---------- registry ----------


def test_registry_rejects_duplicate() -> None:
    reg = ToolRegistry()
    reg.register(EchoTool())
    with pytest.raises(ValueError):
        reg.register(EchoTool())
    assert [s.name for s in reg.specs()] == ["echo"]
    reg.unregister("echo")
    assert reg.get("echo") is None
    reg.unregister("echo")  # повторное удаление не падает


def test_registry_rejects_bad_name() -> None:
    bad = EchoTool()
    bad.spec = bad.spec.model_copy(update={"name": "Bad-Name"})
    with pytest.raises(ValueError):
        ToolRegistry().register(bad)


def test_validate_reports_missing_path() -> None:
    reg = ToolRegistry()
    reg.register(ReadFileStub())
    assert reg.validate("read_file", {}) == ["поле path: обязательное"]
    assert reg.validate("read_file", {"path": "a.txt", "limit": 10}) == []


def test_validate_other_errors() -> None:
    reg = ToolRegistry()
    reg.register(ReadFileStub())
    errors = reg.validate("read_file", {"path": 5, "offset": 0, "extra": 1})
    assert "поле path: ожидается строка" in errors
    assert "поле offset: должно быть не меньше 1" in errors
    assert "поле extra: неизвестное поле" in errors
    assert reg.validate("nope", {}) == ["неизвестный инструмент nope"]


# ---------- MockLLMClient ----------


async def test_mock_stream_script_and_exhaustion() -> None:
    llm = MockLLMClient(["Привет, это длинный ответ", tool_call("echo", text="hi")])
    msgs = [Message(role="user", content="привет")]

    events = [e async for e in llm.stream(msgs, tools=[EchoTool.spec])]
    deltas = [e for e in events if isinstance(e, TextDelta)]
    assert all(len(d.text) <= 8 for d in deltas)
    assert "".join(d.text for d in deltas) == "Привет, это длинный ответ"
    assert isinstance(events[-1], LLMDone) and events[-1].finish_reason == "stop"

    done = await llm.complete(msgs)
    assert done.message.tool_calls[0].name == "echo"
    assert done.message.tool_calls[0].arguments == {"text": "hi"}
    assert done.finish_reason == "tool_calls"

    assert len(llm.calls) == 2
    assert llm.calls[0][1] is not None and llm.calls[0][1][0].name == "echo"

    with pytest.raises(AssertionError):
        await llm.complete(msgs)
    with pytest.raises(AssertionError):
        _ = [e async for e in llm.stream(msgs)]


async def test_mock_embed_deterministic_and_normalized() -> None:
    llm = MockLLMClient([], embed_dim=64)
    a, b, c = await llm.embed(["я пью кофе", "я пью кофе", "погода в Амстердаме"])
    assert a == b and len(a) == 64
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0)
    cos = sum(x * y for x, y in zip(a, c))
    assert cos < 0.99
    (empty,) = await llm.embed([""])
    assert math.isclose(math.sqrt(sum(x * x for x in empty)), 1.0)


# ---------- InMemorySessionStore ----------


async def test_session_store_append_title_and_kinds() -> None:
    store = InMemorySessionStore()
    sid = await store.create("owner", "cli")
    await store.append(
        sid,
        [
            Message(role="system", content="env", kind="env"),
            Message(role="user", content="x" * 100),
            Message(role="assistant", content="ok"),
        ],
    )
    history = await store.load_history(sid)
    assert [m.role for m in history] == ["user", "assistant"]
    info = await store.get(sid)
    assert info is not None and info.title == "x" * 60


async def test_session_store_compact_archives_right_messages() -> None:
    store = InMemorySessionStore()
    sid = await store.create("owner", "cli")
    msgs = [Message(role="user" if i % 2 == 0 else "assistant", content=f"m{i}") for i in range(6)]
    await store.append(sid, msgs)

    s1 = Message(role="user", kind="summary", content="summary-1")
    await store.compact(sid, s1, keep_from_index=4)
    history = await store.load_history(sid)
    assert [m.content for m in history] == ["summary-1", "m4", "m5"]
    archived = [m.content for m, a in store.all_messages(sid) if a]
    assert archived == ["m0", "m1", "m2", "m3"]

    # повторная compaction архивирует старую summary
    await store.append(sid, [Message(role="user", content="m6")])
    s2 = Message(role="user", kind="summary", content="summary-2")
    await store.compact(sid, s2, keep_from_index=2)
    history = await store.load_history(sid)
    assert [m.content for m in history] == ["summary-2", "m5", "m6"]
    assert ("summary-1", True) in [(m.content, a) for m, a in store.all_messages(sid)]


async def test_session_store_list_and_latest() -> None:
    store = InMemorySessionStore()
    s1 = await store.create("owner", "cli")
    s2 = await store.create("owner", "telegram")
    await store.create("other", "cli")
    await store.append(s1, [Message(role="user", content="hi")])
    assert [s.id for s in await store.list("owner")] == [s1, s2]
    latest = await store.latest("owner")
    assert latest is not None and latest.id == s1
    assert await store.latest("nobody") is None


# ---------- FakeRunner, executors, events ----------


async def test_fake_runner_events_and_cancel() -> None:
    emit, events = collect_events()
    task = Task(id="t_1", user_id="owner", session_id="s_1", channel="cli", text="привет")
    result = await FakeRunner().run_task(task, emit, approve_no, asyncio.Event())
    assert result.text == "Эхо: привет"
    assert [e.type for e in events] == ["task_started", "text_delta", "final"]
    assert events[1].data == {"text": "Эхо: привет"}

    cancel = asyncio.Event()
    cancel.set()
    with pytest.raises(TaskCancelled):
        await FakeRunner().run_task(task, emit, approve_no, cancel)


async def test_fake_executor_factory_and_echo(tmp_path: Path) -> None:
    factory = FakeExecutorFactory()
    ex = await factory.for_session("owner", "s_1")
    assert await factory.for_session("owner", "s_1") is ex
    res = await ex.exec("ls -la", shell="bash")
    assert res.exit_code == 0 and ex.commands[0]["cmd"] == "ls -la"
    await factory.close_all()
    assert ex.closed

    emit, _ = collect_events()
    ctx = ToolContext(
        user_id="owner",
        session_id="s_1",
        task_id="t_1",
        workspace=tmp_path,
        executor=ex,
        approve=approve_yes,
        emit=emit,
    )
    out = await EchoTool().run({"text": "hi"}, ctx)
    assert out.ok and out.content == "hi"
    assert await approve_yes("x", {}) is True and await approve_no("x", {}) is False
