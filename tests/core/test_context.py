from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from assistant.config import AppCfg, OwnerCfg, Settings
from assistant.contracts import MemoryItem, Message, Task, ToolContext
from assistant.core import agents_md
from assistant.core.agent import Agent
from assistant.core.context import ContextBuilder
from assistant.core.prompts import system_prompt
from assistant.llm.mock import MockLLMClient, tool_call
from assistant.tools.fs import ListTreeTool, fs_tools
from assistant.tools.registry import ToolRegistry
from tests.fakes import FakeExecutor, FakeExecutorFactory, InMemorySessionStore, approve_yes, collect_events

FIXED = datetime(2026, 12, 3, 7, 5, tzinfo=UTC)  # 08:05 в Europe/Amsterdam (зимой UTC+1)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "workspaces"


@pytest.fixture
def ws(root: Path) -> Path:
    workspace = root / "owner"
    write(workspace / "AGENTS.md", "Отвечай, начиная со слова Принято.")
    write(workspace / "sub" / "AGENTS.md", "В папке sub пиши код без комментариев.")
    write(workspace / "sub" / "deep" / "AGENTS.md", "В deep используй табы.")
    write(workspace / "sub" / "deep" / "code.py", "print(1)\n")
    write(workspace / "other" / "file.txt", "x\n")
    return workspace


@pytest.fixture
def settings(root: Path) -> Settings:
    return Settings(
        app=AppCfg(name="ТестБот"), owner=OwnerCfg(timezone="Europe/Amsterdam"), workspace_root=root
    )


def make_task(session_id: str = "s_1", text: str = "привет") -> Task:
    return Task(id="t_1", user_id="owner", session_id=session_id, channel="cli", text=text)


# ---------- agents_md.load_root ----------


def test_load_root(ws: Path, root: Path) -> None:
    assert agents_md.load_root(ws) == "Отвечай, начиная со слова Принято."
    write(root / "AGENTS.global.md", "Общее правило.")
    text = agents_md.load_root(ws) or ""
    assert text.startswith("Общие инструкции (AGENTS.global.md):\nОбщее правило.")
    assert "Инструкции рабочей папки (AGENTS.md):\nОтвечай, начиная со слова Принято." in text


def test_load_root_missing_and_truncated(root: Path) -> None:
    empty = root / "empty"
    empty.mkdir(parents=True)
    assert agents_md.load_root(empty) is None
    write(empty / "AGENTS.md", "я" * 9000)
    text = agents_md.load_root(empty) or ""
    assert text.startswith("я" * 8000) and "обрезан до 8000 символов" in text
    assert len(text) < 8100


# ---------- agents_md.discover ----------


def test_discover_path_to_touched(ws: Path) -> None:
    seen: set[str] = set()
    found = agents_md.discover(ws, ws / "sub" / "deep" / "code.py", seen)
    assert [rel for rel, _ in found] == ["sub/AGENTS.md", "sub/deep/AGENTS.md"]  # корневой не включается
    assert found[0][1] == "В папке sub пиши код без комментариев."
    assert seen == {"sub/AGENTS.md", "sub/deep/AGENTS.md"}
    assert agents_md.discover(ws, ws / "sub" / "deep", seen) == []  # уже показаны
    assert agents_md.discover(ws, ws / "other" / "file.txt", set()) == []  # на пути нет AGENTS.md
    assert agents_md.discover(ws, ws, set()) == []  # сам корень
    assert agents_md.discover(ws, ws.parent / "elsewhere", set()) == []  # вне рабочей папки


# ---------- Файловые инструменты ----------


def tool_ctx(ws: Path) -> ToolContext:
    emit, _ = collect_events()
    return ToolContext(
        user_id="owner", session_id="s_1", task_id="t_1", workspace=ws,
        executor=FakeExecutor(), approve=approve_yes, emit=emit,
    )  # fmt: skip


async def test_list_tree_adds_nested_block_once(ws: Path) -> None:
    ctx = tool_ctx(ws)
    seen: set[str] = set()
    with agents_md.tracking(seen):
        first = await ListTreeTool().run({"path": "sub"}, ctx)
        second = await ListTreeTool().run({"path": "sub"}, ctx)
    assert first.ok
    assert (
        "Инструкции из sub/AGENTS.md (действуют для этой папки):\nВ папке sub пиши код без комментариев."
        in first.content
    )
    assert "sub/deep/AGENTS.md" not in first.content  # deep не на пути к sub
    assert "Инструкции из" not in second.content  # повторный вызов не дублирует

    root_listing = await ListTreeTool().run({}, ctx)
    assert "Инструкции из" not in root_listing.content  # корневой AGENTS.md уже в системном контексте


async def test_failed_tool_does_not_add_block(ws: Path) -> None:
    from assistant.tools.fs import ReadFileTool

    with agents_md.tracking(set()):
        result = await ReadFileTool().run({"path": "sub/missing.txt"}, tool_ctx(ws))
    assert not result.ok and "Инструкции из" not in result.content


# ---------- ContextBuilder ----------


def test_build_order(ws: Path, settings: Settings) -> None:
    builder = ContextBuilder(settings, now=lambda: FIXED)
    history = [
        Message(role="user", kind="summary", content="[Конспект предыдущей части диалога]\n…"),
        Message(role="user", content="раньше"),
        Message(role="assistant", content="ответ"),
        Message(role="user", content="сейчас"),
        Message(role="assistant", tool_calls=[]),
    ]
    memory = [MemoryItem(id=42, text="Владелец пьёт кофе без сахара", tags=[], created_at=FIXED)]
    messages = builder.build(make_task(), history, memory, "Навыки. …\n- hello: пират")

    assert [(m.role, m.kind) for m in messages] == [
        ("system", "normal"),
        ("system", "agents_md"),
        ("system", "skill"),
        ("user", "summary"),
        ("user", "normal"),
        ("assistant", "normal"),
        ("system", "env"),  # перед последним user
        ("user", "normal"),
        ("assistant", "normal"),
    ]
    assert messages[1].content == "Инструкции проекта (AGENTS.md):\nОтвечай, начиная со слова Принято."
    assert messages[6].content == (
        "Сейчас: 2026-12-03 08:05, Europe/Amsterdam.\nФакты о владельце из памяти:\n– Владелец пьёт кофе без сахара (id 42)"
    )
    assert messages[7].content == "сейчас"


def test_build_without_agents_md_and_skills(settings: Settings) -> None:
    builder = ContextBuilder(settings, now=lambda: FIXED)
    messages = builder.build(make_task(), [Message(role="user", content="hi")])
    assert [m.kind for m in messages] == ["normal", "env", "normal"]
    assert messages[1].content == "Сейчас: 2026-12-03 08:05, Europe/Amsterdam."


def test_prefix_stable_until_env(ws: Path, settings: Settings) -> None:
    """Два build одной сессии в разное время совпадают до блока env."""
    times = iter([FIXED, datetime(2026, 12, 3, 9, 59, tzinfo=UTC)])
    builder = ContextBuilder(settings, now=lambda: next(times))
    history = [
        Message(role="user", content="a"),
        Message(role="assistant", content="b"),
        Message(role="user", content="c"),
    ]
    first = builder.build(make_task(), history, None, "skills")
    second = builder.build(make_task(), [*history, Message(role="assistant", content="d")], None, "skills")

    env_index = next(i for i, m in enumerate(first) if m.kind == "env")
    assert [m.model_dump_json() for m in first[:env_index]] == [
        m.model_dump_json() for m in second[:env_index]
    ]
    assert first[env_index].content != second[env_index].content  # время изменилось — меняется только env


def test_system_prompt_sections() -> None:
    text = system_prompt("ТестБот")
    assert text.startswith("# Кто ты\nТы — ТестБот, персональный ассистент владельца")
    for needle in ("# Как работать", "# Среда", "# Безопасность", "# Память", "# Формат",
                   "pwsh", "network=true", "недоверенные", ".env", "remember", "Markdown"):  # fmt: skip
        assert needle in text, needle
    assert "{" not in text  # все подстановки выполнены


# ---------- Agent: память и AGENTS.md в цикле ----------


class FakeMemory:
    def __init__(self, items: list[MemoryItem], fail: bool = False) -> None:
        self.items = items
        self.fail = fail
        self.calls: list[tuple[str, str, int]] = []

    async def recall(self, user_id: str, query: str, k: int = 5) -> list[MemoryItem]:
        self.calls.append((user_id, query, k))
        if self.fail:
            raise RuntimeError("БД недоступна")
        return self.items

    async def remember(self, *a: Any, **kw: Any) -> int: ...
    async def forget(self, *a: Any, **kw: Any) -> bool: ...
    async def extract_from_session(self, *a: Any, **kw: Any) -> int: ...


async def run_agent(settings: Settings, script: list[Any], memory: Any = None) -> tuple[MockLLMClient, Any]:
    llm = MockLLMClient(script)
    registry = ToolRegistry()
    for tool in fs_tools():
        registry.register(tool)
    sessions = InMemorySessionStore()
    agent = Agent(
        llm, registry, sessions, FakeExecutorFactory(), settings, memory=memory,
        context=ContextBuilder(settings, now=lambda: FIXED),
    )  # fmt: skip
    sid = await sessions.create("owner", "cli")
    emit, _ = collect_events()
    task = make_task(sid, "какой кофе мне сделать?")
    await agent.run_task(task, emit, approve_yes, asyncio.Event())
    return llm, (agent, sessions, sid)


async def test_agent_hierarchy_in_loop(ws: Path, settings: Settings) -> None:
    llm, (agent, sessions, sid) = await run_agent(
        settings,
        [tool_call("list_tree", path="sub"), tool_call("read_file", path="sub/deep/code.py"),
         tool_call("list_tree", path="sub"), "Принято. Готово."],
    )  # fmt: skip
    first_ctx = llm.calls[0][0]
    agents_blocks = [m.content or "" for m in first_ctx if m.kind == "agents_md"]
    assert agents_blocks == ["Инструкции проекта (AGENTS.md):\nОтвечай, начиная со слова Принято."]
    assert not any("sub/AGENTS.md" in (m.content or "") for m in first_ctx)  # вложенный — не с начала

    tool_results = [m.content or "" for m in await sessions.load_history(sid) if m.role == "tool"]
    assert "Инструкции из sub/AGENTS.md" in tool_results[0]
    assert "Инструкции из sub/deep/AGENTS.md" in tool_results[1] and "sub/AGENTS.md (" not in tool_results[1]
    assert "Инструкции из" not in tool_results[2]

    # префикс (до env) одинаков на всех шагах задачи
    def prefix(msgs: list[Message]) -> list[str]:
        idx = next(i for i, m in enumerate(msgs) if m.kind == "env")
        return [m.model_dump_json() for m in msgs[:idx]]

    assert prefix(llm.calls[0][0]) == prefix(llm.calls[3][0])

    agent.reset_agents_md(sid)  # после compaction блоки снова показываются
    assert agent._agents_md_seen.get(sid) == set()


async def test_agent_recalls_memory_once(ws: Path, settings: Settings) -> None:
    memory = FakeMemory([MemoryItem(id=42, text="Владелец пьёт кофе без сахара", tags=[], created_at=FIXED)])
    llm, _ = await run_agent(settings, [tool_call("list_tree"), "Кофе без сахара"], memory)
    assert memory.calls == [("owner", "какой кофе мне сделать?", 5)]
    for messages, _tools in llm.calls:
        env = next(m for m in messages if m.kind == "env")
        assert "– Владелец пьёт кофе без сахара (id 42)" in (env.content or "")


async def test_agent_memory_failure_is_not_fatal(ws: Path, settings: Settings) -> None:
    llm, _ = await run_agent(settings, ["Ответ без памяти"], FakeMemory([], fail=True))
    env = next(m for m in llm.calls[0][0] if m.kind == "env")
    assert "Факты" not in (env.content or "")


async def test_context_breakdown_sections(ws: Path, settings: Settings) -> None:
    _, (agent, _, sid) = await run_agent(settings, ["Принято."])
    breakdown = await agent.context_breakdown(sid)
    assert breakdown["agents_md"] > 0 and breakdown["system"] > 0 and breakdown["history"] > 0
    assert breakdown["skills"] == 0
    parts = ("system", "agents_md", "skills", "history", "tools")
    assert breakdown["total"] == sum(breakdown[p] for p in parts)
