from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from assistant.config import Settings
from assistant.contracts import Message, Task, ToolContext
from assistant.core.agent import Agent
from assistant.core.skills import INDEX_HEADER, SkillRegistry, parse_command
from assistant.llm.mock import MockLLMClient, tool_call
from assistant.tools.registry import ToolRegistry
from assistant.tools.skill_tool import LoadSkillTool
from tests.fakes import FakeExecutor, FakeExecutorFactory, InMemorySessionStore, approve_yes, collect_events

ROOT = Path(__file__).resolve().parents[2]


def skill(base: Path, folder: str, text: str) -> Path:
    path = base / folder / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")
    return path


def valid(
    name: str, description: str = "Делает полезное. Используй, когда просят.", body: str = "ТЕЛО"
) -> str:
    return f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n"


@pytest.fixture
def base(tmp_path: Path) -> Path:
    return tmp_path / "skills"


# ---------- Парсинг ----------


def test_valid_and_broken_frontmatter(base: Path) -> None:
    skill(base, "good", valid("good", body="# Инструкция\nСекретное тело навыка"))
    skill(base, "crlf", valid("crlf").replace("\n", "\r\n"))  # файл из Windows
    skill(base, "no-front", "name: no-front\nбез разделителей\n")
    skill(base, "unclosed", "---\nname: unclosed\ndescription: x\n")
    skill(base, "bad-yaml", "---\nname: bad-yaml\ndescription: a: b: c\n---\n")
    skill(base, "not-dict", "---\n- just\n- list\n---\n")
    skill(base, "mismatch", valid("other-name"))
    skill(base, "Bad_Name", valid("Bad_Name"))
    skill(base, "no-desc", "---\nname: no-desc\n---\nbody\n")
    skill(base, "long-desc", valid("long-desc", description="x" * 1025))

    registry = SkillRegistry([base])
    assert registry.names() == ["crlf", "good"]
    assert len(registry.errors) == 8
    joined = "\n".join(registry.errors)
    for reason in ("нет frontmatter", "не закрыт", "битый YAML", "словарём", "не совпадает с именем папки",
                   "^[a-z0-9-]", "description обязателен", "длиннее 1024"):  # fmt: skip
        assert reason in joined, reason

    good = registry.get("good")
    assert good is not None and good.body == "# Инструкция\nСекретное тело навыка"


def test_index_has_no_bodies(base: Path) -> None:
    skill(base, "zeta", valid("zeta", "Последний. Используй для Z.", "ТЕЛО-ZETA"))
    skill(base, "alpha", valid("alpha", "Первый. Используй для A.", "ТЕЛО-ALPHA"))
    index = SkillRegistry([base]).index_text() or ""
    assert index == f"{INDEX_HEADER}\n- alpha: Первый. Используй для A.\n- zeta: Последний. Используй для Z."
    assert "ТЕЛО" not in index


def test_empty_and_missing_dirs(tmp_path: Path) -> None:
    registry = SkillRegistry([tmp_path / "nope"])
    assert registry.index_text() is None and registry.names() == []


def test_duplicate_names_first_dir_wins(tmp_path: Path) -> None:
    skill(tmp_path / "a", "same", valid("same", body="из a"))
    skill(tmp_path / "b", "same", valid("same", body="из b"))
    registry = SkillRegistry([tmp_path / "a", tmp_path / "b"])
    assert registry.get("same").body == "из a"  # type: ignore[union-attr]
    assert any("уже загружен" in e for e in registry.errors)


def test_reload_without_restart(base: Path) -> None:
    path = skill(base, "one", valid("one", "Старое описание."))
    registry = SkillRegistry([base])
    assert registry.names() == ["one"]

    skill(base, "two", valid("two"))  # новый навык
    assert registry.names() == ["one", "two"]

    path.write_text(valid("one", "Новое описание."), encoding="utf-8")  # правка существующего
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))  # гарантируем другой mtime
    assert "Новое описание." in (registry.index_text() or "")
    assert registry.refresh() is False  # без изменений не перечитывает


def test_parse_command() -> None:
    assert parse_command("/hello привет") == ("hello", "привет")
    assert parse_command("/hello") == ("hello", "")
    assert parse_command("  /web-research найди\nпро Python") == ("web-research", "найди\nпро Python")
    assert parse_command("привет /hello") is None
    assert parse_command("/Hello") is None


def test_repo_hello_skill() -> None:
    registry = SkillRegistry([ROOT / "skills"])
    hello = registry.get("hello")
    assert hello is not None, registry.errors
    assert hello.description == (
        "Демонстрационный навык: приветствие в стиле пирата. Используй, когда просят поприветствовать по-пиратски."
    )
    assert "капитан" in hello.body


# ---------- load_skill ----------


def ctx(tmp_path: Path) -> ToolContext:
    emit, _ = collect_events()
    return ToolContext(
        user_id="owner", session_id="s", task_id="t", workspace=tmp_path,
        executor=FakeExecutor(), approve=approve_yes, emit=emit,
    )  # fmt: skip


async def test_load_skill_tool(base: Path, tmp_path: Path) -> None:
    skill(base, "pdf", valid("pdf", body="Как работать с PDF"))
    (base / "pdf" / "scripts").mkdir()
    (base / "pdf" / "scripts" / "extract.py").write_text("", encoding="utf-8")
    (base / "pdf" / "forms.md").write_text("", encoding="utf-8")
    skill(base, "hello", valid("hello", body="Йо-хо-хо"))
    tool = LoadSkillTool(SkillRegistry([base]))

    result = await tool.run({"name": "pdf"}, ctx(tmp_path))
    assert result.ok
    assert result.content == (
        "Как работать с PDF\n\nФайлы навыка: forms.md, scripts/extract.py\n"
        "Файлы навыка доступны в песочнице по пути /skills/pdf/ (только чтение)"
    )
    plain = await tool.run({"name": "hello"}, ctx(tmp_path))
    assert "Других файлов в навыке нет." in plain.content

    missing = await tool.run({"name": "nope"}, ctx(tmp_path))
    assert not missing.ok and missing.content == "Навык nope не найден. Доступные: hello, pdf"
    assert tool.spec.read_only


# ---------- Agent: индекс и ручной вызов ----------


async def run(
    tmp_path: Path, base: Path, text: str, script: list[object]
) -> tuple[MockLLMClient, list[Message]]:
    settings = Settings(workspace_root=tmp_path / "ws")
    skills = SkillRegistry([base])
    registry = ToolRegistry()
    registry.register(LoadSkillTool(skills))
    sessions = InMemorySessionStore()
    llm = MockLLMClient(script)  # type: ignore[arg-type]
    agent = Agent(llm, registry, sessions, FakeExecutorFactory(), settings, skills=skills)
    sid = await sessions.create("owner", "cli")
    emit, _ = collect_events()
    await agent.run_task(Task(id="t", user_id="owner", session_id=sid, channel="cli", text=text), emit,
                         approve_yes, asyncio.Event())  # fmt: skip
    return llm, await sessions.load_history(sid)


async def test_manual_invocation_puts_body_before_user(tmp_path: Path, base: Path) -> None:
    skill(base, "hello", valid("hello", "Пират. Используй для приветствий.", "Говори как пират"))
    llm, history = await run(tmp_path, base, "/hello привет", ["Йо-хо-хо!"])
    messages = llm.calls[0][0]
    kinds = [(m.role, m.kind) for m in messages]
    assert kinds[-3:] == [("system", "skill"), ("system", "env"), ("user", "normal")]
    assert "Говори как пират" in (messages[-3].content or "")
    assert messages[-1].content == "привет"  # префикс /hello убран
    assert history[0] == Message(role="user", content="привет")

    index = next(m for m in messages if m.kind == "skill" and (m.content or "").startswith(INDEX_HEADER))
    assert "Говори как пират" not in (index.content or "")  # индекс без тела


async def test_unknown_command_and_plain_text(tmp_path: Path, base: Path) -> None:
    skill(base, "hello", valid("hello", body="Говори как пират"))
    llm, history = await run(tmp_path, base, "/nope что-то", ["Не знаю такой команды"])
    assert history[0].content == "/nope что-то"
    assert not any("Говори как пират" in (m.content or "") for m in llm.calls[0][0])


async def test_model_loads_skill_itself(tmp_path: Path, base: Path) -> None:
    skill(base, "hello", valid("hello", body="Говори как пират"))
    llm, history = await run(tmp_path, base, "поприветствуй меня по-пиратски",
                             [tool_call("load_skill", name="hello"), "Йо-хо-хо, капитан!"])  # fmt: skip
    tool_msg = next(m for m in history if m.role == "tool")
    assert tool_msg.name == "load_skill" and tool_msg.content.startswith("Говори как пират")  # type: ignore[union-attr]
    assert llm.calls[1][0][-1].role == "tool"
