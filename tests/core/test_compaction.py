from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

from assistant.config import AgentCfg, LlmCfg, Settings
from assistant.contracts import LLMDone, Message, Task, ToolCall, ToolSpec
from assistant.core import tokens
from assistant.core.agent import Agent
from assistant.core.compaction import SUMMARY_PREFIX, SUMMARY_PROMPT, compact_history, find_cut
from assistant.core.context import ContextBuilder, shrink_old_tool_results
from assistant.llm.mock import MockLLMClient, text_reply, tool_call
from assistant.tools.registry import ToolRegistry
from tests.fakes import EchoTool, FakeExecutorFactory, InMemorySessionStore, approve_yes, collect_events

# ---------- Хелперы ----------


class SplitLLM(MockLLMClient):
    """stream идёт по сценарию, а complete (суммаризация) отвечает всегда одинаково и сценарий не тратит:
    в длинной задаче заранее неизвестно, на каком шаге случится compaction."""

    def __init__(self, script: list[Any], summary: str = "Владелец просил сделать много шагов.") -> None:
        super().__init__(script)
        self.summary = summary
        self.complete_calls: list[tuple[list[Message], str]] = []

    async def complete(
        self, messages: list[Message], tools: Any = None, model: str = "cheap", trace_meta: Any = None
    ) -> LLMDone:
        self.complete_calls.append(([m.model_copy() for m in messages], model))
        return text_reply(self.summary)


def u(text: str) -> Message:
    return Message(role="user", content=text)


def a(text: str) -> Message:
    return Message(role="assistant", content=text)


def a_call(call_id: str, text: str = "x") -> Message:
    return Message(role="assistant", tool_calls=[ToolCall(id=call_id, name="echo", arguments={"text": text})])


def t(call_id: str, text: str = "ok") -> Message:
    return Message(role="tool", tool_call_id=call_id, name="echo", content=text)


def long_text(i: int, n: int = 400) -> str:
    return (f"Сообщение {i}: " + "длинный текст про проект и планы владельца " * 20)[:n]


def sixty_messages() -> list[Message]:
    """15 раундов по 4 сообщения: вопрос, вызов инструмента, его результат, ответ."""
    out: list[Message] = []
    for r in range(15):
        out += [u(long_text(4 * r)), a_call(f"c{r}", long_text(4 * r + 1)), t(f"c{r}", long_text(4 * r + 2)),
                a(long_text(4 * r + 3))]  # fmt: skip
    return out


def assert_pairs_intact(history: list[Message]) -> None:
    """У каждого tool-ответа есть его assistant.tool_calls выше, и у каждого tool_call есть ответ."""
    declared: set[str] = set()
    answered: set[str] = set()
    for m in history:
        if m.role == "assistant":
            declared |= {c.id for c in m.tool_calls}
        if m.role == "tool":
            assert m.tool_call_id in declared, f"tool-ответ {m.tool_call_id} без вызова"
            answered.add(m.tool_call_id or "")
    assert declared == answered, f"вызовы без ответов: {declared - answered}"


class Setup:
    def __init__(
        self, tmp_path: Path, script: list[Any], window: int = 4000, keep_last: int = 8, max_steps: int = 30
    ):
        self.settings = Settings(
            llm=LlmCfg(context_window=window, compaction_threshold=0.75),
            agent=AgentCfg(keep_last_messages=keep_last, max_steps=max_steps),
            workspace_root=tmp_path / "ws",
        )
        self.llm = SplitLLM(script)
        self.registry = ToolRegistry()
        self.registry.register(EchoTool())
        self.sessions = InMemorySessionStore()
        self.agent = Agent(self.llm, self.registry, self.sessions, FakeExecutorFactory(), self.settings)
        self.emit, self.events = collect_events()

    @property
    def limit(self) -> float:
        return self.settings.llm.compaction_threshold * self.settings.llm.context_window

    async def run(self, sid: str, text: str) -> Any:
        task = Task(id="t_1", user_id="owner", session_id=sid, channel="cli", text=text)
        return await self.agent.run_task(task, self.emit, approve_yes, asyncio.Event())

    def notifications(self) -> list[str]:
        return [e.data["text"] for e in self.events if e.type == "notification"]


# ---------- tokens ----------


def test_token_count() -> None:
    assert tokens.encoder() is tokens.encoder()  # кэш
    assert tokens.count([]) == 0
    one = tokens.count([u("Привет, как дела?")])
    assert one == 4 + tokens.count_text("Привет, как дела?")
    with_call = tokens.count([a_call("c1", "длинный аргумент")])
    assert with_call > 4  # json(tool_calls) учитывается, хотя content пуст
    spec = ToolSpec(
        name="echo", description="Повторяет текст", parameters={"type": "object", "properties": {}}
    )
    assert tokens.count([u("x")], [spec]) == tokens.count([u("x")]) + tokens.count_tools([spec])
    assert tokens.count_text("<|endoftext|>") > 0  # спецтокены в тексте не роняют подсчёт


# ---------- find_cut ----------


def test_find_cut_moves_back_to_user() -> None:
    history = [u("1"), a_call("c1"), t("c1"), a("2"), u("3"), a_call("c2"), t("c2"), t("c2b"), a("4")]
    # keep_last=3 → старт на индексе 6 (tool) → назад до user на индексе 4
    assert find_cut(history, 3) == 4
    assert find_cut(history, 8) == 1  # user-границы нет — запасная граница перед ответом assistant
    assert find_cut(history, 9) == 0  # хранить нужно всё — сжимать нечего
    assert find_cut(history[:2], 8) == 0


def test_find_cut_keeps_previous_summary_alone() -> None:
    summary = Message(role="user", kind="summary", content=SUMMARY_PREFIX + "старое")
    history = [summary, u("1"), a("2"), u("3"), a("4")]
    assert find_cut(history, 2) == 3  # сжимаются summary + первые сообщения
    assert (
        find_cut([summary, a("x"), a("y")], 1) == 2
    )  # summary не сжимается сама по себе, граница перед assistant


def test_find_cut_single_long_task_uses_assistant_boundary() -> None:
    history = [u("сделай 10 шагов")]
    for i in range(10):
        history += [a_call(f"c{i}"), t(f"c{i}")]
    cut = find_cut(history, 4)
    assert cut > 0 and history[cut].role == "assistant"
    assert_pairs_intact(history[cut:])


# ---------- Проверка из тикета: 60 сообщений, окно 4000 ----------


async def test_sixty_messages_trigger_compaction(tmp_path: Path) -> None:
    s = Setup(tmp_path, ["Готово"])
    sid = await s.sessions.create("owner", "cli")
    await s.sessions.append(sid, sixty_messages())
    assert (await s.agent.context_breakdown(sid))["total"] > s.limit  # до задачи окно уже переполнено

    result = await s.run(sid, "Что мы обсуждали?")
    assert result.text == "Готово"

    # уведомление о сжатии с числами «было → стало»
    (note,) = s.notifications()
    before, after = map(int, re.fullmatch(r"Контекст сжат: было (\d+), стало (\d+) токенов", note).groups())  # type: ignore[union-attr]
    assert before > s.limit > after

    # суммаризация — дешёвой моделью, с промптом из тикета и текстом старой истории
    (summary_request, model), *_ = s.llm.complete_calls
    assert model == "cheap"
    assert summary_request[0].content == SUMMARY_PROMPT
    assert "Владелец: Сообщение 0:" in (summary_request[1].content or "")

    history = await s.sessions.load_history(sid)
    assert history[0].kind == "summary" and (history[0].content or "").startswith(SUMMARY_PREFIX)
    assert sum(m.kind == "summary" for m in history) == 1
    assert_pairs_intact(history)
    assert len(history) < 20

    breakdown = await s.agent.context_breakdown(sid)
    assert breakdown["total"] < s.limit
    assert breakdown["window"] == 4000


async def test_no_compaction_below_threshold(tmp_path: Path) -> None:
    s = Setup(tmp_path, ["Ок"], window=128000)
    sid = await s.sessions.create("owner", "cli")
    await s.sessions.append(sid, sixty_messages())
    await s.run(sid, "Привет")
    assert s.notifications() == [] and s.llm.complete_calls == []


# ---------- Ручной /compact ----------


async def test_manual_compact_returns_before_after(tmp_path: Path) -> None:
    s = Setup(tmp_path, [], window=128000)
    sid = await s.sessions.create("owner", "cli")
    await s.sessions.append(sid, sixty_messages())
    first = await s.agent.compact(sid)
    assert first["before"] > first["after"] > 0
    second = await s.agent.compact(sid)  # уже сжато — сжимать нечего
    assert second["before"] == second["after"] == first["after"]
    assert len(s.llm.complete_calls) == 1


async def test_compaction_resets_nested_agents_md(tmp_path: Path) -> None:
    s = Setup(tmp_path, [], window=128000)
    sid = await s.sessions.create("owner", "cli")
    await s.sessions.append(sid, sixty_messages())
    s.agent._agents_md_seen[sid] = {"sub/AGENTS.md"}
    await s.agent.compact(sid)
    assert s.agent._agents_md_seen[sid] == set()


async def test_current_request_survives_compaction(tmp_path: Path) -> None:
    sessions = InMemorySessionStore()
    sid = await sessions.create("owner", "cli")
    history = [u("сделай большой отчёт")]
    for i in range(10):
        history += [a_call(f"c{i}"), t(f"c{i}")]
    await sessions.append(sid, history)
    assert await compact_history(
        sessions, SplitLLM([]), sid, keep_last=4, current_request="сделай большой отчёт"
    )
    summary = (await sessions.load_history(sid))[0]
    assert "Текущий запрос владельца (выполняется сейчас): сделай большой отчёт" in (summary.content or "")


# ---------- Урезание старых результатов инструментов ----------


def test_old_tool_results_shrunk_in_context_only() -> None:
    big = "Б" * 5000
    history = [u("go")]
    for i in range(4):
        history += [a_call(f"c{i}"), t(f"c{i}", big)]
    shrunk = shrink_old_tool_results(history)
    lengths = [len(m.content or "") for m in shrunk if m.role == "tool"]
    assert lengths[0] < 2100 and lengths[1] < 2100  # шаги 1–2: старше двух последних
    assert lengths[2] == lengths[3] == 5000  # два последних шага — полностью
    assert "[… обрезано" in (shrunk[2].content or "")
    assert history[2].content == big  # исходные сообщения не меняются (в БД тоже)


async def test_builder_applies_shrinking(tmp_path: Path) -> None:
    builder = ContextBuilder(Settings(workspace_root=tmp_path))
    history = [u("go")]
    for i in range(3):
        history += [a_call(f"c{i}"), t(f"c{i}", "Б" * 5000)]
    messages = builder.build(Task(id="t", user_id="owner", session_id="s", channel="cli", text="go"), history)
    tool_lengths = [len(m.content or "") for m in messages if m.role == "tool"]
    assert tool_lengths[0] < 2100 and tool_lengths[1:] == [5000, 5000]


# ---------- Длинная задача: сжатие посреди выполнения ----------


async def test_long_task_compacts_midway(tmp_path: Path) -> None:
    steps = [tool_call("echo", text=f"шаг {i}: " + "результат " * 150) for i in range(24)]
    s = Setup(tmp_path, [*steps, "Все шаги выполнены"], window=6000, keep_last=6)
    sid = await s.sessions.create("owner", "cli")
    result = await s.run(sid, "Выполни 24 шага и отчитайся")

    assert result.text == "Все шаги выполнены" and result.steps == 25
    assert len(s.notifications()) >= 2  # сжатие сработало несколько раз по ходу задачи
    for messages, _tools in s.llm.calls:  # ни один запрос к модели не превысил окно
        assert tokens.count(messages, s.registry.specs()) <= s.settings.llm.context_window
    history = await s.sessions.load_history(sid)
    assert_pairs_intact(history)
    assert "Выполни 24 шага и отчитайся" in (history[0].content or "")  # просьба не потерялась
