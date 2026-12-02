"""Цикл агента с нативным tool calling — реализация AgentRunner.

Шаг цикла: собрать контекст → потоковый вызов модели → если модель позвала инструменты,
выполнить их по порядку и вернуть результаты → повторить. Без tool_calls — финальный ответ.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable
from typing import Any

from assistant.config import Settings
from assistant.contracts import (
    AgentEvent,
    ApproveFn,
    EmitFn,
    EventType,
    ExecutorFactory,
    FinalResult,
    LLMClient,
    LLMDone,
    LLMError,
    LongTermMemory,
    MemoryItem,
    Message,
    SessionStore,
    Task,
    TaskCancelled,
    TextDelta,
    ToolCall,
    ToolContext,
    ToolResult,
    Usage,
)
from assistant.observability.logging import get_logger
from assistant.observability.tracing import span
from assistant.tools.registry import ToolRegistry

from . import agents_md, tokens
from .compaction import compact_history
from .context import ContextBuilder, truncate_middle
from .skills import SkillRegistry, parse_command

log = get_logger(__name__)

PREVIEW_LIMIT = 300
APPROVE_ARGS_LIMIT = 120
DENIED_TEXT = "Владелец отклонил действие. Не повторяй его без новой просьбы."
CANCELLED_TEXT = "Задача отменена владельцем, инструмент не выполнен."


truncate_output = truncate_middle  # обрезка результата инструмента до agent.tool_output_limit


def short_json(args: dict[str, Any], limit: int = APPROVE_ARGS_LIMIT) -> str:
    text = json.dumps(args, ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 1] + "…"


class Agent:
    """AgentRunner: run_task вызывает воркер SRV-03, compact и context_breakdown — HTTP API SRV-04."""

    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        sessions: SessionStore,
        executors: ExecutorFactory,
        settings: Settings,
        memory: LongTermMemory | None = None,
        skills: SkillRegistry | None = None,
        context: ContextBuilder | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.sessions = sessions
        self.executors = executors
        self.settings = settings
        self.memory = memory
        self.skills = skills
        self.context = context or ContextBuilder(settings)
        self.tool_timeout_s: float = settings.sandbox.max_timeout_s + 30
        # Какие вложенные AGENTS.md уже показаны модели — по сессиям; сбрасывается при compaction
        self._agents_md_seen: dict[str, set[str]] = {}

    # ---------- Основной цикл ----------

    async def run_task(
        self, task: Task, emit: EmitFn, approve: ApproveFn, cancel: asyncio.Event
    ) -> FinalResult:
        async def send(type_: EventType, data: dict[str, Any]) -> None:
            await emit(
                AgentEvent(
                    type=type_, user_id=task.user_id, session_id=task.session_id, task_id=task.id, data=data
                )
            )

        max_steps = self.settings.agent.max_steps
        attrs = {"session.id": task.session_id, "user.id": task.user_id, "input.value": task.text}
        async with span("agent.task", "AGENT", attrs) as task_span:
            # Шаг 0: рабочая папка, песочница, контекст инструментов, сохранение user-сообщения
            if cancel.is_set():
                raise TaskCancelled(task.id)
            workspace = (self.settings.workspace_root / task.user_id).resolve()
            workspace.mkdir(parents=True, exist_ok=True)
            executor = await self.executors.for_session(task.user_id, task.session_id)
            ctx = ToolContext(
                user_id=task.user_id,
                session_id=task.session_id,
                task_id=task.id,
                workspace=workspace,
                executor=executor,
                approve=approve,
                emit=emit,
            )
            user_text, pinned_skill = self._manual_skill(task.text)
            await self.sessions.append(task.session_id, [Message(role="user", content=user_text)])
            memory_items = await self._recall(task, user_text)
            seen = self._agents_md_seen.setdefault(task.session_id, set())

            usage = Usage()
            final_text: str | None = None
            step = 0
            while step < max_steps:
                step += 1
                if cancel.is_set():
                    raise TaskCancelled(task.id)
                async with span("agent.step", "CHAIN", {"step": step}):
                    messages = await self._prepare_context(task, user_text, memory_items, pinned_skill, send)
                    done = await self._call_model(task, messages, cancel, send)
                    usage = usage.add(done.usage)
                    reply = done.message.model_copy(update={"role": "assistant", "kind": "normal"})
                    await self.sessions.append(task.session_id, [reply])

                    if not reply.tool_calls:
                        final_text = reply.content or ""
                        break
                    with agents_md.tracking(seen):
                        await self._run_tool_calls(task, reply.tool_calls, ctx, approve, cancel, send)

            if final_text is None:
                final_text = f"Остановлено: достигнут лимит шагов ({max_steps})"
            task_span.set_attribute("output.value", final_text)
            await send("final", {"text": final_text, "usage": usage.model_dump(), "steps": step})
            return FinalResult(text=final_text, usage=usage, steps=step)

    async def _prepare_context(
        self,
        task: Task,
        user_text: str,
        memory_items: list[MemoryItem],
        pinned_skill: Message | None,
        send: Any,
    ) -> list[Message]:
        """Контекст для очередного вызова модели; при превышении порога окна — сначала compaction (CORE-07)."""

        async def build() -> list[Message]:
            history = await self.sessions.load_history(task.session_id)
            return self.context.build(
                task, history, memory_items, self._skills_index(), pinned_skill=pinned_skill
            )

        messages = await build()
        before = tokens.count(messages, self.registry.specs())
        if before <= self._compaction_limit():
            return messages
        compacted = await compact_history(
            self.sessions,
            self.llm,
            task.session_id,
            self.settings.agent.keep_last_messages,
            current_request=user_text,
        )
        if not compacted:
            return messages  # сжимать нечего — идём с тем, что есть
        self.reset_agents_md(task.session_id)
        messages = await build()
        after = tokens.count(messages, self.registry.specs())
        log.info("context.compacted", session_id=task.session_id, before=before, after=after)
        await send(
            "notification",
            {"text": f"Контекст сжат: было {before}, стало {after} токенов", "source": "system"},
        )
        return messages

    def _compaction_limit(self) -> float:
        llm = self.settings.llm
        return llm.compaction_threshold * llm.context_window

    def _manual_skill(self, text: str) -> tuple[str, Message | None]:
        """«/hello привет» и навык hello существует → ("привет", тело навыка kind=skill).
        Иначе текст как есть. Команды каналов (/new, /resume …) сюда не доходят — их обрабатывают каналы."""
        command = parse_command(text)
        get = getattr(self.skills, "get", None)
        if command is None or not callable(get):
            return text, None
        name, rest = command
        skill = get(name)
        if skill is None:
            return text, None
        pinned = Message(
            role="system",
            kind="skill",
            content=f"Владелец вызвал навык {name}. Выполни задачу по этой инструкции:\n{skill.body}",
        )
        return (rest or text), pinned

    async def _recall(self, task: Task, query: str) -> list[MemoryItem]:
        """Факты о владельце для блока env. Память необязательна: сбой не должен ронять задачу."""
        if self.memory is None:
            return []
        try:
            return await self.memory.recall(task.user_id, query, k=self.settings.agent.memory_recall_k)
        except Exception as exc:  # noqa: BLE001
            log.warning("memory.recall_failed", error=f"{type(exc).__name__}: {exc}", task_id=task.id)
            return []

    def _skills_index(self) -> str | None:
        """Индекс навыков (CORE-06); до него — None."""
        index_text = getattr(self.skills, "index_text", None)
        return index_text() if callable(index_text) else None

    def reset_agents_md(self, session_id: str) -> None:
        """После compaction вложенные AGENTS.md снова нужно показать модели: их блоки ушли в конспект.
        Набор очищается на месте — его держит и выполняющаяся задача."""
        seen = self._agents_md_seen.get(session_id)
        if seen is not None:
            seen.clear()

    async def _call_model(
        self, task: Task, messages: list[Message], cancel: asyncio.Event, send: Any
    ) -> LLMDone:
        tools = self.registry.specs() or None
        trace_meta = {"session_id": task.session_id, "task_id": task.id}
        done: LLMDone | None = None
        async for event in self.llm.stream(messages, tools=tools, model="main", trace_meta=trace_meta):
            if cancel.is_set():
                raise TaskCancelled(task.id)
            if isinstance(event, TextDelta):
                await send("text_delta", {"text": event.text})
            else:
                done = event
        if done is None:
            raise LLMError("Модель не вернула финальный ответ")
        return done

    async def _run_tool_calls(
        self,
        task: Task,
        calls: list[ToolCall],
        ctx: ToolContext,
        approve: ApproveFn,
        cancel: asyncio.Event,
        send: Any,
    ) -> None:
        limit = self.settings.agent.tool_output_limit
        for index, call in enumerate(calls):
            if cancel.is_set():
                await self._close_cancelled(task, calls[index:])
                raise TaskCancelled(task.id)
            await send("tool_started", {"call_id": call.id, "name": call.name, "arguments": call.arguments})
            try:
                result = await self._run_tool(call, ctx, approve, cancel)
            except TaskCancelled:
                await self._close_cancelled(task, calls[index:])
                raise
            content = truncate_output(result.content, limit)
            tool_msg = Message(role="tool", tool_call_id=call.id, name=call.name, content=content)
            await self.sessions.append(task.session_id, [tool_msg])
            await send(
                "tool_finished",
                {"call_id": call.id, "name": call.name, "ok": result.ok, "preview": content[:PREVIEW_LIMIT]},
            )

    async def _close_cancelled(self, task: Task, calls: list[ToolCall]) -> None:
        """На каждый tool_call должен быть ответ role=tool, иначе следующий запрос к модели не пройдёт."""
        msgs = [Message(role="tool", tool_call_id=c.id, name=c.name, content=CANCELLED_TEXT) for c in calls]
        if msgs:
            await self.sessions.append(task.session_id, msgs)

    # ---------- Один инструмент ----------

    async def _run_tool(
        self, call: ToolCall, ctx: ToolContext, approve: ApproveFn, cancel: asyncio.Event
    ) -> ToolResult:
        async with span(
            "tool.run", "TOOL", {"name": call.name, "input.value": short_json(call.arguments, 2000)}
        ) as sp:
            result = await self._execute(call, ctx, approve, cancel)
            sp.set_attributes({"ok": result.ok, "output.value": result.content[:PREVIEW_LIMIT]})
            return result

    async def _execute(
        self, call: ToolCall, ctx: ToolContext, approve: ApproveFn, cancel: asyncio.Event
    ) -> ToolResult:
        tool = self.registry.get(call.name)
        if tool is None:
            available = ", ".join(self.registry.names()) or "нет"
            return ToolResult(
                ok=False, content=f"Ошибка: инструмент {call.name} не найден. Доступные: {available}"
            )
        args = call.arguments
        if "__raw__" in args:
            return ToolResult(
                ok=False,
                content="Ошибка: аргументы не являются валидным JSON. Повтори вызов с JSON-объектом.",
            )
        errors = self.registry.validate(call.name, args)
        if errors:
            return ToolResult(ok=False, content=f"Ошибка в аргументах {call.name}: " + "; ".join(errors))

        try:
            if tool.spec.destructive:
                allowed = await self._cancellable(approve(f"{call.name}: {short_json(args)}", args), cancel)
                if not allowed:
                    return ToolResult(ok=False, content=DENIED_TEXT)
            return await self._cancellable(
                asyncio.wait_for(tool.run(args, ctx), timeout=self.tool_timeout_s), cancel
            )
        except TaskCancelled:
            raise
        except TimeoutError:
            return ToolResult(
                ok=False, content=f"Ошибка: TimeoutError: инструмент не ответил за {self.tool_timeout_s:g} с"
            )
        except Exception as exc:  # noqa: BLE001 — по тикету любой сбой инструмента не должен ронять цикл
            return ToolResult(ok=False, content=f"Ошибка: {type(exc).__name__}: {exc}")

    async def _cancellable(self, aw: Awaitable[Any], cancel: asyncio.Event) -> Any:
        """Ждёт aw, но прерывает его, если владелец отменил задачу."""
        job = asyncio.ensure_future(aw)
        stopper = asyncio.ensure_future(cancel.wait())
        try:
            await asyncio.wait({job, stopper}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:  # отменили саму задачу asyncio — не оставляем инструмент работать в фоне
            job.cancel()
            raise
        finally:
            stopper.cancel()
        if job.done():
            return job.result()
        job.cancel()
        raise TaskCancelled()

    # ---------- Для API ----------

    async def _session_context(self, session_id: str) -> list[Message]:
        """Контекст сессии в том виде, в каком его увидела бы модель (для /context и /compact)."""
        info = await self.sessions.get(session_id)
        if info is None:
            raise KeyError(f"Session not found: {session_id}")
        history = await self.sessions.load_history(session_id)
        probe = Task(id="-", user_id=info.user_id, session_id=session_id, channel=info.channel, text="")
        return self.context.build(probe, history, None, self._skills_index())

    async def compact(self, session_id: str) -> dict[str, int]:
        """Ручное сжатие (/compact). Сжимать нечего — before == after. Занятость сессии задачей проверяет API (409)."""
        specs = self.registry.specs()
        before = tokens.count(await self._session_context(session_id), specs)
        if await compact_history(self.sessions, self.llm, session_id, self.settings.agent.keep_last_messages):
            self.reset_agents_md(session_id)
        after = tokens.count(await self._session_context(session_id), specs)
        return {"before": before, "after": after}

    async def context_breakdown(self, session_id: str) -> dict[str, int]:
        """Токены контекста по разделам (tiktoken o200k_base) + total и window."""
        messages = await self._session_context(session_id)
        sections = {"system": [], "agents_md": [], "skills": [], "history": []}  # type: dict[str, list[Message]]
        for i, m in enumerate(messages):
            if i == 0:
                sections["system"].append(m)
            elif m.kind == "agents_md":
                sections["agents_md"].append(m)
            elif m.kind == "skill":
                sections["skills"].append(m)
            else:
                sections["history"].append(m)  # история и блок env
        result = {name: tokens.count(msgs) for name, msgs in sections.items()}
        result["tools"] = tokens.count_tools(self.registry.specs())
        result["total"] = sum(result.values())
        result["window"] = self.settings.llm.context_window
        return result
