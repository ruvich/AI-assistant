"""ContextBuilder: из чего и в каком порядке собирается запрос к модели (CORE-05).

Порядок — от самого стабильного к самому изменчивому, чтобы провайдер кэшировал префикс:
  (1) system — системный промпт
  (2) system kind=agents_md — корневой AGENTS.md рабочей папки
  (3) system kind=skill — индекс навыков (CORE-06)
  (4) история сессии, summary первой
  (5) system kind=skill — тело навыка при ручном вызове /<name> (CORE-06), если был;
      system kind=env — текущие дата/время и факты памяти; оба ставятся перед последним user
  (6) последнее user-сообщение (и ответы текущей задачи после него)
Блоки 1–3 и 5 собираются заново при каждом вызове и в БД не пишутся.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from assistant.config import Settings
from assistant.contracts import MemoryItem, Message, Task, utcnow

from . import agents_md
from .prompts import system_prompt

OLD_TOOL_RESULT_LIMIT = 2000  # символов для результатов инструментов старше двух последних шагов
KEEP_FULL_STEPS = 2


def truncate_middle(text: str, limit: int) -> str:
    """Первые 70 % + последние 30 % лимита с маркером посередине."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head
    cut = len(text) - head - tail
    return f"{text[:head]}\n[… обрезано {cut} символов …]\n{text[-tail:] if tail else ''}"


def shrink_old_tool_results(history: list[Message]) -> list[Message]:
    """Результаты инструментов старше двух последних шагов урезаются до 2000 символов (только в контексте, не в БД).
    Шаг — ответ assistant с tool_calls и следующие за ним tool-ответы."""
    step_starts = [i for i, m in enumerate(history) if m.role == "assistant" and m.tool_calls]
    if len(step_starts) <= KEEP_FULL_STEPS:
        return history
    boundary = step_starts[-KEEP_FULL_STEPS]
    return [
        m.model_copy(update={"content": truncate_middle(m.content, OLD_TOOL_RESULT_LIMIT)})
        if i < boundary and m.role == "tool" and m.content and len(m.content) > OLD_TOOL_RESULT_LIMIT
        else m
        for i, m in enumerate(history)
    ]


class ContextBuilder:
    def __init__(self, settings: Settings, now: Callable[[], datetime] = utcnow) -> None:
        self.settings = settings
        self._now = now

    def workspace(self, user_id: str) -> Path:
        return (self.settings.workspace_root / user_id).resolve()

    def system_message(self) -> Message:
        return Message(role="system", content=system_prompt(self.settings.app.name))

    def agents_md_message(self, user_id: str) -> Message | None:
        text = agents_md.load_root(self.workspace(user_id))
        if not text:
            return None
        return Message(role="system", kind="agents_md", content=f"Инструкции проекта (AGENTS.md):\n{text}")

    def env_message(self, memory_items: list[MemoryItem] | None) -> Message:
        tz = self.settings.owner.timezone
        local = self._now().astimezone(ZoneInfo(tz))
        text = f"Сейчас: {local:%Y-%m-%d %H:%M}, {tz}."
        if memory_items:
            facts = "\n".join(f"– {item.text} (id {item.id})" for item in memory_items)
            text += f"\nФакты о владельце из памяти:\n{facts}"
        return Message(role="system", kind="env", content=text)

    def build(
        self,
        task: Task,
        history: list[Message],
        memory_items: list[MemoryItem] | None = None,
        skills_index: str | None = None,
        *,
        pinned_skill: Message | None = None,
    ) -> list[Message]:
        """pinned_skill — тело навыка, вызванного владельцем вручную (/hello …): ставится перед user."""
        history = shrink_old_tool_results(history)
        prefix = [self.system_message()]
        agents = self.agents_md_message(task.user_id)
        if agents:
            prefix.append(agents)
        if skills_index:
            prefix.append(Message(role="system", kind="skill", content=skills_index))

        before_user = (
            [pinned_skill, self.env_message(memory_items)]
            if pinned_skill
            else [self.env_message(memory_items)]
        )
        last_user = next(
            (
                i
                for i in range(len(history) - 1, -1, -1)
                if history[i].role == "user" and history[i].kind == "normal"
            ),
            None,
        )
        if last_user is None:
            return [*prefix, *history, *before_user]
        return [*prefix, *history[:last_user], *before_user, *history[last_user:]]
