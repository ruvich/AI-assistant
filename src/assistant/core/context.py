"""ContextBuilder: из чего состоит запрос к модели. Базовая версия CORE-03: системный промпт + история.

CORE-05 расширит порядок: system → AGENTS.md → индекс скиллов → история (summary первой) →
env (дата и факты памяти) → последнее user-сообщение.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from zoneinfo import ZoneInfo

from assistant.config import Settings
from assistant.contracts import MemoryItem, Message, Task, utcnow

from .prompts import system_prompt


class ContextBuilder:
    def __init__(self, settings: Settings, now: Callable[[], datetime] = utcnow) -> None:
        self.settings = settings
        self._now = now

    def today(self) -> str:
        """Дата в часовом поясе владельца. Только дата, без времени — чтобы префикс не менялся между шагами."""
        local = self._now().astimezone(ZoneInfo(self.settings.owner.timezone))
        return local.strftime("%Y-%m-%d")

    def system_message(self) -> Message:
        text = system_prompt(self.settings.app.name, self.today(), self.settings.owner.timezone)
        return Message(role="system", content=text)

    def build(
        self,
        task: Task,
        history: list[Message],
        memory_items: list[MemoryItem] | None = None,
        skills_index: str | None = None,
    ) -> list[Message]:
        """Сообщения для модели. memory_items и skills_index начнёт использовать CORE-05/06."""
        return [self.system_message(), *history]
