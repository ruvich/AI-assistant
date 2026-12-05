"""Уведомления для подписчиков и подключённых каналов."""

import asyncio
from collections.abc import Awaitable, Callable

from assistant.contracts import AgentEvent, EventBus

Sink = Callable[[str, str, str], Awaitable[None]]


class Notifier:
    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self._sinks: list[Sink] = []

    def register_sink(self, sink: Sink) -> None:
        self._sinks.append(sink)

    async def notify(self, user_id: str, text: str, source: str = "reminder") -> None:
        await self.bus.publish(
            AgentEvent(type="notification", user_id=user_id, data={"text": text, "source": source})
        )
        await asyncio.gather(*(sink(user_id, text, source) for sink in self._sinks))
