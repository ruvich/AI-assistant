"""Рассылка событий по пользователям внутри одного процесса."""

import asyncio
from collections.abc import AsyncIterator

from assistant.contracts import AgentEvent


class _Subscriber:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[AgentEvent] = asyncio.Queue(maxsize=1000)
        self.space = asyncio.Event()
        self.closed = False

    def discard_delta(self) -> bool:
        # Восстанавливаем исходный порядок без обращения к внутренностям asyncio.Queue.
        dropped = False
        for _ in range(self.queue.qsize()):
            event = self.queue.get_nowait()
            self.queue.task_done()
            if not dropped and event.type == "text_delta":
                dropped = True
            else:
                self.queue.put_nowait(event)
        return dropped

    async def send(self, event: AgentEvent) -> None:
        while not self.closed:
            if not self.queue.full() or self.discard_delta():
                self.queue.put_nowait(event)
                return
            if event.type == "text_delta":
                return
            self.space.clear()
            await self.space.wait()


class InProcessEventBus:
    def __init__(self) -> None:
        self._users: dict[str, set[_Subscriber]] = {}

    async def publish(self, event: AgentEvent) -> None:
        subscribers = tuple(self._users.get(event.user_id, ()))
        if subscribers:
            await asyncio.gather(*(sub.send(event) for sub in subscribers))

    async def subscribe(self, user_id: str) -> AsyncIterator[AgentEvent]:
        sub = _Subscriber()
        group = self._users.setdefault(user_id, set())
        group.add(sub)
        try:
            while True:
                event = await sub.queue.get()
                sub.queue.task_done()
                sub.space.set()
                yield event
        finally:
            group.remove(sub)
            if not group:
                del self._users[user_id]
            sub.closed = True
            sub.space.set()
