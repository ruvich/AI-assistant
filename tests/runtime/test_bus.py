import asyncio
from unittest.mock import AsyncMock

from assistant.contracts import AgentEvent
from assistant.runtime.bus import InProcessEventBus
from assistant.runtime.notifier import Notifier


async def test_broadcast_and_notification():
    bus = InProcessEventBus()
    first, second = bus.subscribe("u"), bus.subscribe("u")
    waits = [asyncio.create_task(anext(stream)) for stream in (first, second)]
    await asyncio.sleep(0)
    await bus.publish(AgentEvent(type="notification", user_id="other"))
    notifier = Notifier(bus)
    sink = AsyncMock()
    notifier.register_sink(sink)
    await notifier.notify("u", "hello")
    a, b = await asyncio.wait_for(asyncio.gather(*waits), 2)
    assert a == b and a.data == {"text": "hello", "source": "reminder"}
    sink.assert_awaited_once_with("u", "hello", "reminder")
    await first.aclose()
    await second.aclose()


async def test_overflow_preserves_control_events():
    bus = InProcessEventBus()
    stream = bus.subscribe("u")
    ready = asyncio.create_task(anext(stream))
    await asyncio.sleep(0)
    start = AgentEvent(type="task_started", user_id="u")
    await bus.publish(start)
    await asyncio.wait_for(ready, 2)
    await bus.publish(start)
    for i in range(1000):
        await bus.publish(AgentEvent(type="text_delta", user_id="u", data={"text": str(i)}))
    await bus.publish(AgentEvent(type="final", user_id="u"))
    async with asyncio.timeout(2):
        events = [await anext(stream) for _ in range(1000)]
    assert events[0] == start
    assert events[1].data["text"] == "2"
    assert events[-1].type == "final"
    await stream.aclose()


async def test_unsubscribe_releases_publisher_when_only_control_events_remain():
    bus = InProcessEventBus()
    stream = bus.subscribe("u")
    event = AgentEvent(type="notification", user_id="u")
    ready = asyncio.create_task(anext(stream))
    await asyncio.sleep(0)
    await bus.publish(event)
    await asyncio.wait_for(ready, 2)
    for _ in range(1000):
        await bus.publish(event)
    blocked = asyncio.create_task(bus.publish(event))
    await asyncio.sleep(0)
    assert not blocked.done()
    await stream.aclose()
    await asyncio.wait_for(blocked, 2)
