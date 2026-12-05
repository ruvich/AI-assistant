import asyncio

from assistant.runtime.approvals import PgApprovalService
from assistant.runtime.bus import InProcessEventBus


async def test_first_resolution_wins(db_pool):
    bus = InProcessEventBus()
    service = PgApprovalService(db_pool, bus)
    stream = bus.subscribe("u")
    async with asyncio.timeout(3):
        pending = asyncio.create_task(service.request("u", "t", "confirm", {"action": "test"}))
        event = await anext(stream)
        assert event.type == "approval_request" and event.task_id == "t"
        key = event.data["request_id"]
        assert await service.resolve(key, True, "telegram")
        assert not await service.resolve(key, False, "cli")
        assert await pending
        assert (await anext(stream)).data == {"request_id": key, "allowed": True, "by": "telegram"}
        assert await db_pool.fetchval("SELECT status FROM approvals") == "allowed"
    await stream.aclose()


async def test_timeout_denies_and_publishes(db_pool):
    bus = InProcessEventBus()
    service = PgApprovalService(db_pool, bus)
    stream = bus.subscribe("u")
    async with asyncio.timeout(3):
        pending = asyncio.create_task(service.request("u", "t", "confirm", {}, timeout_s=0))
        key = (await anext(stream)).data["request_id"]
        assert not await pending
        resolved = await anext(stream)
        assert resolved.type == "approval_resolved"
        assert resolved.data == {"request_id": key, "allowed": False, "by": "timeout"}
        assert not await service.resolve(key, True, "cli")
        assert await db_pool.fetchval("SELECT status FROM approvals") == "timeout"
    await stream.aclose()
