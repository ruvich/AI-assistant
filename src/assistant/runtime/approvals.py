"""Подтверждения из любого канала. Первое решение фиксируется в PostgreSQL."""

import asyncio
from typing import Any

import asyncpg

from assistant.contracts import AgentEvent, EventBus, new_id


class PgApprovalService:
    def __init__(self, pool: asyncpg.Pool, bus: EventBus) -> None:
        self.pool = pool
        self.bus = bus
        self._pending: dict[str, asyncio.Future[bool]] = {}

    async def request(
        self, user_id: str, task_id: str, summary: str, details: dict[str, Any], timeout_s: int = 300
    ) -> bool:
        key = new_id("a")
        future = asyncio.get_running_loop().create_future()
        self._pending[key] = future
        try:
            session_id = await self.pool.fetchval(
                """INSERT INTO approvals (id,user_id,task_id,summary,details)
                   VALUES ($1,$2,$3,$4,$5)
                   RETURNING (SELECT session_id FROM tasks WHERE id=$3)""",
                key,
                user_id,
                task_id,
                summary,
                details,
            )
            await self.bus.publish(
                AgentEvent(
                    type="approval_request",
                    user_id=user_id,
                    task_id=task_id,
                    session_id=session_id,
                    data={"request_id": key, "summary": summary, "details": details},
                )
            )
            try:
                return await asyncio.wait_for(asyncio.shield(future), timeout_s)
            except TimeoutError:
                if await self.resolve(key, False, "timeout"):
                    return False
                # Ответ мог выиграть UPDATE одновременно с таймаутом.
                return await self.pool.fetchval("SELECT status FROM approvals WHERE id=$1", key) == "allowed"
        except asyncio.CancelledError:
            await self.resolve(key, False, "timeout")
            raise
        finally:
            self._pending.pop(key, None)

    async def resolve(self, request_id: str, allowed: bool, by: str) -> bool:
        if by == "timeout":
            allowed = False
        status = "timeout" if by == "timeout" else ("allowed" if allowed else "denied")
        row = await self.pool.fetchrow(
            """UPDATE approvals SET status=$2,resolved_by=$3,resolved_at=now()
               WHERE id=$1 AND status='pending'
               RETURNING user_id,task_id,(SELECT session_id FROM tasks WHERE id=approvals.task_id) AS session_id""",
            request_id,
            status,
            by,
        )
        if row is None:
            return False
        future = self._pending.get(request_id)
        if future is not None and not future.done():
            future.set_result(allowed)
        await self.bus.publish(
            AgentEvent(
                type="approval_resolved",
                **row,
                data={"request_id": request_id, "allowed": allowed, "by": by},
            )
        )
        return True
