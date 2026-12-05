"""Общая история сессий CLI, Telegram и остальных каналов."""

from __future__ import annotations

import asyncpg

from assistant.contracts import Channel, Message, SessionInfo, new_id
from assistant.observability.logging import get_logger

log = get_logger(__name__)

_INSERT = """
    INSERT INTO messages (session_id, role, content, tool_calls, tool_call_id, name, kind)
    VALUES ($1, $2, $3, $4, $5, $6, $7)
"""


def _row(session_id: str, message: Message) -> tuple:
    return (
        session_id,
        message.role,
        message.content,
        [call.model_dump(mode="json") for call in message.tool_calls],
        message.tool_call_id,
        message.name,
        message.kind,
    )


async def _touch(conn: asyncpg.Connection, session_id: str, title: str | None = None) -> None:
    # UPDATE удерживает блокировку сессии до завершения append или compact.
    updated = await conn.fetchval(
        """UPDATE sessions SET updated_at = clock_timestamp(),
               title = CASE WHEN title IS NULL OR title = '' THEN COALESCE($2, title) ELSE title END
           WHERE id = $1 RETURNING id""",
        session_id,
        title,
    )
    if updated is None:
        raise KeyError(session_id)


class PgSessionStore:
    def __init__(self, pool: asyncpg.Pool):
        self.pool = pool

    async def create(self, user_id: str, channel: Channel, title: str | None = None) -> str:
        sid = new_id("s")
        await self.pool.execute(
            "INSERT INTO sessions (id, user_id, channel, title) VALUES ($1, $2, $3, $4)",
            sid,
            user_id,
            channel,
            title,
        )
        return sid

    async def get(self, session_id: str) -> SessionInfo | None:
        row = await self.pool.fetchrow("SELECT * FROM sessions WHERE id = $1", session_id)
        return SessionInfo(**row) if row else None

    async def list(self, user_id: str, limit: int = 20) -> list[SessionInfo]:
        rows = await self.pool.fetch(
            "SELECT * FROM sessions WHERE user_id = $1 ORDER BY updated_at DESC, id DESC LIMIT $2",
            user_id,
            limit,
        )
        return [SessionInfo(**row) for row in rows]

    async def latest(self, user_id: str) -> SessionInfo | None:
        sessions = await self.list(user_id, limit=1)
        return sessions[0] if sessions else None

    async def set_title(self, session_id: str, title: str) -> None:
        updated = await self.pool.fetchval(
            "UPDATE sessions SET title = $2, updated_at = clock_timestamp() WHERE id = $1 RETURNING id",
            session_id,
            title,
        )
        if updated is None:
            raise KeyError(session_id)

    async def load_history(self, session_id: str) -> list[Message]:
        rows = await self.pool.fetch(
            """SELECT role, content, tool_calls, tool_call_id, name, kind
               FROM messages WHERE session_id = $1 AND NOT archived
               ORDER BY (kind <> 'summary'), id""",
            session_id,
        )
        if not rows and await self.get(session_id) is None:
            raise KeyError(session_id)
        return [Message(**row) for row in rows]

    async def append(self, session_id: str, messages: list[Message]) -> None:
        rows = []
        title = None
        has_summary = False
        for message in messages:
            if message.kind not in ("normal", "summary"):
                log.warning("session_message_skipped", session_id=session_id, kind=message.kind)
                continue
            if message.kind == "summary":
                has_summary = True
            elif title is None and message.role == "user" and message.content:
                title = message.content[:60]
            rows.append(_row(session_id, message))
        async with self.pool.acquire() as conn, conn.transaction():
            await _touch(conn, session_id, title)
            await conn.executemany(_INSERT, rows)
            if has_summary:
                await conn.execute(
                    """UPDATE messages SET archived = true WHERE session_id = $1
                       AND kind = 'summary' AND NOT archived AND id < (
                           SELECT max(id) FROM messages
                           WHERE session_id = $1 AND kind = 'summary' AND NOT archived
                       )""",
                    session_id,
                )

    async def compact(self, session_id: str, summary: Message, keep_from_index: int) -> None:
        if summary.kind != "summary":
            raise ValueError("Для сжатия требуется сообщение kind='summary'")
        async with self.pool.acquire() as conn, conn.transaction():
            await _touch(conn, session_id)
            await conn.execute(
                """UPDATE messages SET archived = true
                   WHERE session_id = $1 AND NOT archived AND (
                       kind = 'summary' OR id IN (
                           SELECT id FROM messages WHERE session_id = $1 AND NOT archived
                           ORDER BY (kind <> 'summary'), id LIMIT $2
                       )
                   )""",
                session_id,
                keep_from_index,
            )
            await conn.execute(_INSERT, *_row(session_id, summary))
