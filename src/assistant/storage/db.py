"""Пул PostgreSQL и последовательное применение нумерованных SQL-миграций."""

import json
from pathlib import Path

import asyncpg
from pgvector.asyncpg import register_vector

from assistant.config import Settings

MIGRATIONS = Path(__file__).with_name("migrations")


async def _init_connection(conn: asyncpg.Connection) -> None:
    # На пустой БД первое соединение открывается до выполнения 001_init.sql.
    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    await register_vector(conn)
    await conn.set_type_codec("jsonb", schema="pg_catalog", encoder=json.dumps, decoder=json.loads)


async def create_pool(settings: Settings) -> asyncpg.Pool:
    return await asyncpg.create_pool(
        settings.secret("DATABASE_URL"),
        min_size=1,
        max_size=10,
        init=_init_connection,
        server_settings={"timezone": "UTC"},
    )


async def migrate(pool: asyncpg.Pool) -> int:
    """Применить новые миграции и вернуть текущую версию схемы."""
    async with pool.acquire() as conn:
        await conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INT PRIMARY KEY)")
        current = await conn.fetchval("SELECT COALESCE(max(version), 0) FROM schema_version")
        for path in sorted(MIGRATIONS.glob("[0-9][0-9][0-9]_*.sql")):
            version = int(path.name[:3])
            if version <= current:
                continue
            async with conn.transaction():
                await conn.execute(path.read_text(encoding="utf-8"))
                await conn.execute("INSERT INTO schema_version (version) VALUES ($1)", version)
            current = version
        return current
