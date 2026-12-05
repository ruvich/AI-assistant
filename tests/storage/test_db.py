import asyncio
import sys
from pathlib import Path

import asyncpg
import pytest

from assistant.config import get_settings
from assistant.storage import db


async def test_migrate_twice(db_pool: asyncpg.Pool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")
    await db_pool.execute("INSERT INTO sessions (id, user_id, channel) VALUES ('s_1', 'owner', 'cli')")
    for _ in range(2):
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "assistant.cli_entry",
            "migrate",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        assert process.returncode == 0, stderr
        assert get_settings().app.name.encode() in stdout
    assert [r["version"] for r in await db_pool.fetch("SELECT version FROM schema_version")] == [1]
    assert await db_pool.fetchval("SELECT id FROM sessions") == "s_1"
    tables = await db_pool.fetch("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
    assert {r["tablename"] for r in tables} == {
        "sessions",
        "messages",
        "tasks",
        "approvals",
        "memories",
        "jobs",
        "schema_version",
    }


async def test_indexes(db_pool: asyncpg.Pool) -> None:
    rows = await db_pool.fetch("SELECT tablename, indexdef FROM pg_indexes WHERE schemaname = 'public'")
    for table, definition in [
        ("sessions", "(user_id, updated_at DESC)"),
        ("messages", "(session_id, id) WHERE (NOT archived)"),
        ("tasks", "(status, created_at)"),
        ("memories", "USING hnsw (embedding vector_cosine_ops)"),
        ("memories", "USING gin (to_tsvector('russian'::regconfig, text))"),
        ("jobs", "(status, next_run_at)"),
    ]:
        assert any(r["tablename"] == table and definition in r["indexdef"] for r in rows), definition


async def test_migration_commits_each_file(
    db_pool: asyncpg.Pool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(db, "MIGRATIONS", tmp_path)
    (tmp_path / "001_old.sql").write_text("SELECT 1 / 0")
    (tmp_path / "notes.sql").write_text("SELECT 1 / 0")
    (tmp_path / "003_bad.sql").write_text("DELETE FROM sessions; SELECT 1 / 0")
    (tmp_path / "002_ok.sql").write_text(
        "INSERT INTO sessions (id, user_id, channel) VALUES ('s_2', 'owner', 'cli')"
    )
    try:
        with pytest.raises(asyncpg.DivisionByZeroError):
            await db.migrate(db_pool)
        assert await db_pool.fetchval("SELECT max(version) FROM schema_version") == 2
        assert await db_pool.fetchval("SELECT id FROM sessions") == "s_2"
    finally:
        await db_pool.execute("DELETE FROM schema_version WHERE version = 2")


async def test_pool_codecs(db_pool: asyncpg.Pool) -> None:
    assert (db_pool.get_min_size(), db_pool.get_max_size()) == (1, 10)
    payload = {"текст": ["пример", True, None, 42]}
    async with db_pool.acquire() as first, db_pool.acquire() as second:
        for conn in (first, second):
            assert await conn.fetchval("SELECT $1::jsonb", payload) == payload
            assert await conn.fetchval("SELECT ($1::vector <=> $2::vector) = 0", [1.0, 0.0], [1.0, 0.0])


async def test_nearest_memory(db_pool: asyncpg.Pool) -> None:
    await db_pool.executemany(
        "INSERT INTO memories (user_id, text, embedding) VALUES ('owner', $1, $2)",
        [("far", [0.0, 1.0] + [0.0] * 1534), ("near", [1.0] + [0.0] * 1535)],
    )
    nearest = await db_pool.fetchval(
        "SELECT text FROM memories ORDER BY embedding <=> $1 LIMIT 1",
        [1.0, 0.1] + [0.0] * 1534,
    )
    assert nearest == "near"


@pytest.mark.parametrize("run", [1, 2])
async def test_isolation_and_cascade(db_pool: asyncpg.Pool, run: int) -> None:
    assert await db_pool.fetchval("SELECT current_database()") == "assistant_test"
    assert await db_pool.fetchval("SELECT count(*) FROM approvals") == 0
    await db_pool.execute(
        "INSERT INTO approvals (id, user_id, summary) VALUES ('a_1', 'owner', $1)", str(run)
    )
    await db_pool.execute("INSERT INTO sessions (id, user_id, channel) VALUES ('s_1', 'owner', 'cli')")
    calls = await db_pool.fetchval(
        "INSERT INTO messages (session_id, role) VALUES ('s_1', 'user') RETURNING tool_calls"
    )
    status = await db_pool.fetchval(
        "INSERT INTO tasks (id, user_id, session_id, channel, text) "
        "VALUES ('t_1', 'owner', 's_1', 'cli', 'hello') RETURNING status"
    )
    assert calls == []
    assert status == "queued"
    await db_pool.execute("DELETE FROM sessions WHERE id = 's_1'")
    assert await db_pool.fetchval("SELECT count(*) FROM messages") == 0
    assert await db_pool.fetchval("SELECT count(*) FROM tasks") == 0


async def test_job_kind(db_pool: asyncpg.Pool) -> None:
    with pytest.raises(asyncpg.CheckViolationError):
        await db_pool.execute(
            "INSERT INTO jobs (id, user_id, kind, payload, next_run_at) "
            "VALUES ('j_1', 'owner', 'unknown', '{}', now())"
        )
