"""Изолированная PostgreSQL для тестов, которым нужна фикстура db_pool."""

from collections.abc import AsyncIterator
from urllib.parse import urlsplit

import asyncpg
import pytest
import pytest_asyncio
from pydantic import SecretStr

from assistant.config import get_settings
from assistant.storage.db import create_pool, migrate


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def _test_database() -> AsyncIterator[SecretStr]:
    try:
        dsn = get_settings().secret("DATABASE_URL")
    except RuntimeError:
        pytest.skip("Для тестов PostgreSQL задайте DATABASE_URL")

    admin = await asyncpg.connect(dsn, database="postgres")
    try:
        # Удаляем только БД, которую создали сами в этой сессии.
        await admin.execute("CREATE DATABASE assistant_test")
        try:
            # pytest показывает аргументы фикстур при ошибках.
            yield SecretStr(urlsplit(dsn)._replace(path="/assistant_test").geturl())
        finally:
            await admin.execute("DROP DATABASE assistant_test")
    finally:
        await admin.close()


@pytest_asyncio.fixture
async def db_pool(_test_database: SecretStr, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[asyncpg.Pool]:
    # У каждого теста свой цикл asyncio. Дочерние процессы CLI тоже используют тестовую БД.
    monkeypatch.setenv("DATABASE_URL", _test_database.get_secret_value())
    pool = await create_pool(get_settings())
    try:
        if await pool.fetchval("SELECT current_database()") != "assistant_test":
            raise RuntimeError("Очистка разрешена только в assistant_test")
        await migrate(pool)
        await pool.execute("TRUNCATE sessions, messages, tasks, approvals, memories, jobs RESTART IDENTITY")
        yield pool
    finally:
        await pool.close()
