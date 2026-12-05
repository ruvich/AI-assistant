import asyncpg
import pytest

from assistant.contracts import Message, ToolCall
from assistant.storage.sessions import PgSessionStore


async def test_history_round_trip(db_pool):
    store = PgSessionStore(db_pool)
    sid = await store.create("owner", "cli")
    call = ToolCall(id="a", name="search", arguments={"q": "тест", "items": [1, None]}, raw_arguments="{}")
    messages = [
        Message(role="user", content="я" * 70),
        Message(role="assistant", tool_calls=[call]),
        Message(role="tool", tool_call_id="a", name="search", content="ответ"),
    ]
    await store.append(sid, [Message(role="system", kind="skill", content="private"), *messages])
    assert await PgSessionStore(db_pool).load_history(sid) == messages
    assert (await store.get(sid)).title == "я" * 60


async def test_sessions_across_channels(db_pool):
    store = PgSessionStore(db_pool)
    assert await store.latest("owner") is None
    a = await store.create("owner", "cli", "Первая")
    b = await store.create("owner", "telegram")
    before = await store.get(a)
    assert (await store.latest("owner")).id == b
    await store.append(a, [Message(role="user", content="новое")])
    await store.create("other", "api")
    latest = await store.latest("owner")
    assert latest.id == a and latest.title == "Первая" and latest.updated_at > before.updated_at
    assert [s.id for s in await store.list("owner")] == [a, b]
    await store.set_title(b, "Название")
    assert [s.title for s in await store.list("owner", 1)] == ["Название"]
    assert await store.get("missing") is None
    with pytest.raises(KeyError):
        await store.load_history("missing")


async def test_append_keeps_only_latest_summary_active(db_pool):
    store = PgSessionStore(db_pool)
    sid = await store.create("owner", "cli")
    first = Message(role="user", kind="summary", content="первая")
    last = Message(role="user", kind="summary", content="последняя")
    question = Message(role="user", content="вопрос")
    await store.append(sid, [first, question, last])
    assert await store.load_history(sid) == [last, question]
    assert (await store.get(sid)).title == "вопрос"


async def test_compact_twice(db_pool):
    store = PgSessionStore(db_pool)
    sid = await store.create("owner", "cli")
    history = [Message(role="user", content=str(i)) for i in range(4)]
    await store.append(sid, history)
    one = Message(role="system", kind="summary", content="первая")
    two = Message(role="system", kind="summary", content="вторая")
    await store.compact(sid, one, 2)
    assert await store.load_history(sid) == [one, *history[2:]]
    await store.compact(sid, two, 2)
    assert await store.load_history(sid) == [two, history[-1]]
    assert await db_pool.fetchval("SELECT count(*) FROM messages WHERE archived") == 4


async def test_failed_compact_preserves_history(db_pool):
    store = PgSessionStore(db_pool)
    sid = await store.create("owner", "cli")
    history = [Message(role="user", content="важное")]
    await store.append(sid, history)
    await db_pool.execute("ALTER TABLE messages ADD CONSTRAINT reject_summary CHECK (kind <> 'summary')")
    try:
        with pytest.raises(asyncpg.CheckViolationError):
            await store.compact(sid, Message(role="system", kind="summary"), 1)
        assert await store.load_history(sid) == history
    finally:
        await db_pool.execute("ALTER TABLE messages DROP CONSTRAINT reject_summary")
