import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from assistant.contracts import Message
from assistant.llm.mock import MockLLMClient
from assistant.storage import memory
from assistant.storage.sessions import PgSessionStore
from assistant.tools.memory_tools import ForgetTool, RecallTool, RememberTool
from assistant.tools.registry import ToolRegistry


def vector(x, y=0):
    return [float(x), float(y)] + [0.0] * 1534


async def test_similar_facts_update_atomically_and_are_private(db_pool):
    llm = MockLLMClient([])
    llm.embed = AsyncMock(side_effect=lambda texts: [vector(1, 0.1 if texts[0] == "новое" else 0)])
    store = memory.PgLongTermMemory(db_pool, llm)
    ids = await asyncio.gather(*(store.remember("a", "старое") for _ in range(4)))
    assert len(set(ids)) == 1
    key = await store.remember("a", "новое", ["учёба"])
    assert key == ids[0]
    other = await store.remember("b", "новое")
    assert other != key
    items = await store.recall("a", "новое")
    assert [(m.id, m.text, m.tags) for m in items] == [(key, "новое", ["учёба"])]
    assert not await store.forget("b", key)
    assert await store.forget("a", key)
    assert not await store.forget("a", key)
    assert await store.recall("a", "новое") == []


async def test_different_facts_remain_separate(db_pool):
    llm = MockLLMClient([])
    llm.embed = AsyncMock(side_effect=[[vector(1)], [vector(0.91, 0.415)]])
    store = memory.PgLongTermMemory(db_pool, llm)
    assert await store.remember("a", "первое") != await store.remember("a", "второе")


async def test_exact_threshold_is_not_a_duplicate(db_pool):
    # Длина второго вектора равна 25, косинус равен 23/25.
    llm = MockLLMClient([])
    llm.embed = AsyncMock(side_effect=[[vector(1)], [[23, 8, 4, 4] + [0] * 1532]])
    store = memory.PgLongTermMemory(db_pool, llm)
    assert await store.remember("a", "первое") != await store.remember("a", "второе")


async def test_rrf_combines_russian_search_and_top_twenty(db_pool):
    llm = MockLLMClient([])
    llm.embed = AsyncMock(return_value=[vector(1)])
    store = memory.PgLongTermMemory(db_pool, llm)
    await db_pool.executemany(
        "INSERT INTO memories(user_id,text,embedding) VALUES ('a',$1,$2)",
        [("чай", vector(1)), ("книга", vector(1, 0.1))]
        + [(f"другое {i}", vector(1, i + 1)) for i in range(20)]
        + [("книгами", vector(-1))],
    )
    items = await store.recall("a", "книги", 40)
    assert len(items) == 21
    assert items[0].text == "книга"
    assert items[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert next(m.score for m in items if m.text == "книгами") == pytest.approx(1 / 62)
    assert [m.text for m in await store.recall("a", "книги", 1)] == ["книга"]


async def test_extract_limits_source_and_secrets(db_pool, monkeypatch):
    monkeypatch.setenv("ASSISTANT_API_TOKEN", "private-test-value")
    facts = [{"text": "пароль: unsafe", "tags": []}, {"text": "private-test-value", "tags": []}]
    facts.extend({"text": f"проект{i}", "tags": ["учёба"]} for i in range(7))
    llm = MockLLMClient([json.dumps({"facts": facts})])
    store = memory.PgLongTermMemory(db_pool, llm)
    sessions = PgSessionStore(db_pool)
    sid = await sessions.create("a", "telegram")
    await sessions.append(
        sid,
        [Message(role="user", content=f"строка-{i:02}") for i in range(20)]
        + [Message(role="user", content="private-test-value")],
    )
    assert await store.extract_from_session("other", sid) == 0
    assert await store.extract_from_session("a", sid) == 5
    assert llm.models == ["cheap"]
    prompt = str(llm.calls[0][0])
    assert "строка-00" not in prompt and "строка-01" in prompt and "строка-19" in prompt
    assert "private-test-value" not in prompt
    assert len(llm.embed_calls) == 5
    rows = await db_pool.fetch("SELECT * FROM memories ORDER BY id")
    assert [r["text"] for r in rows] == [f"проект{i}" for i in range(5)]
    assert all(r["source_session"] == sid and r["user_id"] == "a" and r["tags"] == ["учёба"] for r in rows)


@pytest.mark.parametrize("bad", ["not-json-private", '{"facts":"wrong"}', '{"facts":[{"text":7}]}'])
async def test_bad_extraction_is_logged_without_payload(db_pool, monkeypatch, bad):
    logger = Mock()
    monkeypatch.setattr(memory, "log", logger)
    llm = MockLLMClient([bad])
    sessions = PgSessionStore(db_pool)
    sid = await sessions.create("owner", "cli")
    await sessions.append(sid, [Message(role="user", content="привет")])
    assert await memory.PgLongTermMemory(db_pool, llm).extract_from_session("owner", sid) == 0
    assert logger.warning.called and bad not in str(logger.warning.call_args)
    assert not llm.embed_calls


async def test_extraction_budget_includes_updates(db_pool):
    facts = [{"text": "кофе" + "!" * i, "tags": []} for i in range(9)]
    llm = MockLLMClient([json.dumps({"facts": facts})])
    sessions = PgSessionStore(db_pool)
    sid = await sessions.create("owner", "cli")
    await sessions.append(sid, [Message(role="user", content="кофе")])
    assert await memory.PgLongTermMemory(db_pool, llm).extract_from_session("owner", sid) == 1
    assert len(llm.embed_calls) == 5


async def test_tools_and_approval_flags(db_pool):
    store = memory.PgLongTermMemory(db_pool, MockLLMClient([]))
    registry = ToolRegistry()
    for tool in (RememberTool(store), RecallTool(store), ForgetTool(store)):
        registry.register(tool)
    assert registry.get("forget").spec.destructive
    assert registry.get("recall").spec.read_only
    assert registry.validate("forget", {"memory_id": "bad"})
    assert registry.validate("remember", {"text": "fact", "user_id": "other"})
    ctx = SimpleNamespace(user_id="owner")
    saved = await registry.get("remember").run({"text": "Кофе без сахара"}, ctx)
    assert saved.ok
    key = saved.data["id"]
    recalled = await registry.get("recall").run({"query": "кофе"}, ctx)
    assert "Кофе без сахара" in recalled.content and str(key) in recalled.content
    assert (await registry.get("forget").run({"memory_id": key}, ctx)).ok
    assert not (await registry.get("forget").run({"memory_id": key}, ctx)).ok
