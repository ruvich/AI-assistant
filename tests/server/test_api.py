import asyncio
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import httpx
import pytest

import assistant.app as composition
from assistant.config import Settings
from assistant.llm.mock import MockLLMClient, text_reply
from assistant.server import api
from tests.fakes import FakeExecutorFactory, FakeRunner

BASE = "http://test/api/v1/"
AUTH = {"Authorization": "Bearer test-token"}


@pytest.fixture
def settings(db_pool, monkeypatch, tmp_path):
    monkeypatch.setenv("ASSISTANT_API_TOKEN", "test-token")
    monkeypatch.setenv("ASSISTANT_LLM_KEY", "test-key")
    monkeypatch.setattr(composition.HttpLLMClient, "embed", MockLLMClient([]).embed)
    monkeypatch.setattr(
        composition.HttpLLMClient, "complete", AsyncMock(return_value=text_reply('{"facts":[]}'))
    )
    monkeypatch.setattr(composition, "configure_logging", lambda _: None)
    monkeypatch.setattr(composition, "init_tracing", lambda _: None)
    return Settings(
        workspace_root=tmp_path, sandbox={"mode": "local"}, llm={"base_url": "http://127.0.0.1:1"}
    )


@pytest.fixture
async def server(settings, monkeypatch):
    monkeypatch.setattr(composition, "Agent", lambda llm, registry, sessions, *a, **kw: FakeRunner(sessions))
    app = api.create_app(settings)
    async with app.router.lifespan_context(app):
        yield app


@pytest.fixture
async def client(server):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server), base_url=BASE, headers=AUTH) as c:
        yield c


async def test_health_auth_and_errors(server):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server), base_url=BASE) as c:
        health = await c.get("health")
        assert health.status_code == 200
        assert health.json()["ok"] and health.json()["db"] and not health.json()["llm_gateway"]
        for path, headers in [("sessions", {}), ("events", {"Authorization": "Bearer wrong"})]:
            response = await c.get(path, headers=headers)
            assert response.status_code == 401
            assert set(response.json()) == {"error", "message"}
        assert (await c.get("sessions/latest", headers=AUTH)).status_code == 404
        invalid = await c.post("sessions", headers=AUTH, json={"channel": "bad"})
        assert invalid.status_code == 400 and set(invalid.json()) == {"error", "message"}


@asynccontextmanager
async def event_stream(server, monkeypatch):
    # ASGITransport буферизует ответ до конца. Читаем кадры прямо из ASGI send.
    chunks = asyncio.Queue()
    disconnect = asyncio.Event()
    unsubscribed = asyncio.Event()
    bus = server.state.services.bus
    subscribe = bus.subscribe

    async def tracked(user_id):
        try:
            async for event in subscribe(user_id):
                yield event
        finally:
            unsubscribed.set()

    monkeypatch.setattr(bus, "subscribe", tracked)
    monkeypatch.setattr(api, "PING_SECONDS", 0.05)

    async def receive():
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            assert message["status"] == 200
            assert dict(message["headers"])[b"content-type"].startswith(b"text/event-stream")
        elif message.get("body"):
            await chunks.put(message["body"].decode())

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/api/v1/events",
        "query_string": b"",
        "headers": [(b"authorization", b"Bearer test-token")],
    }
    task = asyncio.create_task(server(scope, receive, send))
    try:
        assert await asyncio.wait_for(chunks.get(), 3) == ": ping\n\n"
        yield chunks
    finally:
        disconnect.set()
        await asyncio.wait_for(task, 3)
        await asyncio.wait_for(unsubscribed.wait(), 3)


async def test_session_task_stream(server, client, monkeypatch):
    created = await client.post("sessions", json={"channel": "cli"})
    assert created.status_code == 201
    sid = created.json()["id"]
    assert (await client.get("sessions/latest")).json()["id"] == sid
    assert (await client.get("sessions")).json()["content"] == [created.json()]
    for text in ["  ", "x" * 20001]:
        assert (
            await client.post("tasks", json={"session_id": sid, "channel": "cli", "text": text})
        ).status_code == 400
    async with asyncio.timeout(6), event_stream(server, monkeypatch) as chunks:
        response = await client.post("tasks", json={"session_id": sid, "channel": "cli", "text": "Привет"})
        assert response.status_code == 202
        key = response.json()["task_id"]
        for expected in ["task_started", "text_delta", "final"]:
            frame = await chunks.get()
            while frame.startswith(":"):
                frame = await chunks.get()
            name, data = frame.strip().splitlines()
            assert name == f"event: {expected}"
            assert json.loads(data.removeprefix("data: "))["task_id"] == key
    task = (await client.get(f"tasks/{key}")).json()
    assert task["status"] == "done" and task["result"] == "Эхо: Привет"
    assert (await client.post(f"tasks/{key}/cancel")).status_code == 409
    assert len((await client.get(f"sessions/{sid}/messages")).json()["content"]) == 2
    assert (await client.get(f"sessions/{sid}/context")).status_code == 200
    assert (await client.post(f"sessions/{sid}/compact")).status_code == 200


async def test_approvals(client, db_pool):
    path = "approvals/a_test"
    body = {"allowed": True}
    assert (await client.post(path, json=body)).status_code == 404
    await db_pool.execute("INSERT INTO approvals(id,user_id,summary) VALUES ('a_test','owner','test')")
    assert (await client.post(path, json=body)).json() == {"ok": True}
    assert (await client.post(path, json=body)).status_code == 409


async def test_cancel_queued_task(server, client):
    await server.state.services.worker.stop()
    sid = (await client.post("sessions", json={"channel": "cli"})).json()["id"]
    response = await client.post("tasks", json={"session_id": sid, "channel": "cli", "text": "test"})
    path = "tasks/" + response.json()["task_id"]
    assert (await client.post(path + "/cancel")).json() == {"cancelled": True}
    assert (await client.get(path)).json()["status"] == "cancelled"


async def test_owner_and_busy_session(client, db_pool):
    await db_pool.execute("""
        INSERT INTO sessions(id,user_id,channel) VALUES ('foreign','other','cli'),('busy','owner','cli');
        INSERT INTO tasks(id,user_id,session_id,channel,text,status)
        VALUES ('t','owner','busy','cli','test','running'),('other','other','foreign','cli','test','done');
        INSERT INTO approvals(id,user_id,summary) VALUES ('a','other','test');
        INSERT INTO jobs(id,user_id,kind,payload,next_run_at) VALUES ('j','other','reminder','{}',now());
    """)
    assert (await client.post("sessions/busy/compact")).status_code == 409
    assert (await client.get("sessions/foreign/messages")).status_code == 404
    assert (await client.get("tasks/other")).status_code == 404
    assert (await client.post("tasks/other/cancel")).status_code == 404
    assert (await client.post("approvals/a", json={"allowed": True})).status_code == 404
    assert (await client.get("jobs")).json() == {"content": []}


async def test_memories(client, db_pool):
    key = await db_pool.fetchval(
        "INSERT INTO memories(user_id,text,embedding) VALUES ('owner','кофе',$1) RETURNING id", [0.0] * 1536
    )
    for path in ["memories", "memories?q=кофе&k=1"]:
        assert (await client.get(path)).json()["content"][0]["id"] == key
    assert (await client.delete(f"memories/{key}")).status_code == 204
    assert (await client.delete(f"memories/{key}")).status_code == 404


async def test_real_agent_with_mock_model(settings, monkeypatch):
    model = MockLLMClient(["Ответ"])
    monkeypatch.setattr(composition.HttpLLMClient, "stream", model.stream)
    monkeypatch.setattr(composition, "make_executor_factory", lambda _: FakeExecutorFactory())
    server = api.create_app(settings)
    async with (
        server.router.lifespan_context(server),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=server), base_url=BASE, headers=AUTH) as client,
    ):
        sid = (await client.post("sessions", json={"channel": "api"})).json()["id"]
        key = (
            await client.post("tasks", json={"session_id": sid, "channel": "api", "text": "Вопрос"})
        ).json()["task_id"]
        async with asyncio.timeout(10):
            while True:
                task = (await client.get(f"tasks/{key}")).json()
                if task["finished_at"]:
                    break
                await asyncio.sleep(0.02)
        assert task["status"] == "done" and task["result"] == "Ответ"
        assert {tool.name for tool in model.calls[0][1]} >= {
            "read_file",
            "list_tree",
            "edit_file",
            "write_file",
            "load_skill",
            "run_shell",
            "remember",
            "recall",
            "forget",
        }


async def test_memory_across_sessions(settings, monkeypatch):
    fact = "Владелец пьёт кофе без сахара"
    extraction = MockLLMClient([json.dumps({"facts": [{"text": fact, "tags": ["напитки"]}]}), '{"facts":[]}'])
    monkeypatch.setattr(composition.HttpLLMClient, "complete", extraction.complete)
    monkeypatch.setattr(composition, "make_executor_factory", lambda _: FakeExecutorFactory())

    async def reply(self, messages, **kwargs):
        remembered = any(m.kind == "env" and fact in (m.content or "") for m in messages)
        yield text_reply("Кофе без сахара" if remembered else "Принято")

    monkeypatch.setattr(composition.HttpLLMClient, "stream", reply)
    server = api.create_app(settings)
    async with (
        server.router.lifespan_context(server),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=server), base_url=BASE, headers=AUTH) as client,
        asyncio.timeout(10),
    ):

        async def ask(channel, text):
            sid = (await client.post("sessions", json={"channel": channel})).json()["id"]
            key = (
                await client.post("tasks", json={"session_id": sid, "channel": channel, "text": text})
            ).json()["task_id"]
            while True:
                task = (await client.get(f"tasks/{key}")).json()
                if task["finished_at"]:
                    assert task["status"] == "done"
                    return task["result"]
                await asyncio.sleep(0.02)

        await ask("telegram", "Запомни: я пью кофе без сахара")
        while not (await client.get("memories")).json()["content"]:
            await asyncio.sleep(0.02)
        found = (await client.get("memories", params={"q": "кофе"})).json()["content"]
        assert found[0]["text"] == fact and found[0]["score"] > 0
        assert await ask("cli", "Какой кофе мне сделать?") == "Кофе без сахара"


async def test_lifecycle_order(settings, monkeypatch):
    calls = []

    class Service:
        def __init__(self, name):
            self.name = name

        async def start(self):
            calls.append("start " + self.name)

        async def stop(self):
            calls.append("stop " + self.name)

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-bot")
    app = await composition.build_app(settings)
    app.mcp_manager = Service("mcp")
    app.worker = Service("worker")
    app.scheduler = Service("scheduler")
    app.telegram = Service("telegram")
    try:
        await app.start()
    finally:
        await app.aclose()
    assert calls == [
        "start mcp",
        "start worker",
        "start scheduler",
        "start telegram",
        "stop telegram",
        "stop scheduler",
        "stop worker",
        "stop mcp",
    ]
    assert app.pool.is_closing()


async def test_failed_start_closes_started_services(settings, monkeypatch):
    app = await composition.build_app(settings)
    app.mcp_manager = AsyncMock()
    app.scheduler = AsyncMock()
    app.scheduler.start.side_effect = RuntimeError("scheduler failed")

    async def build(_):
        return app

    monkeypatch.setattr(api, "build_app", build)
    server = api.create_app(settings)
    with pytest.raises(RuntimeError, match="scheduler failed"):
        async with server.router.lifespan_context(server):
            pytest.fail("Сервер не должен принимать запросы после сбоя запуска")
    app.mcp_manager.stop.assert_awaited_once()
    assert app.pool.is_closing()
