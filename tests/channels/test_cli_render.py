import asyncio
import io
import json
import socket
from unittest.mock import AsyncMock

import httpx
import pytest
import uvicorn
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

import assistant.app as composition
from assistant.channels import cli as channel
from assistant.channels.cli import Chat, prompts
from assistant.config import Settings
from assistant.contracts import AgentEvent
from assistant.llm.mock import text_reply
from assistant.server.api import create_app
from tests.fakes import FakeRunner


def event(kind, session="s", **data):
    return AgentEvent(type=kind, user_id="owner", session_id=session, task_id="t", data=data)


@pytest.fixture
async def chat():
    calls = []

    def respond(request):
        body = json.loads(request.content) if request.content else None
        calls.append((request.url.path, body))
        path = request.url.path
        if path.endswith("/messages"):
            data = {"content": [{"role": "user", "content": f"строка-{i:02}"} for i in range(12)]}
        elif path.endswith("/context"):
            data = {"system": 20, "history": 30, "total": 50, "window": 100}
        elif path.endswith("/compact"):
            data = {"before": 100, "after": 25}
        elif path.endswith("/jobs"):
            data = {"content": [{"id": "j", "next_run_at": "tomorrow", "payload": {"text": "купить чай"}}]}
        elif path.endswith("/memories"):
            data = {"content": [{"id": 1, "text": request.url.params["q"]}]}
        elif path.endswith("/sessions") and request.method == "GET":
            data = {"content": [{"id": "tg", "channel": "telegram", "title": "Учёба", "updated_at": "today"}]}
        else:
            data = {"id": "tg", "channel": "telegram", "task_id": "t", "ok": True, "cancelled": True}
        return httpx.Response(200, json=data)

    out = io.StringIO()
    async with httpx.AsyncClient(
        base_url="http://test/api/v1/", transport=httpx.MockTransport(respond)
    ) as client:
        cli = Chat(client, Console(file=out, width=100))
        cli.session_id = "s"
        yield cli, out, calls


async def test_banner_resume_and_context(chat):
    cli, out, calls = chat
    cli.banner("Мой проект")
    for cmd in ("/help", "/sessions", "/resume", "/context", "/compact", "/memory кофе", "/reminders"):
        assert await cli.command(cmd)
    assert cli.session_id == "tg"
    text = out.getvalue()
    for value in (
        "Мой проект",
        "/help",
        "telegram",
        "Учёба",
        "строка-02",
        "строка-11",
        "system",
        "50%",
        "25",
        "кофе",
        "купить чай",
    ):
        assert value in text
    assert "строка-01" not in text
    assert ("/api/v1/sessions/latest", None) in calls
    await cli.command("/resume explicit")
    assert cli.session_id == "explicit"
    await cli.command("/new")
    assert calls[-1] == ("/api/v1/sessions", {"channel": "cli"})
    assert not await cli.command("/exit")


async def test_skill_and_interrupt(chat):
    cli, _, calls = chat
    await cli.command("/hello привет\nвторая строка")
    assert calls[-1] == (
        "/api/v1/tasks",
        {"session_id": "s", "channel": "cli", "text": "/hello привет\nвторая строка"},
    )
    assert await cli.interrupt()
    assert calls[-1][0] == "/api/v1/tasks/t/cancel"
    assert not await cli.interrupt()


async def test_stream_tools_usage_and_filter(chat):
    cli, out, _ = chat
    cli.handle(event("text_delta", "other", text="скрыто"))
    cli.handle(event("notification", "other", text="напоминание"))
    cli.handle(event("text_delta", text="поток"))
    assert "поток" in cli.prompt()
    cli.handle(event("tool_started", name="run_shell", arguments={"command": "ls -la"}))
    cli.handle(event("tool_finished", name="run_shell", ok=True, preview="готово"))
    cli.handle(
        event("final", text="**Итог**", usage={"input_tokens": 12, "output_tokens": 4, "cost_usd": 0.0031})
    )
    cli.handle(event("error", message="Ошибка шлюза"))
    text = out.getvalue()
    assert "скрыто" not in text
    for value in (
        "напоминание",
        "поток",
        "ls -la",
        "✓",
        "готово",
        "Итог",
        "12",
        "4",
        "$0.0031",
        "Ошибка шлюза",
    ):
        assert value in text


@pytest.mark.parametrize(("answer", "allowed"), [("y", True), ("", False), ("N", False)])
async def test_approval(chat, answer, allowed):
    cli, out, calls = chat
    cli.handle(event("approval_request", request_id="a", summary="Запуск", details={"command": "ls"}))
    assert "Запуск" in out.getvalue() and "ls" in out.getvalue()
    assert "[y/N]" in cli.prompt()
    await cli.answer("a", answer)
    assert calls[-1] == ("/api/v1/approvals/a", {"allowed": allowed})


async def test_other_channel_resolves(chat):
    cli, out, calls = chat
    cli.handle(event("approval_request", request_id="a", summary="Запуск", details={}))
    cli.handle(event("approval_resolved", request_id="a", allowed=True, by="telegram"))
    await cli.answer("a", "y")
    assert not calls and "telegram" in out.getvalue()
    assert "[y/N]" not in cli.prompt()


async def test_final_before_submit_response_does_not_leave_a_task_to_cancel(chat, monkeypatch):
    cli, _, calls = chat

    async def submit(path, body):
        cli.handle(event("task_started"))
        cli.handle(event("final", text="Готово", usage={"input_tokens": 1, "output_tokens": 2}))
        return {"task_id": "t"}

    monkeypatch.setattr(cli, "request", submit)
    await cli.command("проверка")
    await cli.command("/stop")
    assert calls == []


async def test_sse_reader(chat):
    cli, out, _ = chat
    payload = event("notification", text="живой поток").model_dump_json()

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b": ping\n\nevent: notification\ndata: "
            yield (payload + "\n\n").encode()
            await asyncio.Event().wait()

    def respond(request):
        assert request.url.path == "/api/v1/events"
        return httpx.Response(200, stream=Stream())

    async with httpx.AsyncClient(
        base_url="http://test/api/v1/", transport=httpx.MockTransport(respond)
    ) as client:
        cli.client = client
        reader = asyncio.create_task(cli.listen())
        try:
            async with asyncio.timeout(2):
                while "живой поток" not in out.getvalue():
                    await asyncio.sleep(0.01)
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)


async def test_multiline_and_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        normal, _ = prompts()
        pipe.send_text("first\x1b\rsecond\r")
        assert await asyncio.wait_for(normal.prompt_async(), 2) == "first\nsecond"
    assert "first" in (tmp_path / "data/.cli_history").read_text(encoding="utf-8")


async def until(condition):
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.01)


async def test_draft_is_not_consent_and_ctrl_c_stops(chat, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli, _, calls = chat
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        task = asyncio.create_task(cli.interact())
        try:
            pipe.send_text("y")
            await until(lambda: cli._prompt and cli._prompt.default_buffer.text == "y")
            normal = cli._prompt
            cli.handle(event("approval_request", request_id="a", summary="Действие", details={}))
            await until(lambda: cli._prompt and cli._prompt is not normal and cli._prompt.app.is_running)
            pipe.send_text("\r")
            await until(lambda: cli._prompt is normal and normal.app.is_running)
            assert calls == [("/api/v1/approvals/a", {"allowed": False})]
            assert normal.default_buffer.text == "y"
            pipe.send_text("esterday\r")
            await until(lambda: calls[-1][0] == "/api/v1/tasks")
            assert calls[-1][1]["text"] == "yesterday"
            pipe.send_text("\x03")
            await until(lambda: calls[-1][0].endswith("/cancel"))
            pipe.send_text("\x03")
            await asyncio.wait_for(task, 3)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_telegram_resolution_dismisses_active_question(chat, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli, out, calls = chat
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        task = asyncio.create_task(cli.interact())
        try:
            await until(lambda: cli._prompt and cli._prompt.app.is_running)
            normal = cli._prompt
            cli.handle(event("approval_request", request_id="a", summary="Запуск", details={}))
            await until(lambda: cli._prompt and cli._prompt is not normal and cli._prompt.app.is_running)
            pipe.send_text("y")
            await until(lambda: cli._prompt.default_buffer.text == "y")
            cli.handle(event("approval_resolved", request_id="a", allowed=False, by="telegram"))
            await until(lambda: cli._prompt is normal and normal.app.is_running)
            assert normal.default_buffer.text == ""
            pipe.send_text("/exit\r")
            await asyncio.wait_for(task, 3)
            assert not calls and "решено в telegram" in out.getvalue()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_chat_over_http_and_sse(db_pool, tmp_path, monkeypatch):
    class Runner(FakeRunner):
        async def run_task(self, task, emit, approve, cancel):
            assert await approve("Проверить действие", {"example": True})
            return await super().run_task(task, emit, approve, cancel)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ASSISTANT_API_TOKEN", "test-token")
    monkeypatch.setenv("ASSISTANT_LLM_KEY", "test-key")
    monkeypatch.setattr(
        composition.HttpLLMClient, "complete", AsyncMock(return_value=text_reply('{"facts":[]}'))
    )
    monkeypatch.setattr(composition, "configure_logging", lambda _: None)
    monkeypatch.setattr(composition, "init_tracing", lambda _: None)
    monkeypatch.setattr(composition, "Agent", lambda llm, registry, sessions, *a, **kw: Runner(sessions))
    out = io.StringIO()
    monkeypatch.setattr(channel, "Console", lambda: Console(file=out, width=100))
    await db_pool.execute("""
        INSERT INTO sessions(id,user_id,channel) VALUES ('s_tg','owner','telegram');
        INSERT INTO messages(session_id,role,content) VALUES ('s_tg','user','Из Telegram');
    """)
    with (
        socket.socket() as sock,
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
    ):
        sock.bind(("127.0.0.1", 0))
        settings = Settings(
            server={"port": sock.getsockname()[1]}, sandbox={"mode": "local"}, agent={"approval_timeout_s": 4}
        )
        server = uvicorn.Server(uvicorn.Config(create_app(settings), log_config=None, access_log=False))
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            await until(lambda: server.started)
            chatting = asyncio.create_task(channel.run_chat(settings, resume=True))
            try:
                await until(lambda: "Из Telegram" in out.getvalue())
                pipe.send_text("проверка\r")
                await until(lambda: "Проверить действие" in out.getvalue())
                pipe.send_text("y\r")
                await until(lambda: "Токены" in out.getvalue())
                pipe.send_text("/context\r")
                await until(lambda: "128000" in out.getvalue())
                pipe.send_text("/exit\r")
                await asyncio.wait_for(chatting, 3)
                assert settings.app.name in out.getvalue()
                assert "Эхо: проверка" in out.getvalue()
                assert await db_pool.fetchval("SELECT resolved_by FROM approvals") == "cli"
                assert await db_pool.fetchval("SELECT session_id FROM tasks") == "s_tg"
            finally:
                chatting.cancel()
                await asyncio.gather(chatting, return_exceptions=True)
        finally:
            server.should_exit = True
            await asyncio.wait_for(serving, 5)
