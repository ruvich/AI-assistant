import asyncio
import io
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.types import Message, Update, User
from rich.console import Console

import assistant.app as composition
from assistant.channels import telegram_bot as tg
from assistant.channels.cli import Chat
from assistant.config import Settings
from assistant.contracts import AgentEvent
from assistant.llm.mock import text_reply
from assistant.server.api import create_app
from tests.fakes import FakeRunner


def test_html_and_safe_links():
    text = "**важно** <b> & `a < b` [сайт](https://example.org/)"
    rendered = "".join(tg.html_parts(text))
    assert "<b>важно</b>" in rendered
    assert "&lt;b&gt; &amp;" in rendered
    assert "<code>a &lt; b</code>" in rendered
    assert '<a href="https://example.org/">сайт</a>' in rendered
    assert 'href="javascript:' not in "".join(tg.html_parts("[x](javascript:evil)"))


def test_long_formatted_reply():
    chunks = tg.html_parts("**" + "я" * 8001 + "**")
    assert chunks == ["<b>" + "я" * 4000 + "</b>"] * 2 + ["<b>я</b>"]
    assert tg.html_parts("~~~\na < b & c\n~~~")[0].startswith("<pre>a &lt; b &amp; c")


def test_list_and_table_do_not_break_following_markup():
    text = "- **первый**\n- второй\n\n| имя |\n| --- |\n| А & Б |\n\n*конец*"
    rendered = "".join(tg.html_parts(text))
    assert "• <b>первый</b>" in rendered
    assert "А &amp; Б" in rendered
    assert rendered.endswith("<i>конец</i>")


async def until(predicate):
    async with asyncio.timeout(5):
        while not predicate():
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("token", ["", "123:test"])
async def test_optional_bot_and_invalid_owner(db_pool, monkeypatch, tmp_path, token):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", token)
    monkeypatch.setenv("TELEGRAM_OWNER_ID", "invalid")
    monkeypatch.setenv("ASSISTANT_LLM_KEY", "test-key")
    monkeypatch.setattr(composition, "configure_logging", lambda _: None)
    monkeypatch.setattr(composition, "init_tracing", lambda _: None)
    network = AsyncMock()
    monkeypatch.setattr(AiohttpSession, "make_request", network)
    app = await composition.build_app(Settings(sandbox={"mode": "local"}))
    try:
        if token:
            with pytest.raises(ValueError, match="TELEGRAM_OWNER_ID"):
                await app.start()
        else:
            await app.start()
            assert app.telegram is None
        network.assert_not_awaited()
    finally:
        await app.aclose()


@pytest.fixture
async def runtime(db_pool, monkeypatch, tmp_path, request):
    calls = []

    async def fake_request(self, bot, method, timeout=None):
        name = method.__api_method__
        calls.append((name, method, time.monotonic()))
        if name == "getMe":
            return User(id=123, is_bot=True, first_name="Test", username="test_bot")
        if name == "getUpdates":
            await asyncio.Event().wait()
        if name == "sendMessage":
            return Message.model_validate(
                {
                    "message_id": len(calls),
                    "date": 1,
                    "chat": {"id": method.chat_id, "type": "private"},
                    "text": method.text,
                }
            )
        return True

    monkeypatch.setattr(AiohttpSession, "make_request", fake_request)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:" + ("x" * 35))
    monkeypatch.setenv("TELEGRAM_OWNER_ID", "42")
    monkeypatch.setenv("ASSISTANT_LLM_KEY", "test-key")
    monkeypatch.setenv("ASSISTANT_API_TOKEN", "test-api")
    monkeypatch.setattr(
        composition.HttpLLMClient, "complete", AsyncMock(return_value=text_reply('{"facts":[]}'))
    )
    monkeypatch.setattr(composition, "configure_logging", lambda _: None)
    monkeypatch.setattr(composition, "init_tracing", lambda _: None)
    settings = Settings(app={"name": "Мой & бот"}, sandbox={"mode": "local"}, workspace_root=tmp_path)
    app = await composition.build_app(settings)
    worker = app.worker
    if getattr(request, "param", None) == "queued":
        worker.runner = FakeRunner(app.sessions)
        sid = await app.sessions.create("owner", "telegram")
        await app.queue.submit("owner", sid, "telegram", "до запуска")
    else:
        app.worker = AsyncMock()
    try:
        await app.start()
        await until(lambda: any(n == "getUpdates" for n, _, _ in calls))

        async def feed(text, uid=42, callback=False, chat_id=None):
            sender = {"id": uid, "is_bot": False, "first_name": "User"}
            msg = {
                "message_id": 10,
                "date": 1,
                "from": sender,
                "chat": {"id": chat_id or uid, "type": "private" if chat_id is None else "group"},
                "text": text,
            }
            body = (
                {
                    "callback_query": {
                        "id": "cb",
                        "from": sender,
                        "message": msg,
                        "chat_instance": "c",
                        "data": text,
                    }
                }
                if callback
                else {"message": msg}
            )
            update = Update.model_validate({"update_id": len(calls), **body})
            await app.telegram.dispatcher.feed_update(app.telegram.bot, update)

        def sent(name="sendMessage"):
            return [m for n, m, _ in calls if n == name]

        yield SimpleNamespace(app=app, worker=worker, feed=feed, sent=sent, calls=calls)
    finally:
        await worker.stop()
        await app.aclose()


async def test_access_start_and_notifications(runtime, monkeypatch):
    r = runtime
    logger = Mock()
    monkeypatch.setattr(tg, "log", logger)
    await r.feed("/start", uid=100)
    logger.warning.assert_called_once_with("telegram.access_denied", telegram_user_id=100)
    assert [m.text for m in r.sent()] == ["Это персональный ассистент, доступ закрыт"]
    await r.feed("allow:a", uid=100, callback=True)
    assert "доступ закрыт" in r.sent("answerCallbackQuery")[-1].text
    await r.feed("/sessions", chat_id=-90)
    assert "доступ закрыт" in r.sent()[-1].text
    await r.feed("/start")
    assert r.sent()[-1].text.startswith("<b>Мой &amp; бот</b>\n")
    assert "/resume" in r.sent()[-1].text
    await r.app.notifier.notify("owner", "пора")
    assert [m.chat_id for m in r.sent() if m.text == "🔔 пора"] == [42]


async def test_sessions_and_stop(runtime, db_pool):
    r = runtime
    sid = await r.app.sessions.create("owner", "telegram")
    for _ in range(6):
        latest = await r.app.sessions.create("owner", "cli")
    await r.feed("из Telegram")
    assert await db_pool.fetchval("SELECT session_id FROM tasks") == sid
    await r.feed("/stop")
    assert await db_pool.fetchval("SELECT status FROM tasks") == "cancelled"
    await r.feed("/resume")
    await r.feed("/hello мир")
    assert await db_pool.fetchval("SELECT session_id FROM tasks WHERE text='/hello мир'") == latest
    await r.feed("/sessions")
    rows = r.sent()[-1].reply_markup.inline_keyboard
    assert len(rows) == 5
    await r.feed(rows[1][0].callback_data, callback=True)
    await r.feed("выбор")
    assert await db_pool.fetchval("SELECT session_id FROM tasks WHERE text='выбор'") != latest
    foreign = await r.app.sessions.create("other", "cli")
    await r.feed("/resume " + foreign)
    assert "не найден" in r.sent()[-1].text.lower()
    await r.feed("/new")
    assert (await r.app.sessions.latest("owner")).channel == "telegram"


async def test_stream_edits_and_splits(runtime, db_pool):
    r = runtime
    sid = await r.app.sessions.create("owner", "telegram")
    key = await r.app.queue.submit("owner", sid, "telegram", "test")
    await db_pool.execute("UPDATE tasks SET status='running' WHERE id=$1", key)

    async def emit(kind, **data):
        await r.app.bus.publish(
            AgentEvent(type=kind, user_id="owner", session_id=sid, task_id=key, data=data)
        )

    await emit("task_started", channel="telegram", text="test")
    await emit("text_delta", text="начало")
    await until(lambda: r.sent() and r.sent("sendChatAction"))
    await emit("text_delta", text=" продолжение")
    await until(lambda: r.sent("editMessageText"))
    await emit("tool_started", name="run_shell")
    await emit("final", text="**" + "а" * 4001 + "**")
    await until(lambda: any(m.text == "<b>а</b>" for m in r.sent()))
    edits = [(m, t) for n, m, t in r.calls if n == "editMessageText"]
    assert edits[-1][0].message_id == edits[0][0].message_id
    assert edits[-1][1] - edits[0][1] >= 1.49
    assert edits[-1][0].parse_mode == "HTML"
    assert any(m.text == "⚙ run_shell" for m in r.sent())


@pytest.mark.parametrize(("via", "allowed"), [("telegram", True), ("telegram", False), ("cli", True)])
async def test_cross_channel_approval(runtime, via, allowed):
    r = runtime
    stream = r.app.bus.subscribe("owner")
    pending = asyncio.create_task(r.app.approvals.request("owner", "t", "Проверить", {}, timeout_s=4))
    try:
        async with asyncio.timeout(5):
            request = await anext(stream)
            key = request.data["request_id"]
            await until(lambda: r.sent())
            buttons = r.sent()[-1].reply_markup.inline_keyboard[0]
            assert [b.text for b in buttons] == ["Разрешить", "Отклонить"]
            if via == "telegram":
                await r.feed(buttons[0 if allowed else 1].callback_data, callback=True)
            else:
                await r.app.approvals.resolve(key, True, "cli")
            assert await pending is allowed
            resolved = await anext(stream)
            assert resolved.type == "approval_resolved" and resolved.data["by"] == via
            await until(lambda: r.sent("editMessageText"))
            edit = r.sent("editMessageText")[-1]
            assert edit.reply_markup is None and via in edit.text
            assert ("Разрешено" if allowed else "Отклонено") in edit.text
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await stream.aclose()


@pytest.mark.parametrize("runtime", ["queued"], indirect=True)
async def test_queued_before_start(runtime):
    await until(lambda: any("до запуска" in m.text for m in runtime.sent() + runtime.sent("editMessageText")))


async def test_shared_history(runtime, db_pool):
    r = runtime
    r.worker.runner = FakeRunner(r.app.sessions)
    r.app.agent = r.worker.runner
    await r.worker.start()
    await r.feed("привет")
    await until(
        lambda: any(m.parse_mode == "HTML" and "Эхо" in m.text for m in r.sent() + r.sent("editMessageText"))
    )
    session = await r.app.sessions.latest("owner")
    assert session.channel == "telegram"
    assert (await r.app.sessions.load_history(session.id))[-1].content == "Эхо: привет"
    await r.feed("/context")
    assert "128000" in r.sent()[-1].text
    api = create_app(r.app.settings)
    api.state.services = r.app
    output = io.StringIO()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api),
        base_url="http://test/api/v1/",
        headers={"Authorization": "Bearer test-api"},
    ) as client:
        cli = Chat(client, Console(file=output))
        await cli.command("/resume")
        assert cli.session_id == session.id and "Эхо: привет" in output.getvalue()
        await cli.command("/new")
        await cli.command("из терминала")
        async with asyncio.timeout(5):
            while not await db_pool.fetchval(
                "SELECT finished_at FROM tasks WHERE session_id=$1", cli.session_id
            ):
                await asyncio.sleep(0.01)
        await r.feed("/resume")
        assert "Эхо: из терминала" in r.sent()[-1].text
        await r.feed("продолжение")
        assert (
            await db_pool.fetchval("SELECT session_id FROM tasks WHERE text='продолжение'") == cli.session_id
        )
