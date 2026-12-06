"""Личный Telegram-канал общего процесса assistant serve."""

from __future__ import annotations

import asyncio
import json
from html import escape
from typing import TYPE_CHECKING

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest, TelegramNetworkError, TelegramRetryAfter
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from rich.markdown import Markdown

from assistant.contracts import AgentEvent
from assistant.observability.logging import get_logger

if TYPE_CHECKING:
    from assistant.app import App

log = get_logger(__name__)
LIMIT = 4000
EDIT_INTERVAL = 1.5
DENIED = "Это персональный ассистент, доступ закрыт"
HELP = """/new — новый диалог
/sessions — последние пять диалогов
/resume [id] — продолжить указанный или последний диалог любого канала
/stop — отменить задачу
/context — использование контекста
/start — показать команды"""


def parts(text: str) -> list[str]:
    return [text[i : i + LIMIT] for i in range(0, len(text), LIMIT)]


def html_parts(markdown: str) -> list[str]:
    """Разбираем Markdown тем же парсером, что и CLI. В каждом сообщении закрываем все теги."""
    chunks: list[str] = []
    current = ""
    size = 0
    styles: list[tuple[str, str]] = []
    tags = {"strong": "b", "em": "i", "s": "s", "heading": "b", "blockquote": "blockquote"}

    def put(text: str, code: str = "") -> None:
        nonlocal current, size
        wrappers = [(f"<{code}>", f"</{code}>")] if code else styles
        while text:
            if size == LIMIT:
                if current.strip():
                    chunks.append(current)
                current, size = "", 0
            fragment, text = text[: LIMIT - size], text[LIMIT - size :]
            safe = escape(fragment, quote=False)
            for opening, closing in reversed(wrappers):
                safe = opening + safe + closing
            current += safe
            size += len(fragment)

    def render(tokens):
        for token in tokens:
            kind = token.type
            if kind == "inline":
                render(token.children or [])
            elif kind in ("fence", "code_block", "code_inline"):
                put(token.content, "code" if kind == "code_inline" else "pre")
                if kind != "code_inline":
                    put("\n")
            elif kind == "image":
                put(token.content)
            elif kind in ("softbreak", "hardbreak"):
                put("\n")
            elif kind == "hr":
                put("───\n")
            elif token.nesting == 1:
                if kind == "list_item_open":
                    put("• ")
                tag = tags.get(kind.removesuffix("_open"))
                if kind == "link_open":
                    url = token.attrGet("href") or ""
                    if url.startswith(("https://", "http://")):
                        styles.append((f'<a href="{escape(url)}">', "</a>"))
                        continue
                styles.append((f"<{tag}>", f"</{tag}>") if tag else ("", ""))
            elif token.nesting == -1:
                styles.pop()
                if kind in ("paragraph_close", "heading_close", "tr_close"):
                    put("\n")
                elif kind in ("td_close", "th_close"):
                    put("  ")
            else:
                put(token.content)

    render(Markdown(markdown).parsed)
    if current.strip():
        chunks.append(current.rstrip())
    return chunks or ["(пустой ответ)"]


class _Reply:
    """Собирает дельты одной задачи, пока Telegram ждёт следующего разрешённого редактирования."""

    def __init__(self, channel: TelegramBot, key: str):
        self.channel = channel
        self.key = key
        self.text = ""
        self.final: str | None = None
        self.changed = asyncio.Event()
        self.messages: list[tuple[int, str, str | None]] = []

    async def show(self, chunks: list[str], mode: str | None) -> None:
        bot, chat = self.channel.bot, self.channel.owner
        chunks = [text for text in chunks if text.strip()]
        for i, text in enumerate(chunks):
            if i >= len(self.messages):
                sent = await bot.send_message(chat, text, parse_mode=mode)
                self.messages.append((sent.message_id, text, mode))
                continue
            mid, old, old_mode = self.messages[i]
            if (old, old_mode) == (text, mode):
                continue
            try:
                await bot.edit_message_text(text, chat_id=chat, message_id=mid, parse_mode=mode)
            except TelegramBadRequest as exc:
                if "message is not modified" not in str(exc).lower():
                    raise
            self.messages[i] = (mid, text, mode)
        while len(self.messages) > len(chunks):
            mid, _, _ = self.messages.pop()
            await bot.delete_message(chat, mid)

    async def run(self) -> None:
        clock = asyncio.get_running_loop()
        next_edit = next_typing = 0.0
        try:
            while True:
                if self.final is None and clock.time() >= next_typing:
                    status = await self.channel.app.pool.fetchval(
                        "SELECT status FROM tasks WHERE id=$1", self.key
                    )
                    if status in (None, "cancelled"):
                        return
                    if status == "running":
                        try:
                            await self.channel.bot.send_chat_action(self.channel.owner, "typing")
                        except TelegramAPIError as exc:
                            log.warning("telegram.typing_failed", error_type=type(exc).__name__)
                    next_typing = clock.time() + 4
                if self.changed.is_set():
                    await asyncio.sleep(max(0, next_edit - clock.time()))
                    self.changed.clear()
                    if self.final is not None:
                        try:
                            await self.show(html_parts(self.final), "HTML")
                        except TelegramBadRequest:
                            await self.show(parts(self.final), None)
                        return
                    try:
                        await self.show(parts(self.text), None)
                    except TelegramAPIError as exc:
                        # Сбой промежуточной правки не должен лишить владельца финального ответа.
                        log.warning(
                            "telegram.preview_failed", task_id=self.key, error_type=type(exc).__name__
                        )
                    next_edit = clock.time() + EDIT_INTERVAL
                try:
                    await asyncio.wait_for(self.changed.wait(), max(0, next_typing - clock.time()))
                except TimeoutError:
                    pass
        except (TelegramAPIError, OSError) as exc:
            log.warning("telegram.reply_failed", task_id=self.key, error_type=type(exc).__name__)
        finally:
            self.channel.replies.pop(self.key, None)


async def _retry(make_request, bot, method):
    for attempt in range(4):
        try:
            return await make_request(bot, method)
        except (TelegramNetworkError, TelegramRetryAfter) as exc:
            if attempt == 3:
                raise
            await asyncio.sleep(exc.retry_after if isinstance(exc, TelegramRetryAfter) else 2**attempt)


class TelegramBot:
    def __init__(self, app: App, token: str):
        self.app = app
        self.user = app.settings.owner.user_id
        try:
            self.owner = int(app.settings.secret("TELEGRAM_OWNER_ID"))
        except ValueError:
            raise ValueError("TELEGRAM_OWNER_ID должен быть числом") from None
        if self.owner <= 0:
            raise ValueError("TELEGRAM_OWNER_ID должен быть положительным числом")
        self.bot = Bot(token, default=DefaultBotProperties(link_preview_is_disabled=True))
        self.bot.session.middleware(_retry)
        self.dispatcher = Dispatcher()
        self.dispatcher.message.register(self.message)
        self.dispatcher.callback_query.register(self.callback)
        self.session_id: str | None = None
        self.replies: dict[str, _Reply] = {}
        self.jobs: set[asyncio.Task] = set()
        self.questions: dict[str, tuple[int, str]] = {}
        self.polling: asyncio.Task | None = None

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self.jobs.add(task)
        task.add_done_callback(self.jobs.discard)

    async def connect(self) -> None:
        """Подписаться до того, как воркер заберёт задачи, оставшиеся после перезапуска."""
        await self.bot.me()
        self.app.notifier.register_sink(self.notify)
        self._spawn(self._events())
        await asyncio.sleep(0)

    async def start(self) -> None:
        self.polling = asyncio.create_task(
            self.dispatcher.start_polling(
                self.bot,
                handle_signals=False,
                close_bot_session=False,
                handle_as_tasks=False,
                allowed_updates=["message", "callback_query"],
            )
        )
        await asyncio.sleep(0)

    async def stop(self) -> None:
        polling, self.polling = self.polling, None
        if polling:
            if not polling.done():
                await self.dispatcher.stop_polling()
            await polling

    async def close(self) -> None:
        jobs = list(self.jobs)
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        await self.bot.session.close()

    async def send(self, text: str) -> None:
        for chunk in parts(text):
            if chunk.strip():
                await self.bot.send_message(self.owner, chunk)

    async def notify(self, user_id: str, text: str, source: str) -> None:
        if user_id == self.user:
            try:
                await self.send("🔔 " + text)
            except TelegramAPIError as exc:
                log.warning("telegram.notification_failed", error_type=type(exc).__name__)

    async def current(self) -> str:
        if not self.session_id:
            self.session_id = await self.app.pool.fetchval(
                """SELECT id FROM sessions WHERE user_id=$1 AND channel='telegram'
                   ORDER BY updated_at DESC,id DESC LIMIT 1""",
                self.user,
            )
        if not self.session_id:
            self.session_id = await self.app.sessions.create(self.user, "telegram")
        return self.session_id

    async def resume(self, sid: str) -> None:
        store = self.app.sessions
        info = await store.get(sid) if sid else await store.latest(self.user)
        if not info or info.user_id != self.user:
            await self.send("Диалог не найден.")
            return
        self.session_id = info.id
        history = (await store.load_history(info.id))[-10:]
        lines = [f"Диалог {info.id} · {info.channel}"]
        lines.extend(f"{m.role} · {m.content}" for m in history if m.content)
        await self.send("\n".join(lines))

    async def sessions(self) -> None:
        items = await self.app.sessions.list(self.user, limit=5)
        if not items:
            await self.send("Диалогов пока нет.")
            return
        rows = [
            [
                InlineKeyboardButton(
                    text=f"{s.channel} · {s.title or s.id}"[:64], callback_data=f"resume:{s.id}"
                )
            ]
            for s in items
        ]
        await self.bot.send_message(
            self.owner, "Выберите диалог", reply_markup=InlineKeyboardMarkup(inline_keyboard=rows)
        )

    def authorized(self, uid: int | None, chat_id: int | None) -> bool:
        if uid == self.owner and chat_id == self.owner:
            return True
        log.warning("telegram.access_denied", telegram_user_id=uid)
        return False

    async def message(self, message: Message) -> None:
        if not self.authorized(message.from_user.id if message.from_user else None, message.chat.id):
            await self.bot.send_message(message.chat.id, DENIED)
            return
        text = message.text or ""
        words = text.split(maxsplit=1)
        if not words:
            await self.send("Отправьте текст или /start.")
            return
        cmd = words[0].split("@", 1)[0]
        if cmd == "/start":
            await self.bot.send_message(
                self.owner, f"<b>{escape(self.app.settings.app.name)}</b>\n{HELP}", parse_mode="HTML"
            )
        elif cmd == "/new":
            self.session_id = await self.app.sessions.create(self.user, "telegram")
            await self.send(f"Новый диалог {self.session_id}")
        elif cmd == "/sessions":
            await self.sessions()
        elif cmd == "/resume":
            await self.resume(words[1].strip() if len(words) > 1 else "")
        elif cmd == "/stop":
            key = await self.app.pool.fetchval(
                """SELECT id FROM tasks WHERE user_id=$1 AND session_id=$2 AND status IN ('running','queued')
                   ORDER BY (status='running') DESC,created_at,id LIMIT 1""",
                self.user,
                await self.current(),
            )
            cancelled = bool(key and await self.app.queue.cancel(key))
            await self.send("Запрошена отмена задачи." if cancelled else "Нет активной задачи.")
        elif cmd == "/context":
            counts = await self.app.agent.context_breakdown(await self.current())
            await self.send("\n".join(f"{k} · {v}" for k, v in counts.items()))
        else:
            await self.app.queue.submit(self.user, await self.current(), "telegram", text)

    async def callback(self, callback: CallbackQuery) -> None:
        message = callback.message
        if not self.authorized(callback.from_user.id, message.chat.id if message else None):
            await self.bot.answer_callback_query(callback.id, text=DENIED, show_alert=True)
            return
        action, _, key = (callback.data or "").partition(":")
        if action == "resume":
            await self.bot.answer_callback_query(callback.id)
            await self.resume(key)
            return
        owned = action in ("allow", "deny") and await self.app.pool.fetchval(
            "SELECT 1 FROM approvals WHERE id=$1 AND user_id=$2", key, self.user
        )
        accepted = bool(owned and await self.app.approvals.resolve(key, action == "allow", by="telegram"))
        await self.bot.answer_callback_query(
            callback.id, text="Решение принято" if accepted else "Запрос уже закрыт или недоступен"
        )

    async def _question(self, event: AgentEvent) -> None:
        key = event.data["request_id"]
        buttons = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(text="Разрешить", callback_data="allow:" + key),
                    InlineKeyboardButton(text="Отклонить", callback_data="deny:" + key),
                ]
            ]
        )
        details = json.dumps(event.data["details"], ensure_ascii=False, indent=2)
        text = f"{event.data['summary']}\n{details}"
        # Показываем действие целиком до появления кнопок.
        if len(text) > 3900:
            await self.send(text)
            text = f"Подтвердить действие выше? ({key})"
        sent = await self.bot.send_message(self.owner, text, reply_markup=buttons)
        self.questions[key] = (sent.message_id, text)

    async def _event(self, event: AgentEvent) -> None:
        key = event.task_id
        data = event.data
        if event.type == "notification" and key and data.get("source") == "system":
            await self.notify(event.user_id, data["text"], "system")
        elif event.type == "approval_request":
            await self._question(event)
        elif event.type == "approval_resolved":
            question = self.questions.pop(data["request_id"], None)
            if question:
                mid, text = question
                result = "Разрешено" if data["allowed"] else "Отклонено"
                await self.bot.edit_message_text(
                    f"{text}\n\n{result} · {data['by']}",
                    chat_id=self.owner,
                    message_id=mid,
                    reply_markup=None,
                )
        elif key and event.type == "task_started" and data.get("channel") == "telegram":
            reply = _Reply(self, key)
            self.replies[key] = reply
            self._spawn(reply.run())
        elif key and key in self.replies:
            reply = self.replies[key]
            if event.type == "text_delta":
                reply.text += data["text"]
                reply.changed.set()
            elif event.type == "tool_started":
                await self.send("⚙ " + data["name"])
            elif event.type in ("final", "error"):
                reply.final = data["text"] if event.type == "final" else "Ошибка · " + data["message"]
                reply.changed.set()

    async def _events(self) -> None:
        async for event in self.app.bus.subscribe(self.user):
            try:
                await self._event(event)
            except TelegramAPIError as exc:
                log.warning("telegram.delivery_failed", error_type=type(exc).__name__)
