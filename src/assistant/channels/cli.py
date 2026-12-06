"""Терминальный клиент. Сессии, задачи и подтверждения принадлежат HTTP-серверу."""

import asyncio
import json
import re
from collections.abc import AsyncIterator
from pathlib import Path
from urllib.parse import quote

import httpx
from prompt_toolkit import PromptSession
from prompt_toolkit.application import get_app_session
from prompt_toolkit.document import Document
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.patch_stdout import patch_stdout
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from assistant.config import Settings
from assistant.contracts import AgentEvent

HELP = """Диалоги
/new             Новый диалог
/sessions        Список диалогов
/resume [id]     Продолжить указанный или последний диалог любого канала

Контекст и задачи
/context         Использование окна контекста
/compact         Сжать историю
/stop            Остановить текущую задачу
/memory [запрос] Последние факты или поиск по памяти
/reminders       Активные задания

/help            Показать команды
/exit            Выйти
Alt+Enter        Новая строка
Ctrl+C           Остановить задачу, повторно — выйти
Другие команды, например /hello, передаются ассистенту."""


def clean(value: object) -> str:
    """Не передавать терминалу управляющие последовательности из ответов."""
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", str(value).replace("\r\n", "\n"))


def prompts() -> tuple[PromptSession, PromptSession]:
    path = Path("data/.cli_history")
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = KeyBindings()

    @keys.add("escape", "enter")
    def newline(event):
        event.current_buffer.insert_text("\n")

    # Явный вывод сохраняет одно приложение PromptSession даже при TERM=dumb.
    # Иначе prompt_async создаёт временное приложение, которое нельзя прервать через prompt.app.
    output = get_app_session().output
    return PromptSession(history=FileHistory(str(path)), key_bindings=keys, output=output), PromptSession(
        output=output
    )


class PromptChanged(Exception):
    """Переключить ввод между сообщением и подтверждением."""


class ApiError(Exception):
    pass


def check(response: httpx.Response) -> None:
    if response.is_success:
        return
    if response.status_code == 401:
        raise ApiError("Проверьте ASSISTANT_API_TOKEN клиента и сервера.")
    try:
        message = response.json()["message"]
    except (ValueError, KeyError, TypeError):
        message = response.reason_phrase
    raise ApiError(f"HTTP {response.status_code} · {message}")


async def events(response: httpx.Response) -> AsyncIterator[AgentEvent]:
    data = []
    async for line in response.aiter_lines():
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif not line and data:
            yield AgentEvent.model_validate_json("\n".join(data))
            data.clear()


class Chat:
    def __init__(self, client: httpx.AsyncClient, console: Console):
        self.client = client
        self.console = console
        self.session_id = ""
        self.partial = ""
        self.approval: str | None = None
        self.tasks: dict[str, list[str]] = {}
        self._finished: set[str] = set()
        self._recovered: set[str] = set()
        self._submitting = False
        self._prompt: PromptSession | None = None
        self._draft = Document()
        self.ready = asyncio.Event()

    def say(self, value: object, style: str = "") -> None:
        self.console.print(Text(clean(value), style=style))

    def banner(self, name: str) -> None:
        self.console.print(
            Panel(
                "Enter — отправить    Alt+Enter — новая строка\n/help — команды    /exit — выход",
                title=Text(clean(name), style="bold cyan"),
                border_style="cyan",
                title_align="left",
            )
        )

    async def request(self, path: str, body: dict | None = None, **params) -> dict:
        if body is None:
            response = await self.client.get(path, params=params)
        else:
            response = await self.client.post(path, json=body)
        check(response)
        return response.json()

    def prompt(self) -> str:
        prefix = self.partial + "\n" if self.partial else ""
        return prefix + ("Разрешить? [y/N] " if self.approval else "› ")

    def _switch(self, key: str | None) -> None:
        if key == self.approval:
            return
        previous = self.approval
        self.approval = key
        prompt = self._prompt
        if prompt and prompt.app.is_running and not prompt.app.is_done:
            if previous is None:
                self._draft = prompt.default_buffer.document
            prompt.app.exit(exception=PromptChanged)

    def _flush(self) -> None:
        if self.partial:
            self.say(self.partial)
            self.partial = ""

    def handle(self, event: AgentEvent) -> None:
        kind, data, sid, key = event.type, event.data, event.session_id, event.task_id
        if kind == "notification":
            if key and data.get("source") == "system":
                if key in self._recovered:
                    return
                self._recovered.add(key)
                if sid and key in self.tasks.get(sid, []):
                    self.tasks[sid].remove(key)
            self.say(data["text"], "blue")
            return
        if sid and key:
            if kind in ("task_started", "approval_request"):
                active = self.tasks.setdefault(sid, [])
                if key in active:
                    active.remove(key)
                active.insert(0, key)
            elif kind in ("final", "error"):
                if key in self.tasks.get(sid, []):
                    self.tasks[sid].remove(key)
                if self._submitting:
                    self._finished.add(key)
        if sid != self.session_id:
            return
        if kind == "text_delta":
            # Последнюю незавершённую строку рисует prompt_toolkit над редактируемым вводом.
            lines, sep, self.partial = (self.partial + clean(data["text"])).rpartition("\n")
            if sep:
                self.say(lines)
        else:
            self._flush()
        if kind == "tool_started":
            args = data["arguments"]
            detail = args.get("command") or json.dumps(args, ensure_ascii=False)
            self.say(f"→ {data['name']}: {detail}", "dim")
        elif kind == "tool_finished":
            mark = "✓" if data["ok"] else "✗"
            self.say(f"{mark} {data['name']}: {data['preview']}", "green" if data["ok"] else "red")
        elif kind == "approval_request":
            details = json.dumps(data["details"], ensure_ascii=False, indent=2)
            self.console.print(
                Panel(
                    Text(clean(data["summary"] + "\n" + details)),
                    title="Подтверждение",
                    border_style="yellow",
                )
            )
            self._switch(data["request_id"])
        elif kind == "approval_resolved":
            if self.approval == data["request_id"]:
                self._switch(None)
            result = "Разрешено" if data["allowed"] else "Отклонено"
            source = "время ожидания истекло" if data["by"] == "timeout" else f"решено в {data['by']}"
            self.say(f"{result} · {source}", "yellow")
        elif kind == "final":
            self.console.rule("Ответ")
            self.console.print(Markdown(clean(data["text"])))
            usage = data["usage"]
            cost = usage.get("cost_usd")
            price = f"${cost:.6f}".rstrip("0").rstrip(".") if cost is not None else "нет данных"
            self.say(
                f"Токены · вход {usage['input_tokens']} · выход {usage['output_tokens']} · стоимость {price}",
                "dim",
            )
        elif kind == "error":
            self.say(data["message"], "red")
        if self._prompt:
            self._prompt.app.invalidate()

    async def listen(self) -> None:
        delay = 1
        while True:
            connected = None
            try:
                async with self.client.stream(
                    "GET",
                    "events",
                    headers={"Accept": "text/event-stream"},
                    timeout=httpx.Timeout(10, read=45),
                ) as response:
                    if 400 <= response.status_code < 500 and response.status_code not in (408, 429):
                        await response.aread()
                        check(response)
                    response.raise_for_status()
                    self.ready.set()
                    connected = asyncio.get_running_loop().time()
                    async for event in events(response):
                        delay = 1
                        self.handle(event)
            except (httpx.HTTPError, ValueError):
                pass
            if connected is not None and asyncio.get_running_loop().time() - connected >= 15:
                delay = 1
            self.say(f"Связь с сервером прервана. Повтор через {delay} с.", "yellow")
            await asyncio.sleep(delay)
            delay = min(delay * 2, 8)

    async def answer(self, key: str, line: str) -> None:
        if self.approval != key:
            return
        choice = line.strip().lower()
        if choice not in ("", "y", "yes", "n", "no"):
            self.say("Введите y или n. Enter отклоняет запрос.", "yellow")
            return
        response = await self.client.post(
            f"approvals/{quote(key, safe='')}", json={"allowed": choice in ("y", "yes")}
        )
        if response.status_code in (404, 409):
            self.say("Запрос уже решён или недоступен.", "yellow")
        else:
            check(response)
        if self.approval == key:
            self._switch(None)

    async def open_session(self, *, resume: bool = False, session_id: str | None = None) -> None:
        history = []
        if resume or session_id:
            sid = session_id or (await self.request("sessions/latest"))["id"]
            history = (await self.request(f"sessions/{quote(sid, safe='')}/messages"))["content"][-10:]
        else:
            sid = (await self.request("sessions", {"channel": "cli"}))["id"]
        self._flush()
        self._switch(None)
        self.session_id = sid
        self.say(f"Диалог {sid}", "bold cyan")
        for message in history:
            content = message.get("content") or json.dumps(message.get("tool_calls", []), ensure_ascii=False)
            self.say(f"{message['role']} · {content}")

    async def stop(self) -> None:
        active = self.tasks.get(self.session_id, [])
        if not active:
            self.say("Нет активной задачи.")
            return
        key = active[0]
        response = await self.client.post(f"tasks/{quote(key, safe='')}/cancel")
        if response.status_code in (404, 409):
            self.say("Задача уже завершена или недоступна.")
        else:
            check(response)
            self.say("Запрошена отмена задачи.", "yellow")
        if key in active:
            active.remove(key)
        self._flush()
        self._switch(None)

    async def interrupt(self) -> bool:
        if not self.tasks.get(self.session_id):
            return False
        await self.stop()
        return True

    async def command(self, line: str) -> bool:
        parts = line.strip().split(maxsplit=1)
        if not parts:
            return True
        cmd = parts[0]
        arg = parts[1] if len(parts) > 1 else ""
        path = f"sessions/{quote(self.session_id, safe='')}"
        if cmd == "/exit":
            return False
        if cmd == "/help":
            self.say(HELP)
        elif cmd == "/new":
            await self.open_session()
        elif cmd == "/resume":
            await self.open_session(resume=True, session_id=arg)
        elif cmd == "/sessions":
            table = Table("ID", "Канал", "Название", "Обновлено", title="Диалоги")
            for row in (await self.request("sessions"))["content"]:
                table.add_row(*(Text(clean(row[k] or "—")) for k in ("id", "channel", "title", "updated_at")))
            self.console.print(table)
        elif cmd == "/context":
            counts = await self.request(path + "/context")
            total, window = counts["total"], counts["window"]
            table = Table("Контекст", "Токены")
            for name, count in counts.items():
                table.add_row(name, str(count))
            self.console.print(table)
            self.console.print(ProgressBar(total=window, completed=total))
            self.say(f"{total} из {window} · {total / max(window, 1):.0%}")
        elif cmd == "/compact":
            result = await self.request(path + "/compact", {})
            self.say(f"Контекст · {result['before']} → {result['after']} токенов")
        elif cmd == "/stop":
            await self.stop()
        elif cmd == "/memory":
            rows = (await self.request("memories", **({"q": arg} if arg else {})))["content"]
            if not rows:
                self.say("Фактов не найдено.")
            for row in rows:
                self.say(f"{row['id']} · {row['text']}")
        elif cmd == "/reminders":
            rows = (await self.request("jobs"))["content"]
            if not rows:
                self.say("Нет активных заданий.")
            for row in rows:
                payload = row["payload"]
                self.say(
                    f"{row['id']} · {row['next_run_at']} · {payload.get('text') or payload.get('prompt', '')}"
                )
        else:
            # Событие final короткой задачи может прийти раньше ответа POST.
            self._finished.clear()
            self._submitting = True
            try:
                result = await self.request(
                    "tasks", {"session_id": self.session_id, "text": line, "channel": "cli"}
                )
                key = result["task_id"]
                active = self.tasks.setdefault(self.session_id, [])
                if key not in self._finished and key not in active:
                    active.append(key)
            finally:
                self._submitting = False
        return True

    async def interact(self) -> None:
        normal, confirm = prompts()
        interrupted = False
        while True:
            key = self.approval
            prompt = confirm if key else normal
            try:
                self._prompt = prompt
                try:
                    line = await prompt.prompt_async(self.prompt, default="" if key else self._draft)
                finally:
                    self._prompt = None
                interrupted = False
                if not key:
                    self._draft = Document()
                if key and line.strip() not in ("/exit", "/stop"):
                    await self.answer(key, line)
                elif not await self.command(line):
                    return
            except PromptChanged:
                continue
            except EOFError:
                return
            except KeyboardInterrupt:
                if interrupted:
                    return
                interrupted = True
                try:
                    if not await self.interrupt():
                        return
                except (ApiError, httpx.HTTPError) as exc:
                    self.say(exc, "red")
            except (ApiError, httpx.HTTPError) as exc:
                self.say(exc, "red")


async def run_chat(settings: Settings, *, resume: bool = False, session_id: str | None = None) -> None:
    url = f"http://{settings.server.host}:{settings.server.port}/api/v1/"
    console = Console()
    try:
        token = settings.secret("ASSISTANT_API_TOKEN")
        async with httpx.AsyncClient(
            base_url=url, headers={"Authorization": f"Bearer {token}"}, timeout=30, trust_env=False
        ) as client:
            chat = Chat(client, console)
            chat.banner(settings.app.name)
            await chat.open_session(resume=resume, session_id=session_id)
            with patch_stdout(raw=True):
                reader = asyncio.create_task(chat.listen())
                ready = asyncio.create_task(chat.ready.wait())
                try:
                    await asyncio.wait((reader, ready), return_when=asyncio.FIRST_COMPLETED)
                    if reader.done():
                        await reader
                    interaction = asyncio.create_task(chat.interact())
                    try:
                        done, _ = await asyncio.wait(
                            (reader, interaction), return_when=asyncio.FIRST_COMPLETED
                        )
                        for job in done:
                            await job
                    finally:
                        interaction.cancel()
                        await asyncio.gather(interaction, return_exceptions=True)
                finally:
                    reader.cancel()
                    ready.cancel()
                    await asyncio.gather(reader, ready, return_exceptions=True)
    except httpx.RequestError as exc:
        raise SystemExit(f"Сервер {url} недоступен. Запустите assistant serve.") from exc
    except (ApiError, RuntimeError) as exc:
        raise SystemExit(clean(exc)) from exc
