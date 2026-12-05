from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Protocol

from pydantic import ValidationError

from assistant.mcp.jsonrpc import (
    McpError,
    build_notification,
    build_request,
    parse_response,
)
from assistant.observability.logging import get_logger

log = get_logger(__name__)


class McpTransport(Protocol):
    async def start(self) -> None: ...
    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any: ...
    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None: ...
    async def close(self) -> None: ...


class StdioTransport:
    def __init__(
        self,
        command: list[str],
        env: dict[str, str] | None = None,
        timeout_s: float = 30.0,
    ):
        self._command = command
        self._extra_env = env or {}
        self._timeout_s = timeout_s
        self._proc: asyncio.subprocess.Process | None = None
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._next_id = 1
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._closed = False

    async def start(self) -> None:
        if not self._command:
            raise McpError(-32000, "Пустая команда для MCP stdio-сервера")

        safe_env: dict[str, str] = {}
        if "PATH" in os.environ:
            safe_env["PATH"] = os.environ["PATH"]
        if "SYSTEMROOT" in os.environ:
            safe_env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        safe_env.update(self._extra_env)

        try:
            self._proc = await asyncio.create_subprocess_exec(
                *self._command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=safe_env,
            )
        except OSError as exc:
            raise McpError(-32000, f"Не удалось запустить MCP-сервер: {exc}") from exc

        self._reader_task = asyncio.create_task(self._read_stdout())
        self._stderr_task = asyncio.create_task(self._read_stderr())

    async def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                line = await self._proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    data = json.loads(text)
                except json.JSONDecodeError:
                    log.debug("mcp.stdio.invalid_json", line=text[:200])
                    continue

                req_id = data.get("id")
                if req_id is None:
                    continue

                fut = self._pending.pop(req_id, None)
                if fut is None or fut.done():
                    continue

                try:
                    resp = parse_response(data)
                    fut.set_result(resp.result)
                except (McpError, ValidationError) as exc:
                    fut.set_exception(exc)
        finally:
            self._fail_all_pending("Процесс MCP-сервера завершился")

    async def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        while True:
            line = await self._proc.stderr.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="replace").rstrip()
            if text:
                log.debug("mcp.stdio.stderr", line=text)

    def _fail_all_pending(self, reason: str) -> None:
        for req_id, fut in list(self._pending.items()):
            if not fut.done():
                fut.set_exception(McpError(-32000, reason))
        self._pending.clear()

    async def _write_line(self, payload: str) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.returncode is not None:
            raise McpError(-32000, "MCP-сервер не запущен или уже завершился")
        try:
            self._proc.stdin.write((payload + "\n").encode("utf-8"))
            await self._proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            raise McpError(-32000, f"Ошибка записи в stdin MCP-сервера: {exc}") from exc

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        if self._proc is None:
            await self.start()

        req_id = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending[req_id] = fut

        try:
            await self._write_line(build_request(req_id, method, params))
            return await asyncio.wait_for(fut, timeout=self._timeout_s)
        except TimeoutError as exc:
            self._pending.pop(req_id, None)
            raise McpError(-32001, f"Таймаут MCP-запроса {method} ({self._timeout_s} с)") from exc
        except Exception:
            self._pending.pop(req_id, None)
            raise

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        if self._proc is None:
            await self.start()
        await self._write_line(build_notification(method, params))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._fail_all_pending("Транспорт MCP закрыт")

        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            if self._proc.returncode is None:
                self._proc.terminate()
                try:
                    await asyncio.wait_for(self._proc.wait(), timeout=3.0)
                except TimeoutError:
                    self._proc.kill()
                    await self._proc.wait()

        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
