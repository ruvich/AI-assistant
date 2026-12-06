from __future__ import annotations

import json
from typing import Any

import httpx

from assistant.mcp.jsonrpc import (
    McpError,
    build_notification,
    build_request,
    parse_response,
)
from assistant.observability.logging import get_logger

log = get_logger(__name__)


class StreamableHttpTransport:
    def __init__(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        timeout_s: float = 30.0,
    ):
        self._url = url
        self._extra_headers = headers or {}
        self._timeout_s = timeout_s
        self._client: httpx.AsyncClient | None = None
        self._session_id: str | None = None
        self._protocol_version: str | None = None
        self._next_id = 1
        self._init_params: dict[str, Any] | None = None

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout_s)

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self._extra_headers,
        }
        if self._protocol_version:
            headers["MCP-Protocol-Version"] = self._protocol_version
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    async def _reinitialize(self) -> None:
        if self._init_params is None:
            return
        self._session_id = None
        await self._send_rpc(self._next_id, "initialize", self._init_params, allow_reinit=False)
        self._next_id += 1
        await self.notify("notifications/initialized")

    async def _parse_sse(self, response: httpx.Response, expected_id: int) -> Any:
        data_lines: list[str] = []
        async for raw_line in response.aiter_lines():
            line = raw_line.rstrip("\r\n")
            if not line:
                if data_lines:
                    payload = "\n".join(data_lines)
                    data_lines.clear()
                    try:
                        parsed = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, dict) and parsed.get("id") == expected_id:
                        return parse_response(parsed).result
                continue
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())

        if data_lines:
            payload = "\n".join(data_lines)
            parsed = json.loads(payload)
            if isinstance(parsed, dict) and parsed.get("id") == expected_id:
                return parse_response(parsed).result

        raise McpError(-32000, f"Ответ на запрос id={expected_id} не найден в SSE-потоке")

    async def _send_rpc(
        self,
        req_id: int,
        method: str,
        params: dict[str, Any] | None = None,
        allow_reinit: bool = True,
    ) -> Any:
        if self._client is None:
            await self.start()
        assert self._client is not None

        if method == "initialize" and params is not None:
            self._init_params = params
            if "protocolVersion" in params:
                self._protocol_version = str(params["protocolVersion"])

        body = build_request(req_id, method, params)

        try:
            async with self._client.stream(
                "POST",
                self._url,
                content=body.encode("utf-8"),
                headers=self._build_headers(),
            ) as response:
                if response.status_code == 404 and self._session_id and allow_reinit:
                    log.info("mcp.http.session_expired", url=self._url)
                    await self._reinitialize()
                    return await self._send_rpc(req_id, method, params, allow_reinit=False)

                if response.status_code >= 400:
                    err_body = (await response.aread()).decode("utf-8", errors="replace")[:300]
                    raise McpError(
                        -32000,
                        f"HTTP {response.status_code} от MCP-сервера: {err_body}",
                    )

                new_sid = response.headers.get("Mcp-Session-Id")
                if new_sid:
                    self._session_id = new_sid

                content_type = response.headers.get("Content-Type", "").lower()
                if "text/event-stream" in content_type:
                    return await self._parse_sse(response, req_id)

                raw_bytes = await response.aread()
                resp = parse_response(raw_bytes.decode("utf-8"))
                if isinstance(resp.result, dict) and resp.result.get("protocolVersion"):
                    self._protocol_version = str(resp.result["protocolVersion"])
                return resp.result
        except McpError:
            raise
        except httpx.TimeoutException as exc:
            raise McpError(-32001, f"Таймаут HTTP MCP-запроса {method}") from exc
        except httpx.HTTPError as exc:
            raise McpError(-32000, f"Ошибка HTTP MCP-соединения: {exc}") from exc

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        req_id = self._next_id
        self._next_id += 1
        return await self._send_rpc(req_id, method, params, allow_reinit=True)

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        if self._client is None:
            await self.start()
        assert self._client is not None

        body = build_notification(method, params)
        try:
            resp = await self._client.post(
                self._url,
                content=body.encode("utf-8"),
                headers=self._build_headers(),
            )
            if resp.status_code == 404 and self._session_id:
                await self._reinitialize()
                await self._client.post(
                    self._url,
                    content=body.encode("utf-8"),
                    headers=self._build_headers(),
                )
        except httpx.HTTPError as exc:
            raise McpError(-32000, f"Ошибка отправки уведомления MCP: {exc}") from exc

    async def close(self) -> None:
        if self._client is not None:
            if self._session_id:
                try:
                    await self._client.delete(self._url, headers=self._build_headers())
                except httpx.HTTPError:
                    pass
            await self._client.aclose()
            self._client = None
