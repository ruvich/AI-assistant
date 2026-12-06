from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import Any

from pydantic import BaseModel, Field

from assistant.mcp.stdio_transport import McpTransport


def _package_version() -> str:
    try:
        return version("assistant")
    except PackageNotFoundError:
        return "0.1.0"


class McpToolInfo(BaseModel):
    name: str
    description: str = ""
    inputSchema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}, "additionalProperties": False}
    )
    annotations: dict[str, Any] = Field(default_factory=dict)


class McpCallResult(BaseModel):
    text: str
    isError: bool = False


class McpClient:
    PROTOCOL_VERSION = "2025-06-18"

    def __init__(self, transport: McpTransport):
        self._transport = transport
        self.server_info: dict[str, Any] = {}
        self.capabilities: dict[str, Any] = {}
        self.protocol_version: str = self.PROTOCOL_VERSION

    async def initialize(self) -> None:
        await self._transport.start()
        res = await self._transport.request(
            "initialize",
            {
                "protocolVersion": self.PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {
                    "name": "assistant",
                    "version": _package_version(),
                },
            },
        )
        if isinstance(res, dict):
            self.server_info = res.get("serverInfo") or {}
            self.capabilities = res.get("capabilities") or {}
            if res.get("protocolVersion"):
                self.protocol_version = str(res["protocolVersion"])

        await self._transport.notify("notifications/initialized")

    async def list_tools(self) -> list[McpToolInfo]:
        tools: list[McpToolInfo] = []
        cursor: str | None = None

        while True:
            params: dict[str, Any] = {}
            if cursor is not None:
                params["cursor"] = cursor

            res = await self._transport.request("tools/list", params or None)
            if not isinstance(res, dict):
                break

            for raw_tool in res.get("tools") or []:
                tools.append(McpToolInfo.model_validate(raw_tool))

            next_cursor = res.get("nextCursor")
            if not next_cursor:
                break
            cursor = str(next_cursor)

        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> McpCallResult:
        res = await self._transport.request(
            "tools/call",
            {
                "name": name,
                "arguments": arguments or {},
            },
        )
        if not isinstance(res, dict):
            return McpCallResult(text=str(res), isError=False)

        parts: list[str] = []
        for item in res.get("content") or []:
            if not isinstance(item, dict):
                parts.append(str(item))
                continue
            ctype = item.get("type")
            if ctype == "text":
                parts.append(str(item.get("text", "")))
            elif ctype == "image":
                parts.append("[изображение]")
            elif ctype == "resource":
                res_obj = item.get("resource") or {}
                uri = res_obj.get("uri") or item.get("uri") or "unknown"
                parts.append(f"[ресурс {uri}]")
            else:
                parts.append(str(item))

        return McpCallResult(
            text="\n".join(parts),
            isError=bool(res.get("isError", False)),
        )

    async def close(self) -> None:
        await self._transport.close()
