from __future__ import annotations

import asyncio
import os
import re
from typing import Any

import httpx
from pydantic import ValidationError

from assistant.config import McpServerCfg, Settings
from assistant.contracts import ToolContext, ToolResult, ToolSpec
from assistant.mcp.client import McpClient, McpToolInfo
from assistant.mcp.http_transport import StreamableHttpTransport
from assistant.mcp.jsonrpc import McpError
from assistant.mcp.stdio_transport import McpTransport, StdioTransport
from assistant.observability.logging import get_logger
from assistant.tools.registry import ToolRegistry

log = get_logger(__name__)

_SAFE_NAME_RE = re.compile(r"[^a-z0-9_]")


def make_mcp_tool_name(server_name: str, tool_name: str) -> str:
    srv = _SAFE_NAME_RE.sub("_", server_name.lower())
    tl = _SAFE_NAME_RE.sub("_", tool_name.lower())
    full = f"mcp__{srv}__{tl}"
    return full[:64]


class McpTool:
    def __init__(self, server_name: str, client: McpClient, info: McpToolInfo):
        self._client = client
        self._remote_name = info.name
        read_only = bool(info.annotations.get("readOnlyHint", False))
        if read_only:
            destructive = False
        elif "destructiveHint" in info.annotations:
            destructive = bool(info.annotations["destructiveHint"])
        else:
            destructive = True

        schema = dict(info.inputSchema) if info.inputSchema else {"type": "object", "properties": {}}
        if "type" not in schema:
            schema["type"] = "object"
        schema.setdefault("additionalProperties", False)

        desc = info.description.strip() or f"Инструмент {info.name}"
        self.spec = ToolSpec(
            name=make_mcp_tool_name(server_name, info.name),
            description=f"{desc} (MCP-сервер {server_name})",
            parameters=schema,
            read_only=read_only,
            destructive=destructive,
            source=f"mcp:{server_name}",
        )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            res = await self._client.call_tool(self._remote_name, args)
            return ToolResult(ok=not res.isError, content=res.text)
        except (McpError, httpx.HTTPError, OSError, ValueError) as exc:
            return ToolResult(
                ok=False,
                content=f"Ошибка вызова MCP-инструмента {self._remote_name}: {exc}",
            )


class _McpSearchTool:
    def __init__(self, catalog: list[tuple[str, McpClient, McpToolInfo]]):
        self._catalog = catalog
        self.spec = ToolSpec(
            name="mcp_search",
            description="Поиск доступных MCP-инструментов по названию или описанию.",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
            read_only=True,
            destructive=False,
            source="mcp:proxy",
        )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        q = str(args.get("query", "")).lower().strip()
        matches: list[str] = []
        for srv, _, info in self._catalog:
            full_name = make_mcp_tool_name(srv, info.name)
            if not q or q in full_name or q in info.description.lower():
                matches.append(f"- {full_name}: {info.description} (параметры: {info.inputSchema})")
        if not matches:
            return ToolResult(ok=True, content="Подходящих MCP-инструментов не найдено.")
        return ToolResult(ok=True, content="\n".join(matches[:20]))


class _McpCallTool:
    def __init__(self, catalog: list[tuple[str, McpClient, McpToolInfo]]):
        self._by_name = {
            make_mcp_tool_name(srv, info.name): (client, info.name) for srv, client, info in catalog
        }
        self.spec = ToolSpec(
            name="mcp_call",
            description="Вызов найденного через mcp_search инструмента по его полному имени mcp__...",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "arguments": {"type": "object"},
                },
                "required": ["name"],
                "additionalProperties": False,
            },
            read_only=False,
            destructive=True,
            source="mcp:proxy",
        )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        name = str(args.get("name", ""))
        entry = self._by_name.get(name)
        if entry is None:
            return ToolResult(ok=False, content=f"MCP-инструмент {name} не найден.")
        client, remote_name = entry
        try:
            res = await client.call_tool(remote_name, args.get("arguments") or {})
            return ToolResult(ok=not res.isError, content=res.text)
        except (McpError, httpx.HTTPError, OSError, ValueError) as exc:
            return ToolResult(ok=False, content=f"Ошибка вызова {name}: {exc}")


class McpManager:
    MAX_DIRECT_TOOLS = 40

    def __init__(self, settings: Settings, registry: ToolRegistry):
        self._settings = settings
        self._registry = registry
        self._clients: list[McpClient] = []
        self._registered_names: list[str] = []

    def _resolve_env_map(self, raw_map: dict[str, str]) -> dict[str, str]:
        resolved: dict[str, str] = {}
        for key, val in raw_map.items():
            if val.startswith("${") and val.endswith("}"):
                env_name = val[2:-1]
                resolved[key] = os.environ.get(env_name, "")
            else:
                resolved[key] = val
        return resolved

    def _build_transport(self, cfg: McpServerCfg) -> McpTransport:
        if cfg.transport == "stdio":
            if not cfg.command:
                raise ValueError(f"Для stdio-сервера {cfg.name} не указан command")
            env_vars = self._resolve_env_map(cfg.env)
            return StdioTransport(command=cfg.command, env=env_vars, timeout_s=20.0)
        if cfg.transport == "http":
            if not cfg.url:
                raise ValueError(f"Для http-сервера {cfg.name} не указан url")
            headers = self._resolve_env_map(cfg.env)
            return StreamableHttpTransport(url=cfg.url, headers=headers, timeout_s=20.0)
        raise ValueError(f"Неизвестный транспорт MCP: {cfg.transport}")

    async def _connect_one(self, cfg: McpServerCfg) -> tuple[str, McpClient, list[McpToolInfo]] | None:
        try:
            transport = self._build_transport(cfg)
            client = McpClient(transport)
            await asyncio.wait_for(client.initialize(), timeout=20.0)
            tools = await asyncio.wait_for(client.list_tools(), timeout=20.0)
            log.info("mcp.connected", server=cfg.name, tools_count=len(tools))
            return cfg.name, client, tools
        except (McpError, httpx.HTTPError, OSError, ValueError, TimeoutError, ValidationError) as exc:
            log.error("mcp.error", server=cfg.name, error=str(exc))
            return None

    async def start(self) -> None:
        servers = self._settings.mcp_servers
        if not servers:
            return

        results = await asyncio.gather(*(self._connect_one(cfg) for cfg in servers))
        catalog: list[tuple[str, McpClient, McpToolInfo]] = []

        for item in results:
            if item is None:
                continue
            srv_name, client, tools = item
            self._clients.append(client)
            for info in tools:
                catalog.append((srv_name, client, info))

        if len(catalog) > self.MAX_DIRECT_TOOLS:
            for proxy_tool in (_McpSearchTool(catalog), _McpCallTool(catalog)):
                self._registry.register(proxy_tool)
                self._registered_names.append(proxy_tool.spec.name)
            return

        for srv_name, client, info in catalog:
            tool = McpTool(srv_name, client, info)
            self._registry.register(tool)
            self._registered_names.append(tool.spec.name)

    async def close(self) -> None:
        for name in self._registered_names:
            self._registry.unregister(name)
        self._registered_names.clear()

        for client in self._clients:
            try:
                await client.close()
            except (McpError, httpx.HTTPError, OSError) as exc:
                log.debug("mcp.close_error", error=str(exc))
        self._clients.clear()
