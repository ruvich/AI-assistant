from __future__ import annotations

import sys

import pytest

from assistant.mcp.client import McpClient
from assistant.mcp.jsonrpc import McpError
from assistant.mcp.stdio_transport import StdioTransport


async def test_stdio_client_full_flow() -> None:
    transport = StdioTransport(
        command=[sys.executable, "scripts/mcp_test_server.py", "--stdio"],
        timeout_s=5.0,
    )
    client = McpClient(transport)
    try:
        await client.initialize()
        assert client.server_info["name"] == "mcp-test-server"

        tools = await client.list_tools()
        names = [t.name for t in tools]
        assert names == ["get_time", "add", "write_note"]

        add_res = await client.call_tool("add", {"a": 2, "b": 3})
        assert add_res.isError is False
        assert add_res.text == "5"

        time_res = await client.call_tool("get_time", {"timezone": "Asia/Tomsk"})
        assert time_res.isError is False
        assert len(time_res.text) > 0
    finally:
        await client.close()


async def test_stdio_server_crash_raises_mcp_error() -> None:
    transport = StdioTransport(
        command=[sys.executable, "-c", "import sys; sys.exit(1)"],
        timeout_s=2.0,
    )
    client = McpClient(transport)
    try:
        with pytest.raises(McpError):
            await client.initialize()
    finally:
        await client.close()
