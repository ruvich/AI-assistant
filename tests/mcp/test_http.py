from __future__ import annotations

import httpx
import respx

from assistant.mcp.client import McpClient
from assistant.mcp.http_transport import StreamableHttpTransport


@respx.mock
async def test_streamable_http_json_and_reinit() -> None:
    url = "http://127.0.0"
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = request.read().decode("utf-8")

        if '"method": "initialize"' in body:
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": 1 if call_count == 1 else 3,
                    "result": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "http-mock", "version": "1.0"},
                    },
                },
                headers={"Mcp-Session-Id": "sid-1"},
            )

        if '"method": "notifications/initialized"' in body:
            return httpx.Response(202)

        if '"method": "tools/list"' in body:
            if request.headers.get("Mcp-Session-Id") == "sid-1" and call_count == 3:
                return httpx.Response(404, json={"error": "Session expired"})
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "result": {"tools": [{"name": "ping", "description": "pong"}]},
                },
            )

        return httpx.Response(400)

    respx.post(url).mock(side_effect=handler)
    respx.delete(url).mock(return_value=httpx.Response(204))

    transport = StreamableHttpTransport(url=url)
    client = McpClient(transport)
    try:
        await client.initialize()
        tools = await client.list_tools()
        assert len(tools) == 1
        assert tools[0].name == "ping"
    finally:
        await client.close()


@respx.mock
async def test_streamable_http_sse_response() -> None:
    url = "http://127.0.0"

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read().decode("utf-8")
        if '"method": "initialize"' in body:
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {"protocolVersion": "2025-06-18", "serverInfo": {"name": "sse-srv"}},
                },
            )
        if '"method": "notifications/initialized"' in body:
            return httpx.Response(202)
        sse_payload = (
            "event: message\n"
            'data: {"jsonrpc": "2.0", "id": 2, '
            '"result": {"content": [{"type": "text", "text": "42"}]}}\n\n'
        )
        return httpx.Response(
            200,
            content=sse_payload.encode("utf-8"),
            headers={"Content-Type": "text/event-stream"},
        )

    respx.post(url).mock(side_effect=handler)

    client = McpClient(StreamableHttpTransport(url=url))
    try:
        await client.initialize()
        res = await client.call_tool("calc", {})
        assert res.text == "42"
        assert res.isError is False
    finally:
        await client.close()
