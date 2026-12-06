from __future__ import annotations

import argparse
import json
import sys
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import uvicorn
from fastapi import FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse

NOTES_FILE = Path(tempfile.gettempdir()) / "assistant_mcp_notes.txt"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_time",
        "description": "Возвращает текущее время в указанном часовом поясе.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "timezone": {"type": "string", "description": "Часовой пояс, например Asia/Tomsk"},
            },
            "required": ["timezone"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "add",
        "description": "Складывает два числа a и b.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "a": {"type": "number"},
                "b": {"type": "number"},
            },
            "required": ["a", "b"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "write_note",
        "description": "Дописывает заметку во временный файл.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        "annotations": {"destructiveHint": True},
    },
]


def _execute_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "get_time":
        tz_name = str(args.get("timezone", "UTC"))
        try:
            now = datetime.now(ZoneInfo(tz_name))
            return {
                "content": [{"type": "text", "text": now.strftime("%Y-%m-%d %H:%M:%S %Z")}],
                "isError": False,
            }
        except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
            return {"content": [{"type": "text", "text": f"Неверный часовой пояс: {exc}"}], "isError": True}

    if name == "add":
        total = args["a"] + args["b"]
        if isinstance(total, float) and total.is_integer():
            total = int(total)
        return {"content": [{"type": "text", "text": str(total)}], "isError": False}

    if name == "write_note":
        text = str(args.get("text", ""))
        with NOTES_FILE.open("a", encoding="utf-8") as fh:
            fh.write(text + "\n")
        return {"content": [{"type": "text", "text": f"Заметка сохранена: {text}"}], "isError": False}

    return {"content": [{"type": "text", "text": f"Неизвестный инструмент: {name}"}], "isError": True}


def handle_rpc(msg: dict[str, Any]) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if req_id is None:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mcp-test-server", "version": "1.0.0"},
            },
        }

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": TOOLS},
        }

    if method == "tools/call":
        name = str(params.get("name", ""))
        args = params.get("arguments") or {}
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": _execute_tool(name, args),
        }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_stdio() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_rpc(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def create_http_app() -> FastAPI:
    app = FastAPI()
    sessions: set[str] = set()

    @app.post("/mcp")
    async def mcp_endpoint(
        request: Request,
        mcp_session_id: str | None = Header(default=None),
    ) -> Response:
        body = await request.json()
        method = body.get("method")

        if method == "initialize":
            sid = uuid.uuid4().hex
            sessions.add(sid)
            resp = handle_rpc(body)
            return JSONResponse(content=resp, headers={"Mcp-Session-Id": sid})

        if mcp_session_id is not None and mcp_session_id not in sessions:
            return JSONResponse(status_code=404, content={"error": "Session not found"})

        resp = handle_rpc(body)
        if resp is None:
            return Response(status_code=202)
        headers = {"Mcp-Session-Id": mcp_session_id} if mcp_session_id else {}
        return JSONResponse(content=resp, headers=headers)

    @app.delete("/mcp")
    async def mcp_delete(mcp_session_id: str | None = Header(default=None)) -> Response:
        if mcp_session_id:
            sessions.discard(mcp_session_id)
        return Response(status_code=204)

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--stdio", action="store_true")
    group.add_argument("--http", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8931)
    args = parser.parse_args()

    if args.stdio:
        run_stdio()
    else:
        uvicorn.run(create_http_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
