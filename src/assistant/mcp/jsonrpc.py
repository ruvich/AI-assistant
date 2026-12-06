from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel


class McpError(Exception):
    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(f"MCP JSON-RPC error {code}: {message}")
        self.code = code
        self.message = message
        self.data = data


class JsonRpcResponse(BaseModel):
    jsonrpc: str = "2.0"
    id: int | str | None = None
    result: Any = None
    error: dict[str, Any] | None = None


def build_request(req_id: int | str, method: str, params: dict[str, Any] | None = None) -> str:
    payload: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": method,
    }
    if params is not None:
        payload["params"] = params
    return json.dumps(payload, ensure_ascii=False)


def build_notification(method: str, params: dict[str, Any] | None = None) -> str:
    payload: dict[str, Any] = {
        "jsonrpc": "2.0",
        "method": method,
    }
    if params is not None:
        payload["params"] = params
    return json.dumps(payload, ensure_ascii=False)


def parse_response(raw: str | dict[str, Any]) -> JsonRpcResponse:
    data = json.loads(raw) if isinstance(raw, str) else raw
    resp = JsonRpcResponse.model_validate(data)
    if resp.error is not None:
        code = int(resp.error.get("code", -32603))
        msg = str(resp.error.get("message", "Unknown JSON-RPC error"))
        raise McpError(code=code, message=msg, data=resp.error.get("data"))
    return resp
