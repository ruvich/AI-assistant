from __future__ import annotations

import sys
from pathlib import Path

from assistant.config import McpServerCfg, Settings
from assistant.contracts import ToolContext
from assistant.mcp.manager import McpManager
from assistant.tools.registry import ToolRegistry
from tests.fakes import FakeExecutor, approve_yes


async def _dummy_emit(_event: object) -> None:
    return None


def _make_ctx() -> ToolContext:
    return ToolContext(
        user_id="owner",
        session_id="s_test",
        task_id="t_test",
        workspace=Path("."),
        executor=FakeExecutor(),
        approve=approve_yes,
        emit=_dummy_emit,
    )


async def test_mcp_manager_registers_tools_and_skips_broken_server() -> None:
    settings = Settings(
        mcp_servers=[
            McpServerCfg(
                name="demo",
                transport="stdio",
                command=[sys.executable, "scripts/mcp_test_server.py", "--stdio"],
            ),
            McpServerCfg(
                name="broken",
                transport="http",
                url="http://127.0.0",
            ),
        ]
    )
    registry = ToolRegistry()
    manager = McpManager(settings, registry)

    try:
        await manager.start()

        add_tool = registry.get("mcp__demo__add")
        assert add_tool is not None
        assert add_tool.spec.read_only is True
        assert add_tool.spec.destructive is False

        note_tool = registry.get("mcp__demo__write_note")
        assert note_tool is not None
        assert note_tool.spec.destructive is True

        res = await add_tool.run({"a": 10, "b": 15}, _make_ctx())
        assert res.ok is True
        assert res.content == "25"
    finally:
        await manager.close()

    assert registry.get("mcp__demo__add") is None
