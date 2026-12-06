"""Инструменты долговременной памяти. Владельца определяет контекст задачи."""

from typing import Any

from assistant.contracts import LongTermMemory, ToolContext, ToolResult, ToolSpec


class RememberTool:
    spec = ToolSpec(
        name="remember",
        description="Сохрани устойчивый факт о владельце одним предложением. Не передавай пароли и секреты.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "minLength": 1},
                "tags": {"type": "array", "items": {"type": "string"}, "default": []},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        read_only=False,
    )

    def __init__(self, memory: LongTermMemory) -> None:
        self.memory = memory

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        key = await self.memory.remember(ctx.user_id, args["text"], args.get("tags"))
        return ToolResult(ok=True, content=f"Факт сохранён (id {key}).", data={"id": key})


class RecallTool:
    spec = ToolSpec(
        name="recall",
        description="Найди факты о владельце по смыслу и ключевым словам. Возвращает идентификаторы для forget.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
                "k": {"type": "integer", "minimum": 1, "default": 5},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        read_only=True,
    )

    def __init__(self, memory: LongTermMemory) -> None:
        self.memory = memory

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        items = await self.memory.recall(ctx.user_id, args["query"], args.get("k", 5))
        lines = [f"{item.id} · {item.text}" for item in items]
        return ToolResult(
            ok=True,
            content="\n".join(lines) or "Фактов не найдено.",
            data={"items": [item.model_dump(mode="json") for item in items]},
        )


class ForgetTool:
    spec = ToolSpec(
        name="forget",
        description="Удали из долговременной памяти факт по идентификатору из recall. Требует подтверждения.",
        parameters={
            "type": "object",
            "properties": {"memory_id": {"type": "integer", "minimum": 1}},
            "required": ["memory_id"],
            "additionalProperties": False,
        },
        read_only=False,
        destructive=True,
    )

    def __init__(self, memory: LongTermMemory) -> None:
        self.memory = memory

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        deleted = await self.memory.forget(ctx.user_id, args["memory_id"])
        return ToolResult(ok=deleted, content="Факт удалён." if deleted else "Факт не найден.")
