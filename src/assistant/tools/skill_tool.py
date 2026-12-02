"""Инструмент load_skill: модель подгружает полное описание навыка по имени из индекса (CORE-06)."""

from __future__ import annotations

from typing import Any

from assistant.contracts import ToolContext, ToolResult, ToolSpec
from assistant.core.skills import SkillRegistry

MAX_LISTED_FILES = 50


class LoadSkillTool:
    spec = ToolSpec(
        name="load_skill",
        description=(
            "Загружает полную инструкцию навыка из списка «Навыки». "
            "Вызывай первым, когда задача подходит под описание навыка, и следуй загруженной инструкции."
        ),
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Имя навыка из списка, например hello"}},
            "required": ["name"],
            "additionalProperties": False,
        },
        read_only=True,
    )

    def __init__(self, skills: SkillRegistry) -> None:
        self.skills = skills

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        name = str(args["name"])
        skill = self.skills.get(name)
        if skill is None:
            available = ", ".join(self.skills.names()) or "нет"
            return ToolResult(ok=False, content=f"Навык {name} не найден. Доступные: {available}")

        files = skill.files()
        if files:
            shown = files[:MAX_LISTED_FILES]
            more = f" … и ещё {len(files) - len(shown)}" if len(files) > len(shown) else ""
            files_line = "Файлы навыка: " + ", ".join(shown) + more
        else:
            files_line = "Других файлов в навыке нет."
        content = (
            f"{skill.body}\n\n{files_line}\n"
            f"Файлы навыка доступны в песочнице по пути /skills/{skill.name}/ (только чтение)"
        )
        return ToolResult(ok=True, content=content, data={"skill": skill.name, "files": len(files)})
