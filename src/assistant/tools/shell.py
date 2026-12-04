"""Shell tool that requests approval before handing a command to the executor."""

from __future__ import annotations

from typing import Any

from assistant.contracts import ToolContext, ToolResult, ToolSpec
from assistant.sandbox.policy import classify


class RunShellTool:
    spec = ToolSpec(
        name="run_shell",
        description=(
            'Выполняет команду в рабочем каталоге. Песочница — Linux. Для PowerShell передай shell="pwsh".'
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "minLength": 1},
                "shell": {"type": "string", "enum": ["bash", "pwsh", "zsh"], "default": "bash"},
                "cwd": {"type": "string", "default": "."},
                "timeout_s": {"type": "integer", "minimum": 1, "default": 60},
                "network": {"type": "boolean", "default": False},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        destructive=False,
    )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        command = args["command"]
        shells = ctx.executor.shells
        default_shell = "bash" if "bash" in shells or not shells else shells[0]
        shell = args.get("shell", default_shell)
        if shell not in shells:
            return ToolResult(
                ok=False, content=f"Оболочка {shell} недоступна. Доступны: {', '.join(shells)}."
            )
        network = args.get("network", False)
        decision = classify(command, shell, network, ctx.executor.kind)
        if decision.action == "deny":
            return ToolResult(ok=False, content=f"Команда запрещена политикой: {decision.reason}")
        if decision.action == "ask":
            command_preview = command if len(command) <= 120 else command[:119] + "…"
            approved = await ctx.approve(
                f"run_shell: {command_preview}",
                {"command": command, "shell": shell, "reason": decision.reason, "network": network},
            )
            if not approved:
                return ToolResult(ok=False, content="Пользователь отклонил запуск команды.")

        try:
            result = await ctx.executor.exec(
                command,
                shell=shell,
                cwd=args.get("cwd", "."),
                timeout_s=args.get("timeout_s", 60),
                network=network,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            return ToolResult(ok=False, content=f"Ошибка выполнения команды: {exc}")
        parts = [f"exit_code: {result.exit_code}"]
        if result.timed_out:
            parts.append("[таймаут]")
        if result.truncated:
            parts.append("[вывод обрезан]")
        parts.extend(("--- stdout ---", result.stdout, "--- stderr ---", result.stderr))
        return ToolResult(
            ok=result.exit_code == 0 and not result.timed_out,
            content="\n".join(parts),
            data={
                "exit_code": result.exit_code,
                "duration_ms": result.duration_ms,
                "timed_out": result.timed_out,
                "truncated": result.truncated,
            },
        )
