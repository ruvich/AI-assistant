import asyncio
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from assistant.config import SandboxCfg, Settings
from assistant.contracts import ExecResult, Shell, ToolContext
from assistant.sandbox.docker_executor import DockerExecutorFactory
from assistant.sandbox.local_executor import LocalExecutor, LocalExecutorFactory, make_executor_factory
from assistant.tools.registry import ToolRegistry
from assistant.tools.shell import RunShellTool
from tests.fakes import FakeExecutor, collect_events


def context(
    tmp_path: Path,
    executor: FakeExecutor,
    accepted: bool = True,
) -> tuple[ToolContext, list[tuple[str, dict[str, Any]]]]:
    requests: list[tuple[str, dict[str, Any]]] = []

    async def approve(summary: str, details: dict[str, Any]) -> bool:
        requests.append((summary, details))
        return accepted

    emit, _ = collect_events()
    return ToolContext(
        user_id="owner",
        session_id="s1",
        task_id="t1",
        workspace=tmp_path,
        executor=executor,
        approve=approve,
        emit=emit,
    ), requests


async def test_allowed_command_formats_output(tmp_path: Path) -> None:
    executor = FakeExecutor(ExecResult(stdout="files\n", stderr="note\n", exit_code=0, duration_ms=9))
    ctx, requests = context(tmp_path, executor)
    registry = ToolRegistry()
    registry.register(RunShellTool())
    tool = registry.get("run_shell")
    assert tool is not None and not registry.validate("run_shell", {"command": "ls"})
    result = await tool.run({"command": "ls"}, ctx)
    assert tool.spec.name == "run_shell" and not tool.spec.destructive
    assert result.ok and "exit_code: 0" in result.content
    assert "--- stdout ---\nfiles" in result.content and "--- stderr ---\nnote" in result.content
    assert result.data["duration_ms"] == 9
    assert not requests
    assert executor.commands == [
        {"cmd": "ls", "shell": "bash", "cwd": ".", "timeout_s": 60, "network": False}
    ]


@pytest.mark.parametrize("accepted", [False, True])
async def test_optional_approval(tmp_path: Path, accepted: bool) -> None:
    executor = FakeExecutor()
    ctx, requests = context(tmp_path, executor, accepted)
    command = "git push " + "x" * 140
    result = await RunShellTool().run({"command": command, "timeout_s": 2}, ctx)
    assert result.ok is accepted
    assert len(requests) == 1
    summary, details = requests[0]
    assert summary.startswith("run_shell: ") and len(summary.removeprefix("run_shell: ")) <= 120
    assert details["command"] == command and details["shell"] == "bash"
    assert details["reason"] and not details["network"]
    assert bool(executor.commands) is accepted


async def test_denied_command_never_reaches_executor(tmp_path: Path) -> None:
    executor = FakeExecutor()
    ctx, requests = context(tmp_path, executor)
    result = await RunShellTool().run({"command": "shutdown", "network": True}, ctx)
    assert not result.ok and result.content.startswith("Команда запрещена политикой:")
    assert not requests and not executor.commands


async def test_shell_and_status(tmp_path: Path) -> None:
    executor = FakeExecutor(
        ExecResult(stdout="", stderr="", exit_code=124, duration_ms=1000, timed_out=True, truncated=True),
        kind="local",
        shells=("pwsh",),
    )
    ctx, requests = context(tmp_path, executor)
    with_wrong_shell = await RunShellTool().run({"command": "ls", "shell": "zsh"}, ctx)
    assert not with_wrong_shell.ok and "pwsh" in with_wrong_shell.content
    assert not requests and not executor.commands
    result = await RunShellTool().run({"command": "Get-ChildItem"}, ctx)
    assert not result.ok
    assert "exit_code: 124" in result.content and "[таймаут]" in result.content
    assert "[вывод обрезан]" in result.content
    assert requests and executor.commands[0]["shell"] == "pwsh"


def test_factory_selects_mode(tmp_path: Path) -> None:
    assert isinstance(make_executor_factory(Settings(workspace_root=tmp_path)), DockerExecutorFactory)
    local = Settings(workspace_root=tmp_path, sandbox=SandboxCfg(mode="local"))
    assert isinstance(make_executor_factory(local), LocalExecutorFactory)


def pick_shell() -> tuple[Shell, str]:
    if os.name == "nt" and shutil.which("pwsh"):
        return "pwsh", "Write-Output"
    if os.name != "nt" and shutil.which("zsh"):
        return "zsh", "echo"
    pytest.skip("Локальная оболочка для этой ОС отсутствует")


async def test_local_shell_workdir_and_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shell, echo = pick_shell()
    monkeypatch.setenv("ASSISTANT_TEST_SENTINEL", "secret-value")
    (tmp_path / "nested").mkdir()
    executor = LocalExecutor(tmp_path, shell=shell)
    with pytest.raises(ValueError, match="workspace"):
        await executor.exec("echo no", shell=shell, cwd="..")
    env_var = "$env:ASSISTANT_TEST_SENTINEL" if shell == "pwsh" else "$ASSISTANT_TEST_SENTINEL"
    result = await executor.exec(f'{echo} "ready:{env_var}"', shell=shell, cwd="nested")
    assert result.exit_code == 0 and result.stdout.strip() == "ready:"
    cwd_command = "(Get-Location).Path" if shell == "pwsh" else "pwd"
    cwd = await executor.exec(cwd_command, shell=shell, cwd="nested")
    assert Path(cwd.stdout.strip()).resolve() == (tmp_path / "nested").resolve()
    await executor.close()


async def test_local_timeout(tmp_path: Path) -> None:
    shell, _ = pick_shell()
    command = "Start-Sleep -Seconds 20" if shell == "pwsh" else "sleep 20"
    executor = LocalExecutor(tmp_path, shell=shell)
    async with asyncio.timeout(8):
        result = await executor.exec(command, shell=shell, timeout_s=1)
    assert result.timed_out and result.exit_code == 124


@pytest.mark.skipif(os.name != "nt", reason="Windows process tree")
async def test_local_timeout_terminates_child(tmp_path: Path) -> None:
    shell, _ = pick_shell()
    executor = LocalExecutor(tmp_path, shell=shell)
    command = (
        "$child = Start-Process -FilePath (Get-Process -Id $PID).Path "
        "-ArgumentList '-NoProfile','-NonInteractive','-Command','Start-Sleep -Seconds 15' "
        "-WindowStyle Hidden -PassThru; Write-Output $child.Id; Start-Sleep -Seconds 15"
    )
    async with asyncio.timeout(10):
        result = await executor.exec(command, shell=shell, timeout_s=3)
    assert result.timed_out and result.exit_code == 124
    pid = int(result.stdout.strip())
    status = await executor.exec(
        f"if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{ exit 1 }}", shell=shell
    )
    assert status.exit_code == 0
