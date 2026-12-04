from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest

from assistant.config import SandboxCfg, Settings
from assistant.contracts import ExecResult, Executor
from assistant.sandbox import docker_executor as sandbox

CONTAINER_ID = "a" * 64


def done(stdout: str = "", *, stderr: str = "", code: int = 0, timed_out: bool = False) -> ExecResult:
    return ExecResult(stdout=stdout, stderr=stderr, exit_code=code, duration_ms=0, timed_out=timed_out)


class DockerProbe:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.labels: dict[str, str] | None = None
        self.running = True
        self.command_result = done("hello\n")

    async def __call__(self, *args: str, timeout_s: float = 30) -> ExecResult:
        self.calls.append(args)
        if args[:2] == ("container", "inspect"):
            if self.labels is None:
                return done(stderr="Error: No such container", code=1)
            return done(f"{CONTAINER_ID} {str(self.running).lower()} {json.dumps(self.labels)}\n")
        if args[0] == "run" and "-d" in args:
            self.labels = {"assistant": "sandbox", "assistant.owner": "owner"}
            self.running = True
            return done(f"{CONTAINER_ID}\n")
        if args[0] == "rm":
            if args[-1] == CONTAINER_ID:
                self.labels = None
            return done()
        if args[0] == "ps":
            return done(f"{CONTAINER_ID}\n")
        return self.command_result


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    skills = tmp_path / "skills with spaces"
    skills.mkdir()
    (skills / "fixture.txt").write_text("read only", encoding="utf-8")
    return Settings(
        workspace_root=tmp_path / "workspaces",
        skills_dirs=[skills],
        sandbox=SandboxCfg(default_timeout_s=3, max_timeout_s=10),
    )


@pytest.fixture
def probe(monkeypatch: pytest.MonkeyPatch) -> DockerProbe:
    docker = DockerProbe()
    monkeypatch.setattr(sandbox, "_docker", docker)
    return docker


async def test_session_reuses_container_with_isolation(settings: Settings, probe: DockerProbe) -> None:
    factory = sandbox.DockerExecutorFactory(settings)
    executor, other = await asyncio.gather(
        factory.for_session("owner", "session-1"), factory.for_session("owner", "session-1")
    )
    assert isinstance(executor, Executor)
    assert executor.kind == "docker"
    assert executor.shells == ("bash", "pwsh", "zsh")
    assert executor.container_id == other.container_id == CONTAINER_ID
    runs = [call for call in probe.calls if call[0] == "run"]
    assert len(runs) == 1
    args = runs[0]
    assert args[args.index("--name") + 1] == "assistant-sbx-session-1"
    assert args[args.index("--network") + 1] == "none"
    assert args[args.index("--user") + 1] == "1000:1000"
    assert args[args.index("--cap-drop") + 1] == "ALL"
    assert args[args.index("--security-opt") + 1] == "no-new-privileges"
    assert args[args.index("--memory") + 1] == settings.sandbox.memory
    assert args[args.index("--cpus") + 1] == settings.sandbox.cpus
    assert args[args.index("--pids-limit") + 1] == str(settings.sandbox.pids_limit)
    assert "--read-only" in args and "--pull=never" in args
    assert args[args.index("--tmpfs") + 1] == "/tmp:rw,size=256m"
    assert "assistant=sandbox" in args
    assert "--env" not in args and "--env-file" not in args
    mounts = [args[index + 1] for index, item in enumerate(args) if item == "--mount"]
    assert len(mounts) == 2
    assert mounts[0].endswith(",target=/workspace")
    assert mounts[1].endswith(",target=/skills,readonly")
    assert args[-3:] == (settings.sandbox.image, "sleep", "infinity")


async def test_stale_container_and_foreign_owner(settings: Settings, probe: DockerProbe) -> None:
    factory = sandbox.DockerExecutorFactory(settings)
    probe.labels = {"assistant": "sandbox", "assistant.owner": "someone-else"}
    with pytest.raises(sandbox.DockerExecutorError):
        await factory.for_session("owner", "session-1")
    assert all(call[0] != "rm" for call in probe.calls)
    probe.labels["assistant.owner"] = "owner"
    probe.running = False
    await factory.for_session("owner", "session-1")
    assert ("rm", "-f", CONTAINER_ID) in probe.calls
    assert probe.calls[-1][0] == "run"


@pytest.mark.parametrize(
    ("shell", "command"),
    [
        ("bash", ("bash", "-lc", "sample")),
        ("zsh", ("zsh", "-lc", "sample")),
        ("pwsh", ("pwsh", "-NoProfile", "-NonInteractive", "-Command", "sample")),
    ],
)
async def test_exec_workdir_shell_and_timeout(
    settings: Settings, probe: DockerProbe, shell: sandbox.Shell, command: tuple[str, ...]
) -> None:
    executor = await sandbox.DockerExecutorFactory(settings).for_session("owner", "session-1")
    (settings.workspace_root / "owner" / "src").mkdir()
    probe.command_result = done(code=137)
    result = await executor.exec("sample", shell=shell, cwd="src", timeout_s=999)
    assert result.timed_out
    args = probe.calls[-1]
    assert args[:4] == ("exec", "-w", "/workspace/src", CONTAINER_ID)
    assert args[-len(command) :] == command
    assert "10s" in args
    await executor.exec("sample")
    assert "3s" in probe.calls[-1]


async def test_network_uses_a_disposable_container(settings: Settings, probe: DockerProbe) -> None:
    executor = await sandbox.DockerExecutorFactory(settings).for_session("owner", "session-1")
    await executor.exec("sample", network=True)
    args = probe.calls[-1]
    assert args[0:2] == ("run", "--rm")
    assert args[args.index("--network") + 1] == "bridge"
    assert args[args.index("--workdir") + 1] == "/workspace"
    assert "--read-only" in args and "--pull=never" in args
    await executor.exec("sample")
    assert probe.calls[-1][:4] == ("exec", "-w", "/workspace", CONTAINER_ID)


@pytest.mark.parametrize("cwd", ["../outside", "/etc", "C:\\Windows", "C:relative", "sub\\..\\..\\outside"])
async def test_rejects_cwd_outside_workspace(settings: Settings, probe: DockerProbe, cwd: str) -> None:
    executor = await sandbox.DockerExecutorFactory(settings).for_session("owner", "session-1")
    calls_before = len(probe.calls)
    with pytest.raises(ValueError, match="workspace"):
        await executor.exec("sample", cwd=cwd)
    assert len(probe.calls) == calls_before


async def test_cleanup_is_scoped(settings: Settings, probe: DockerProbe) -> None:
    factory = sandbox.DockerExecutorFactory(settings)
    executor = await factory.for_session("owner", "session-1")
    await executor.close()
    assert probe.calls[-1] == ("rm", "-f", CONTAINER_ID)
    await factory.close_all()
    assert probe.calls[-2:] == [
        ("ps", "-aq", "--filter", "label=assistant=sandbox"),
        ("rm", "-f", CONTAINER_ID),
    ]


async def test_cancellation_removes_network_container(
    settings: Settings, probe: DockerProbe, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = await sandbox.DockerExecutorFactory(settings).for_session("owner", "session-1")
    started = asyncio.Event()
    launched = ""

    async def blocked(*args: str, timeout_s: float = 30) -> ExecResult:
        nonlocal launched
        if args[:2] == ("run", "--rm"):
            launched = args[args.index("--name") + 1]
            started.set()
            await asyncio.Future()
        return await probe(*args, timeout_s=timeout_s)

    monkeypatch.setattr(sandbox, "_docker", blocked)
    task = asyncio.create_task(executor.exec("sample", network=True))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert probe.calls[-1] == ("rm", "-f", launched)
    assert probe.labels == {"assistant": "sandbox", "assistant.owner": "owner"}


async def test_stream_capture_is_bounded_and_decodes_utf8() -> None:
    stream = asyncio.StreamReader()
    message = "я" * (sandbox.OUTPUT_LIMIT + 5)
    stream.feed_data(message.encode("utf-8"))
    stream.feed_eof()
    output, truncated = await sandbox._read_limited(stream)
    assert output == message[: sandbox.OUTPUT_LIMIT]
    assert truncated


@pytest.fixture(scope="module")
def docker_image() -> str:
    try:
        info = subprocess.run(["docker", "info"], capture_output=True, check=False, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("Docker Engine is unavailable")
    if info.returncode != 0:
        pytest.skip("Docker Engine is unavailable")
    image = "assistant-sandbox:latest"
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False).returncode:
        source = Path(__file__).resolve().parents[2] / "infra" / "sandbox"
        subprocess.run(["docker", "build", "-t", image, str(source)], check=True, timeout=600)
    return image


@pytest.mark.docker
async def test_live_sandbox(
    docker_image: str, settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings.sandbox.image = docker_image
    workspace = settings.workspace_root / "owner"
    workspace.mkdir(parents=True)
    workspace.chmod(0o777)  # Папка теста доступна UID 1000 независимо от UID CI-раннера.
    outside = tmp_path / "host-only.txt"
    outside.write_text("outside", encoding="utf-8")
    monkeypatch.setenv("PLAT03_HOST_SENTINEL", "host-only")
    executor = await sandbox.DockerExecutorFactory(settings).for_session("owner", uuid4().hex)
    try:
        assert (await executor.exec("echo hi")).stdout.strip() == "hi"
        assert (await executor.exec("$PSVersionTable.PSVersion.Major", shell="pwsh")).stdout.strip() == "7"
        assert (await executor.exec("echo zsh", shell="zsh")).stdout.strip() == "zsh"
        assert (await executor.exec("id -u")).stdout.strip() == "1000"
        assert (await executor.exec('test -z "$PLAT03_HOST_SENTINEL"')).exit_code == 0
        assert (
            await executor.exec("test ! -e /host-only.txt && test ! -e /var/run/docker.sock")
        ).exit_code == 0
        assert (await executor.exec("touch /var/tmp/sandbox-test")).exit_code != 0
        assert (await executor.exec("cat /skills/fixture.txt")).stdout == "read only"
        assert (await executor.exec("touch /skills/new-file")).exit_code != 0
        assert (await executor.exec("curl -fsS --connect-timeout 2 https://example.com")).exit_code != 0
        timeout = await executor.exec("sleep 100", timeout_s=2)
        assert timeout.timed_out and timeout.duration_ms < 4000
        assert (await executor.exec("printf hello > hello.txt")).exit_code == 0
        assert (workspace / "hello.txt").read_text(encoding="utf-8") == "hello"
        assert outside.read_text(encoding="utf-8") == "outside"
    finally:
        await executor.close()
