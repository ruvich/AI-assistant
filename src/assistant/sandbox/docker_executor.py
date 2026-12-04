"""Docker sandbox with one persistent, offline container per session."""

from __future__ import annotations

import asyncio
import codecs
import csv
import io
import json
import re
from contextlib import suppress
from pathlib import Path, PurePosixPath, PureWindowsPath
from time import monotonic
from typing import Literal
from uuid import uuid4

from assistant.config import Settings
from assistant.contracts import ExecResult, Shell
from assistant.core.skills import SkillRegistry

OUTPUT_LIMIT = 100_000
_SANDBOX_LABEL = "assistant=sandbox"
_OWNER_LABEL = "assistant.owner"
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_INSPECT_FORMAT = "{{.Id}} {{.State.Running}} {{json .Config.Labels}}"
_SHELL_COMMANDS: dict[Shell, tuple[str, ...]] = {
    "bash": ("bash", "-lc"),
    "pwsh": ("pwsh", "-NoProfile", "-NonInteractive", "-Command"),
    "zsh": ("zsh", "-lc"),
}
# Verify the effective directory in the container, even if a link changed after the host check.
_WORKDIR_GUARD = (
    'case "$(pwd -P)/" in /workspace/*) exec "$@" ;; '
    '*) printf "%s\\n" "cwd is outside /workspace" >&2; exit 125 ;; esac'
)


class DockerExecutorError(RuntimeError):
    """Docker could not manage the sandbox."""


async def _read_limited(stream: asyncio.StreamReader) -> tuple[str, bool]:
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    chunks = []
    remaining = OUTPUT_LIMIT
    truncated = False
    while data := await stream.read(8192):
        text = decoder.decode(data)
        if remaining:
            chunks.append(text[:remaining])
        truncated |= len(text) > remaining
        remaining = max(0, remaining - len(text))
    tail = decoder.decode(b"", final=True)
    chunks.append(tail[:remaining])
    return "".join(chunks), truncated or len(tail) > remaining


async def _docker(*args: str, timeout_s: float = 30) -> ExecResult:
    started = monotonic()
    try:
        process = await asyncio.create_subprocess_exec(
            "docker",
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise DockerExecutorError("Не удалось запустить Docker CLI.") from exc
    assert process.stdout is not None and process.stderr is not None
    output = asyncio.gather(_read_limited(process.stdout), _read_limited(process.stderr), process.wait())
    timed_out = False
    try:
        async with asyncio.timeout(timeout_s):
            (stdout, out_cut), (stderr, err_cut), code = await asyncio.shield(output)
    except (TimeoutError, asyncio.CancelledError) as exc:
        with suppress(ProcessLookupError):
            process.kill()
        (stdout, out_cut), (stderr, err_cut), code = await output
        if isinstance(exc, asyncio.CancelledError):
            raise
        timed_out = True
        code = 124
    return ExecResult(
        stdout=stdout,
        stderr=stderr,
        exit_code=code,
        duration_ms=int((monotonic() - started) * 1000),
        timed_out=timed_out,
        truncated=out_cut or err_cut,
    )


def _check_docker(result: ExecResult, action: str) -> None:
    if result.exit_code:
        detail = (result.stderr or result.stdout).strip()
        raise DockerExecutorError(f"Docker: {action} не удалось (код {result.exit_code}). {detail}")


def _missing_container(result: ExecResult) -> bool:
    return result.exit_code == 1 and "no such container" in result.stderr.lower()


async def _remove_container(container: str) -> None:
    result = await _docker("rm", "-f", container)
    if not _missing_container(result):
        _check_docker(result, "удаление контейнера")


def _mount(source: Path, target: str, *, readonly: bool = False) -> str:
    # Docker parses --mount fields as CSV. Quoting preserves commas in host paths.
    fields = ["type=bind", f"source={source}", f"target={target}"]
    if readonly:
        fields.append("readonly")
    encoded = io.StringIO(newline="")
    csv.writer(encoded).writerow(fields)
    return encoded.getvalue().removesuffix("\r\n")


def _skill_mounts(dirs: list[Path]) -> list[str]:
    roots = list(dict.fromkeys(path.resolve() for path in dirs if path.is_dir()))
    if len(roots) == 1:
        return ["--mount", _mount(roots[0], "/skills", readonly=True)]
    options: list[str] = []
    if roots:
        registry = SkillRegistry(roots)
        for name in registry.names():
            skill = registry.get(name)
            if skill is not None and skill.path.resolve().parent in roots:
                options.extend(("--mount", _mount(skill.path.resolve(), f"/skills/{name}", readonly=True)))
    return options


class DockerExecutor:
    kind: Literal["docker"] = "docker"
    shells: tuple[Shell, ...] = ("bash", "pwsh", "zsh")

    def __init__(
        self, container_id: str, workspace: Path, settings: Settings, run_options: tuple[str, ...]
    ) -> None:
        self.container_id = container_id
        self._workspace = workspace
        self._cfg = settings.sandbox
        self._run_options = run_options
        self._closed = False

    def _workdir(self, cwd: str) -> str:
        relative = PurePosixPath(cwd.replace("\\", "/"))
        if relative.is_absolute() or PureWindowsPath(cwd).anchor:
            raise ValueError("cwd должен находиться внутри workspace.")
        target = (self._workspace / relative).resolve()
        if not target.is_relative_to(self._workspace):
            raise ValueError("cwd должен находиться внутри workspace.")
        return (PurePosixPath("/workspace") / target.relative_to(self._workspace).as_posix()).as_posix()

    async def exec(
        self,
        cmd: str,
        shell: Shell = "bash",
        cwd: str = ".",
        timeout_s: int | None = None,
        network: bool = False,
    ) -> ExecResult:
        if self._closed:
            raise DockerExecutorError("Контейнер сессии уже закрыт.")
        if shell not in self.shells:
            raise ValueError(f"Неподдерживаемая оболочка: {shell}. Доступны: {', '.join(self.shells)}.")
        workdir = self._workdir(cwd)
        timeout = self._cfg.default_timeout_s if timeout_s is None else timeout_s
        if timeout <= 0:
            raise ValueError("Тайм-аут должен быть больше нуля.")
        timeout = min(timeout, self._cfg.max_timeout_s)
        command = (
            "bash",
            "-c",
            _WORKDIR_GUARD,
            "assistant-sandbox",
            "timeout",
            "--signal=KILL",
            f"{timeout}s",
            *_SHELL_COMMANDS[shell],
            cmd,
        )

        disposable = f"assistant-sbx-net-{uuid4().hex}" if network else None
        if disposable:
            args = (
                "run",
                "--rm",
                *self._run_options,
                "--name",
                disposable,
                "--network",
                "bridge",
                "--workdir",
                workdir,
                self._cfg.image,
                *command,
            )
        else:
            args = ("exec", "-w", workdir, self.container_id, *command)

        try:
            result = await _docker(*args, timeout_s=timeout + 10)
        except asyncio.CancelledError:
            with suppress(DockerExecutorError):
                if disposable:
                    await _remove_container(disposable)
                else:
                    await self.close()
            raise
        if result.timed_out:
            if disposable:
                await _remove_container(disposable)
            else:
                await self.close()
        return result.model_copy(update={"timed_out": result.timed_out or result.exit_code in (124, 137)})

    async def close(self) -> None:
        if not self._closed:
            await _remove_container(self.container_id)
            self._closed = True


class DockerExecutorFactory:
    def __init__(self, settings: Settings) -> None:
        if min(settings.sandbox.default_timeout_s, settings.sandbox.max_timeout_s) <= 0:
            raise ValueError("Тайм-ауты песочницы должны быть больше нуля.")
        self._settings = settings
        self._lock = asyncio.Lock()

    def _run_options(self, workspace: Path, user_id: str) -> tuple[str, ...]:
        cfg = self._settings.sandbox
        return (
            "--init",
            "--pull=never",
            "--user",
            "1000:1000",
            "--memory",
            cfg.memory,
            "--cpus",
            cfg.cpus,
            "--pids-limit",
            str(cfg.pids_limit),
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,size=256m",
            "--mount",
            _mount(workspace, "/workspace"),
            *_skill_mounts(self._settings.skills_dirs),
            "--label",
            _SANDBOX_LABEL,
            "--label",
            f"{_OWNER_LABEL}={user_id}",
        )

    async def for_session(self, user_id: str, session_id: str) -> DockerExecutor:
        if not _IDENTIFIER.fullmatch(user_id) or not _IDENTIFIER.fullmatch(session_id):
            raise ValueError("Недопустимый идентификатор пользователя или сессии.")
        root = self._settings.workspace_root.resolve()
        workspace = root / user_id
        if workspace.resolve() != workspace:
            raise ValueError("Рабочая папка пользователя не может быть ссылкой.")
        workspace.mkdir(parents=True, exist_ok=True)
        name = f"assistant-sbx-{session_id}"
        options = self._run_options(workspace, user_id)
        async with self._lock:
            existing = await _docker("container", "inspect", "--format", _INSPECT_FORMAT, name)
            if not _missing_container(existing):
                _check_docker(existing, "проверка контейнера")
                container_id, running, raw_labels = existing.stdout.strip().split(maxsplit=2)
                labels = json.loads(raw_labels) or {}
                if labels.get("assistant") != "sandbox" or labels.get(_OWNER_LABEL) != user_id:
                    raise DockerExecutorError(f"Имя {name} уже занято другим контейнером.")
                if running == "true":
                    return DockerExecutor(container_id, workspace, self._settings, options)
                await _remove_container(container_id)

            started = asyncio.create_task(
                _docker(
                    "run",
                    "-d",
                    *options,
                    "--name",
                    name,
                    "--network",
                    "none",
                    self._settings.sandbox.image,
                    "sleep",
                    "infinity",
                )
            )
            try:
                result = await asyncio.shield(started)
            except asyncio.CancelledError:
                with suppress(DockerExecutorError):
                    result = await started
                    if not result.exit_code:
                        await _remove_container(result.stdout.strip())
                raise
            _check_docker(result, "запуск контейнера")
            return DockerExecutor(result.stdout.strip(), workspace, self._settings, options)

    async def close_all(self) -> None:
        async with self._lock:
            result = await _docker("ps", "-aq", "--filter", f"label={_SANDBOX_LABEL}")
            _check_docker(result, "получение списка контейнеров")
            for container_id in result.stdout.split():
                await _remove_container(container_id)
