"""Execute explicitly approved commands using a shell on the host."""

from __future__ import annotations

import asyncio
import ctypes
import os
import shutil
import signal
import subprocess
from contextlib import suppress
from ctypes import wintypes
from pathlib import Path, PurePosixPath, PureWindowsPath
from time import monotonic
from typing import Literal

from assistant.config import Settings
from assistant.contracts import ExecResult, ExecutorFactory, Shell
from assistant.sandbox.docker_executor import DockerExecutorFactory, _read_limited

_HOST_SHELLS = {
    "pwsh": ("-NoProfile", "-NonInteractive", "-Command"),
    "zsh": ("-f", "-lc"),
}


_PWSH_FROM_STDIN = (
    "[Console]::InputEncoding = [Text.Encoding]::UTF8; & ([ScriptBlock]::Create([Console]::In.ReadToEnd()))"
)


class _JobLimits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_int64),
        ("job_time", ctypes.c_int64),
        ("flags", wintypes.DWORD),
        ("min_working_set", ctypes.c_size_t),
        ("max_working_set", ctypes.c_size_t),
        ("active_process_limit", wintypes.DWORD),
        ("affinity", ctypes.c_size_t),
        ("priority_class", wintypes.DWORD),
        ("scheduling_class", wintypes.DWORD),
    ]


class _JobExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("basic", _JobLimits),
        ("io_counters", ctypes.c_uint64 * 6),
        ("memory_limit", ctypes.c_size_t * 4),
    ]


class _WindowsJob:
    """Close the OS job to terminate any descendants left behind by taskkill."""

    def __init__(self) -> None:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        kernel.SetInformationJobObject.restype = wintypes.BOOL
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        self._kernel = kernel
        self._handle: int | None = kernel.CreateJobObjectW(None, None)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = _JobExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(
            self._handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)
        ):  # JobObjectExtendedLimitInformation
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error

    def attach(self, pid: int) -> None:
        access = 0x0100 | 0x0001  # PROCESS_SET_QUOTA | PROCESS_TERMINATE
        handle = self._kernel.OpenProcess(access, False, pid)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not self._kernel.AssignProcessToJobObject(self._handle, handle):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            self._kernel.CloseHandle(handle)

    def close(self) -> None:
        if self._handle:
            self._kernel.CloseHandle(self._handle)
            self._handle = None


def _minimal_environment() -> dict[str, str]:
    allowed = {"PATH", "USERPROFILE", "SYSTEMROOT"} if os.name == "nt" else {"PATH", "HOME"}
    return {key: value for key, value in os.environ.items() if key.upper() in allowed}


async def _terminate_tree(process: asyncio.subprocess.Process, job: _WindowsJob | None) -> None:
    if os.name != "nt":
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        return
    if process.returncode is not None:
        if job:
            job.close()
        return

    taskkill = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "taskkill.exe"
    try:
        killer = await asyncio.create_subprocess_exec(
            str(taskkill),
            "/T",
            "/F",
            "/PID",
            str(process.pid),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            env=_minimal_environment(),
        )
        async with asyncio.timeout(4):
            await killer.wait()
    except TimeoutError:
        with suppress(ProcessLookupError):
            killer.kill()
        await killer.wait()
    except OSError:
        pass
    finally:
        if job:
            job.close()
    with suppress(ProcessLookupError):
        if process.returncode is None:
            process.kill()


class LocalExecutor:
    kind: Literal["local"] = "local"

    def __init__(
        self,
        workspace: Path,
        shell: Shell,
        *,
        default_timeout_s: int = 60,
        max_timeout_s: int = 600,
    ) -> None:
        if shell not in _HOST_SHELLS:
            raise ValueError("В локальном режиме доступны PowerShell и zsh.")
        if os.name == "nt" and shell != "pwsh":
            raise ValueError("В Windows локальный исполнитель использует PowerShell.")
        if min(default_timeout_s, max_timeout_s) <= 0:
            raise ValueError("Тайм-ауты должны быть больше нуля.")
        self.shells: tuple[Shell, ...] = (shell,)
        self._workspace = workspace.resolve()
        self._default_timeout_s = default_timeout_s
        self._max_timeout_s = max_timeout_s
        self._active: dict[asyncio.subprocess.Process, _WindowsJob | None] = {}
        self._lock = asyncio.Lock()
        self.closed = False

    def _workdir(self, cwd: str) -> Path:
        relative = PurePosixPath(cwd.replace("\\", "/"))
        if relative.is_absolute() or PureWindowsPath(cwd).anchor:
            raise ValueError("cwd должен находиться внутри workspace.")
        target = (self._workspace / relative).resolve()
        if not target.is_relative_to(self._workspace):
            raise ValueError("cwd должен находиться внутри workspace.")
        return target

    async def exec(
        self,
        cmd: str,
        shell: Shell | None = None,
        cwd: str = ".",
        timeout_s: int | None = None,
        network: bool = False,
    ) -> ExecResult:
        # In local mode, network is handled by the approval policy, not by OS isolation.
        shell = shell or self.shells[0]
        if shell not in self.shells:
            raise ValueError(f"Оболочка {shell} недоступна. Доступна: {self.shells[0]}.")
        timeout = self._default_timeout_s if timeout_s is None else timeout_s
        if timeout <= 0:
            raise ValueError("Тайм-аут должен быть больше нуля.")
        timeout = min(timeout, self._max_timeout_s)
        workdir = self._workdir(cwd)
        executable = shutil.which(shell)
        if executable is None:
            raise RuntimeError(f"Оболочка {shell} не найдена в PATH.")

        started = monotonic()
        process_options = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        async with self._lock:
            if self.closed:
                raise RuntimeError("Локальный исполнитель уже закрыт.")
            job = _WindowsJob() if os.name == "nt" else None
            process: asyncio.subprocess.Process | None = None
            try:
                process = await asyncio.create_subprocess_exec(
                    executable,
                    *_HOST_SHELLS[shell],
                    _PWSH_FROM_STDIN if job else cmd,
                    cwd=workdir,
                    env=_minimal_environment(),
                    stdin=asyncio.subprocess.PIPE if job else asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    **process_options,
                )
                if job:
                    job.attach(process.pid)
            except BaseException:
                if job:
                    job.close()
                if process is not None:
                    with suppress(ProcessLookupError):
                        process.kill()
                    await process.communicate()
                raise
            self._active[process] = job

        assert process.stdout is not None and process.stderr is not None
        output = asyncio.gather(_read_limited(process.stdout), _read_limited(process.stderr), process.wait())
        timed_out = False
        try:
            try:
                async with asyncio.timeout(timeout):
                    if job:
                        assert process.stdin is not None
                        try:
                            process.stdin.write(cmd.encode("utf-8"))
                            await process.stdin.drain()
                        except (BrokenPipeError, ConnectionResetError):
                            pass
                        finally:
                            process.stdin.close()
                    (stdout, out_cut), (stderr, err_cut), code = await asyncio.shield(output)
            except TimeoutError:
                timed_out = True
                await _terminate_tree(process, job)
                try:
                    async with asyncio.timeout(4):
                        (stdout, out_cut), (stderr, err_cut), _ = await output
                except TimeoutError:
                    stdout, stderr = "", "После тайм-аута потоки вывода не закрылись."
                    out_cut, err_cut = True, True
                code = 124
        except asyncio.CancelledError:
            await _terminate_tree(process, job)
            output.cancel()
            with suppress(asyncio.CancelledError):
                await output
            raise
        finally:
            if job:
                job.close()
            self._active.pop(process, None)
        return ExecResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=code,
            duration_ms=int((monotonic() - started) * 1000),
            timed_out=timed_out,
            truncated=out_cut or err_cut,
        )

    async def close(self) -> None:
        async with self._lock:
            self.closed = True
            await asyncio.gather(*(_terminate_tree(process, job) for process, job in self._active.items()))


class LocalExecutorFactory:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._sessions: dict[tuple[str, str], LocalExecutor] = {}
        self._lock = asyncio.Lock()

    async def for_session(self, user_id: str, session_id: str) -> LocalExecutor:
        if not user_id or PurePosixPath(user_id).name != user_id or PureWindowsPath(user_id).name != user_id:
            raise ValueError("Недопустимый идентификатор пользователя.")
        root = self._settings.workspace_root.resolve()
        workspace = root / user_id
        if workspace.resolve() != workspace or workspace.parent != root:
            raise ValueError("Рабочая папка пользователя должна находиться внутри workspace_root.")
        workspace.mkdir(parents=True, exist_ok=True)
        key = (user_id, session_id)
        async with self._lock:
            executor = self._sessions.get(key)
            if executor is None or executor.closed:
                cfg = self._settings.sandbox
                executor = LocalExecutor(
                    workspace,
                    cfg.local_shell,
                    default_timeout_s=cfg.default_timeout_s,
                    max_timeout_s=cfg.max_timeout_s,
                )
                self._sessions[key] = executor
            return executor

    async def close_all(self) -> None:
        async with self._lock:
            await asyncio.gather(*(executor.close() for executor in self._sessions.values()))
            self._sessions.clear()


def make_executor_factory(settings: Settings) -> ExecutorFactory:
    if settings.sandbox.mode == "local":
        return LocalExecutorFactory(settings)
    return DockerExecutorFactory(settings)
