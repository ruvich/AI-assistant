"""Стандарт AGENTS.md: инструкции владельца для агента, лежащие в рабочей папке.

- Корневой <workspace>/AGENTS.md (и общий <workspace_root>/AGENTS.global.md) — в контексте с начала сессии.
- Вложенные sub/AGENTS.md подгружаются, когда файловый инструмент впервые касается этой папки:
  блок дописывается к результату инструмента. Какие файлы уже показаны — набор seen на сессию.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

FILE_NAME = "AGENTS.md"
GLOBAL_FILE_NAME = "AGENTS.global.md"
MAX_CHARS = 8000

# Набор seen текущей сессии. Agent включает его на время выполнения инструментов (tracking),
# чтобы файловые инструменты могли вызвать discover без изменения контракта ToolContext.
_seen_var: ContextVar[set[str] | None] = ContextVar("agents_md_seen", default=None)


def _read_limited(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS] + f"\n[… {path.name} обрезан до {MAX_CHARS} символов …]"
    return text


def _inside(workspace: Path, path: Path) -> bool:
    resolved = path.resolve()
    return resolved == workspace or workspace in resolved.parents


def load_root(workspace: Path) -> str | None:
    """Корневой AGENTS.md рабочей папки плюс необязательный общий AGENTS.global.md уровнем выше."""
    workspace = workspace.resolve()
    parts: list[str] = []
    global_file = workspace.parent / GLOBAL_FILE_NAME
    if global_file.is_file():
        parts.append(f"Общие инструкции ({GLOBAL_FILE_NAME}):\n{_read_limited(global_file)}")
    root_file = workspace / FILE_NAME
    if root_file.is_file() and _inside(workspace, root_file):
        text = _read_limited(root_file)
        parts.append(text if not parts else f"Инструкции рабочей папки ({FILE_NAME}):\n{text}")
    return "\n\n".join(parts) if parts else None


def discover(workspace: Path, touched: Path, seen: set[str]) -> list[tuple[str, str]]:
    """AGENTS.md на пути от корня до touched (корневой не включается), которых нет в seen.

    Найденные добавляются в seen, поэтому повторный вызов их не вернёт.
    """
    workspace = workspace.resolve()
    target = touched.resolve()
    if not _inside(workspace, target):
        return []
    start = target if target.is_dir() else target.parent
    found: list[tuple[str, str]] = []
    current = workspace
    for part in start.relative_to(workspace).parts:
        current = current / part
        candidate = current / FILE_NAME
        rel = candidate.relative_to(workspace).as_posix()
        if rel in seen or not candidate.is_file() or not _inside(workspace, candidate):
            continue
        seen.add(rel)
        found.append((rel, _read_limited(candidate)))
    return found


def format_block(rel_path: str, text: str) -> str:
    return f"Инструкции из {rel_path} (действуют для этой папки):\n{text}"


@contextmanager
def tracking(seen: set[str]) -> Iterator[None]:
    """Включает набор seen сессии на время выполнения инструментов."""
    token = _seen_var.set(seen)
    try:
        yield
    finally:
        _seen_var.reset(token)


def blocks_for(workspace: Path, touched: Path) -> str:
    """Текст блоков вложенных AGENTS.md для результата файлового инструмента ("" — нечего добавить).

    Вне Agent (набор seen не включён) блоки показываются при каждом вызове.
    """
    seen = _seen_var.get()
    found = discover(workspace, touched, seen if seen is not None else set())
    return "\n\n".join(format_block(rel, text) for rel, text in found)
