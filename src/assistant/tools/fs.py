"""Файловые инструменты: read_file, list_tree, edit_file, write_file (критерий Я1).

Все пути — относительно рабочей папки ctx.workspace; выйти за неё нельзя ни через «..»,
ни абсолютным путём, ни через симлинк.
"""

from __future__ import annotations

import difflib
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import pathspec

from assistant.contracts import ToolContext, ToolResult, ToolSpec
from assistant.core import agents_md

BINARY_SNIFF_BYTES = 8192
TREE_MAX_LINES = 500
DIFF_MAX_LINES = 80
ALWAYS_SKIP = frozenset({".git", "node_modules", "__pycache__", ".venv"})
AGENTS_MD = "AGENTS.md"


class FsError(Exception):
    """Ошибка файлового инструмента: текст уходит модели как ToolResult(ok=False)."""


# ---------- Пути и защита ----------


def resolve_path(ctx: ToolContext, path: str) -> Path:
    """Путь относительно рабочей папки; результат обязан лежать внутри неё."""
    raw = (path or ".").strip()
    # Абсолютные пути запрещены в любом синтаксисе: /etc/passwd, C:\Windows, \\server\share
    if PurePosixPath(raw).is_absolute() or PureWindowsPath(raw).anchor:
        raise FsError(
            f"Путь вне рабочей папки: {path} (абсолютные пути запрещены, укажи путь относительно неё)"
        )
    workspace = ctx.workspace.resolve()
    target = (workspace / raw).resolve()
    if target != workspace and workspace not in target.parents:
        raise FsError(f"Путь вне рабочей папки: {path}")
    return target


def rel(ctx: ToolContext, target: Path) -> str:
    """Путь для показа модели: относительно рабочей папки, с прямыми слэшами."""
    relative = target.relative_to(ctx.workspace.resolve()).as_posix()
    return relative or "."


def is_protected(relative: str) -> bool:
    """Файлы, которые агенту нельзя менять: .env*, *.pem, *.key, .git/hooks/**, .git/config."""
    parts = [p.lower() for p in PurePosixPath(relative).parts]
    if not parts:
        return False
    name = parts[-1]
    if name.startswith(".env") or name.endswith((".pem", ".key")):
        return True
    for i, part in enumerate(parts[:-1]):
        if part == ".git" and parts[i + 1] in ("hooks", "config"):
            return True
    return False


def ensure_writable(ctx: ToolContext, target: Path) -> str:
    relative = rel(ctx, target)
    if is_protected(relative):
        raise FsError(f"Файл {relative} защищён от изменения (секреты, ключи и настройки git)")
    return relative


def is_binary(target: Path) -> bool:
    with target.open("rb") as f:
        return b"\x00" in f.read(BINARY_SNIFF_BYTES)


def require_text_file(ctx: ToolContext, target: Path) -> str:
    relative = rel(ctx, target)
    if not target.exists():
        raise FsError(f"Файл {relative} не найден. Посмотри структуру папки через list_tree")
    if not target.is_file():
        raise FsError(f"{relative} — это папка, а не файл. Для папок используй list_tree")
    if is_binary(target):
        raise FsError(f"Файл {relative} бинарный, его нельзя прочитать как текст")
    return relative


def split_lines(text: str) -> list[str]:
    """Строки как в редакторе: разделитель только \\n, хвостовой \\r (Windows) отбрасывается.
    str.splitlines() не подходит — он режет ещё и по \\r, \\f, \\x1c, \\u2028 и сбивает нумерацию."""
    if not text:
        return []
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return [line.removesuffix("\r") for line in lines]


def _schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


_PATH_DESC = "Путь относительно рабочей папки, например src/main.py"


class _FsTool:
    spec: ToolSpec

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            result = self._run(args, ctx)
        except FsError as exc:
            return ToolResult(ok=False, content=str(exc))
        except PermissionError:
            return ToolResult(ok=False, content="Нет прав доступа к файлу или папке")
        return self._with_agents_md(result, ctx)

    @staticmethod
    def _with_agents_md(result: ToolResult, ctx: ToolContext) -> ToolResult:
        """Первое касание папки с вложенным AGENTS.md — дописываем её инструкции к результату (CORE-05)."""
        relative = result.data.get("path")
        if not result.ok or not relative:
            return result
        blocks = agents_md.blocks_for(ctx.workspace, ctx.workspace / relative)
        if not blocks:
            return result
        return result.model_copy(update={"content": f"{result.content}\n\n{blocks}"})

    def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raise NotImplementedError


# ---------- read_file ----------


class ReadFileTool(_FsTool):
    spec = ToolSpec(
        name="read_file",
        description=(
            "Читает текстовый файл из рабочей папки и возвращает строки с номерами. "
            "Вызывай перед edit_file и когда нужно узнать содержимое файла; "
            "для больших файлов читай частями через offset и limit."
        ),
        parameters=_schema(
            {
                "path": {"type": "string", "description": _PATH_DESC},
                "offset": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 1,
                    "description": "С какой строки (с 1)",
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 2000, "default": 400},
            },
            ["path"],
        ),
        read_only=True,
    )

    def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        target = resolve_path(ctx, args["path"])
        relative = require_text_file(ctx, target)
        offset = int(args.get("offset", 1))
        limit = int(args.get("limit", 400))

        lines = split_lines(target.read_bytes().decode("utf-8", errors="replace"))
        total = len(lines)
        if total == 0:
            return ToolResult(ok=True, content=f"(файл {relative} пуст)", data={"path": relative, "lines": 0})
        if offset > total:
            raise FsError(f"offset={offset} больше числа строк в файле ({total})")

        first, last = offset, min(offset + limit - 1, total)
        body = "\n".join(f"{n:>6}\t{lines[n - 1]}" for n in range(first, last + 1))
        content = f"{body}\n(строки {first}–{last} из {total})"
        return ToolResult(ok=True, content=content, data={"path": relative, "lines": total})


# ---------- list_tree ----------


def _gitignore(workspace: Path) -> pathspec.PathSpec | None:
    gi = workspace / ".gitignore"
    if not gi.is_file():
        return None
    lines = gi.read_text(encoding="utf-8", errors="replace").splitlines()
    return pathspec.GitIgnoreSpec.from_lines(lines)


def _size(path: Path) -> str:
    try:
        return f"{path.stat().st_size / 1024:.1f} КБ"
    except OSError:
        return "? КБ"


class ListTreeTool(_FsTool):
    spec = ToolSpec(
        name="list_tree",
        description=(
            "Показывает дерево папок и файлов рабочей папки с размерами; учитывает .gitignore. "
            "Вызывай первым, чтобы понять структуру проекта, перед чтением и правкой файлов. "
            "Папки с инструкциями помечены [AGENTS.md]."
        ),
        parameters=_schema(
            {
                "path": {"type": "string", "default": ".", "description": "Папка относительно рабочей"},
                "depth": {"type": "integer", "minimum": 1, "maximum": 5, "default": 2},
                "show_hidden": {
                    "type": "boolean",
                    "default": False,
                    "description": "Показывать скрытые (.*)",
                },
            },
            [],
        ),
        read_only=True,
    )

    def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        target = resolve_path(ctx, args.get("path", "."))
        depth = int(args.get("depth", 2))
        show_hidden = bool(args.get("show_hidden", False))
        relative = rel(ctx, target)
        if not target.exists():
            raise FsError(f"Папка {relative} не найдена")
        if not target.is_dir():
            raise FsError(f"{relative} — это файл, а не папка. Для файлов используй read_file")

        workspace = ctx.workspace.resolve()
        ignore = _gitignore(workspace)
        lines: list[str] = []
        hidden_count = 0

        def mark(directory: Path) -> str:
            return " [AGENTS.md]" if (directory / AGENTS_MD).is_file() else ""

        def skipped(entry: Path, is_dir: bool) -> bool:
            if entry.name in ALWAYS_SKIP:
                return True
            if entry.name.startswith(".") and not show_hidden:
                return True
            if ignore is not None:
                path = entry.relative_to(workspace).as_posix() + ("/" if is_dir else "")
                if ignore.match_file(path):
                    return True
            return False

        def walk(directory: Path, level: int) -> None:
            nonlocal hidden_count
            try:
                entries = list(directory.iterdir())
            except OSError:
                return
            items: list[tuple[Path, bool]] = []
            for entry in entries:
                is_dir = entry.is_dir() and not entry.is_symlink()  # по симлинкам не ходим
                if not skipped(entry, is_dir):
                    items.append((entry, is_dir))
            items.sort(key=lambda item: (not item[1], item[0].name.lower()))
            indent = "  " * level
            for entry, is_dir in items:
                if len(lines) >= TREE_MAX_LINES:
                    hidden_count += 1
                elif is_dir:
                    lines.append(f"{indent}{entry.name}/{mark(entry)}")
                elif entry.is_symlink():
                    lines.append(f"{indent}{entry.name} (симлинк)")
                else:
                    lines.append(f"{indent}{entry.name} ({_size(entry)})")
                if is_dir and level < depth:
                    walk(entry, level + 1)

        walk(target, 1)
        header = ("./" if relative == "." else f"{relative}/") + mark(target)
        out = [header, *lines] if lines else [header, "  (пусто)"]
        if hidden_count:
            out.append(f"… и ещё {hidden_count}")
        return ToolResult(ok=True, content="\n".join(out), data={"path": relative, "entries": len(lines)})


# ---------- edit_file ----------


class EditFileTool(_FsTool):
    spec = ToolSpec(
        name="edit_file",
        description=(
            "Заменяет точный фрагмент текста в файле на новый и возвращает diff. "
            "Вызывай для правки существующих файлов; сначала прочитай файл через read_file "
            "и скопируй old_string дословно, с отступами."
        ),
        parameters=_schema(
            {
                "path": {"type": "string", "description": _PATH_DESC},
                "old_string": {"type": "string", "minLength": 1, "description": "Точный фрагмент для замены"},
                "new_string": {"type": "string", "description": "Новый текст"},
                "replace_all": {"type": "boolean", "default": False, "description": "Заменить все вхождения"},
            },
            ["path", "old_string", "new_string"],
        ),
    )

    def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        target = resolve_path(ctx, args["path"])
        relative = ensure_writable(ctx, target)
        require_text_file(ctx, target)
        old, new = str(args["old_string"]), str(args["new_string"])
        replace_all = bool(args.get("replace_all", False))
        if not old:
            raise FsError("old_string не может быть пустым")
        if old == new:
            raise FsError("old_string и new_string совпадают — менять нечего")

        try:
            text = target.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise FsError(f"Файл {relative} не в кодировке UTF-8, править его нельзя") from exc

        count = text.count(old)
        if count == 0 and "\r\n" in text and "\n" in old:
            # файл с переводами строк Windows, а модель прислала \n
            old, new = (
                old.replace("\r\n", "\n").replace("\n", "\r\n"),
                new.replace("\r\n", "\n").replace("\n", "\r\n"),
            )
            count = text.count(old)
        if count == 0:
            raise FsError(
                f"Фрагмент old_string не найден в {relative}. Прочитай файл заново (read_file) "
                "и скопируй фрагмент точно, с пробелами и отступами"
            )
        if count > 1 and not replace_all:
            raise FsError(
                f"Фрагмент old_string встречается в {relative} {count} раз(а). Добавь больше окружающего "
                "текста, чтобы он стал уникальным, или передай replace_all=true"
            )

        updated = text.replace(old, new) if replace_all else text.replace(old, new, 1)
        target.write_bytes(updated.encode("utf-8"))

        diff = list(
            difflib.unified_diff(
                text.splitlines(), updated.splitlines(), f"a/{relative}", f"b/{relative}", n=3, lineterm=""
            )
        )
        if len(diff) > DIFF_MAX_LINES:
            diff = [*diff[:DIFF_MAX_LINES], f"… (diff обрезан, ещё {len(diff) - DIFF_MAX_LINES} строк)"]
        replaced = count if replace_all else 1
        content = f"Файл {relative} изменён (замен: {replaced})\n" + "\n".join(diff)
        return ToolResult(ok=True, content=content, data={"path": relative, "replacements": replaced})


# ---------- write_file ----------


class WriteFileTool(_FsTool):
    spec = ToolSpec(
        name="write_file",
        description=(
            "Создаёт новый файл с заданным содержимым (родительские папки создаются сами). "
            "Вызывай для новых файлов; существующий файл правь через edit_file, "
            "а перезаписывай целиком только с overwrite=true."
        ),
        parameters=_schema(
            {
                "path": {"type": "string", "description": _PATH_DESC},
                "content": {"type": "string", "description": "Полное содержимое файла"},
                "overwrite": {
                    "type": "boolean",
                    "default": False,
                    "description": "Перезаписать существующий",
                },
            },
            ["path", "content"],
        ),
    )

    def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        target = resolve_path(ctx, args["path"])
        relative = ensure_writable(ctx, target)
        if relative == ".":
            raise FsError("Укажи имя файла")
        overwrite = bool(args.get("overwrite", False))
        existed = target.exists()
        if existed and target.is_dir():
            raise FsError(f"{relative} — это папка")
        if existed and not overwrite:
            raise FsError(
                f"Файл {relative} уже существует. Для правки используй edit_file, "
                "для полной перезаписи передай overwrite=true"
            )

        data = str(args["content"]).encode("utf-8")
        target.parent.mkdir(parents=True, exist_ok=True)
        # родительские папки могли оказаться симлинком наружу — проверяем ещё раз
        resolve_path(ctx, relative)
        target.write_bytes(data)
        verb = "перезаписан" if existed else "создан"
        return ToolResult(
            ok=True, content=f"Файл {relative} {verb} ({len(data)} байт)", data={"path": relative}
        )


def fs_tools() -> list[_FsTool]:
    """Все четыре инструмента — для регистрации в ToolRegistry (SRV-04 build_tools)."""
    return [ReadFileTool(), ListTreeTool(), EditFileTool(), WriteFileTool()]


__all__ = [
    "EditFileTool",
    "FsError",
    "ListTreeTool",
    "ReadFileTool",
    "WriteFileTool",
    "fs_tools",
    "is_protected",
    "resolve_path",
]
