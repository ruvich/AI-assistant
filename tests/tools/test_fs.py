from __future__ import annotations

import os
from pathlib import Path

import pytest

from assistant.contracts import ToolContext, ToolResult
from assistant.tools.fs import (
    EditFileTool,
    ListTreeTool,
    ReadFileTool,
    WriteFileTool,
    fs_tools,
    is_protected,
)
from assistant.tools.registry import ToolRegistry
from tests.fakes import FakeExecutor, approve_yes, collect_events


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspaces" / "owner"
    workspace.mkdir(parents=True)
    return workspace


@pytest.fixture
def ctx(ws: Path) -> ToolContext:
    emit, _ = collect_events()
    return ToolContext(
        user_id="owner",
        session_id="s_1",
        task_id="t_1",
        workspace=ws,
        executor=FakeExecutor(),
        approve=approve_yes,
        emit=emit,
    )


async def read(ctx: ToolContext, **args: object) -> ToolResult:
    return await ReadFileTool().run(args, ctx)


async def write(ctx: ToolContext, **args: object) -> ToolResult:
    return await WriteFileTool().run(args, ctx)


async def edit(ctx: ToolContext, **args: object) -> ToolResult:
    return await EditFileTool().run(args, ctx)


async def tree(ctx: ToolContext, **args: object) -> ToolResult:
    return await ListTreeTool().run(args, ctx)


# ---------- Выход за рабочую папку ----------


@pytest.mark.parametrize(
    "path",
    [
        "../../etc/passwd",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "\\\\server\\share\\x",
        "sub/../../outside.txt",
    ],
)
async def test_paths_outside_workspace_rejected(ctx: ToolContext, path: str) -> None:
    for result in (await read(ctx, path=path), await write(ctx, path=path, content="x")):
        assert not result.ok
        assert "Путь вне рабочей папки" in result.content


async def test_symlink_outside_rejected(ctx: ToolContext, ws: Path, tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret", encoding="utf-8", newline="")
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    try:
        os.symlink(secret, ws / "link.txt")
        os.symlink(outside_dir, ws / "linkdir", target_is_directory=True)
    except OSError:
        pytest.skip("нет прав на создание симлинков (Windows без режима разработчика)")

    result = await read(ctx, path="link.txt")
    assert not result.ok and "Путь вне рабочей папки" in result.content
    result = await write(ctx, path="linkdir/new.txt", content="x")
    assert not result.ok and "Путь вне рабочей папки" in result.content
    assert not (outside_dir / "new.txt").exists()


@pytest.mark.skipif(os.name != "nt", reason="junction есть только в Windows")
async def test_windows_junction_outside_rejected(ctx: ToolContext, ws: Path, tmp_path: Path) -> None:
    import _winapi  # type: ignore[import-not-found]  # CreateJunction не требует прав администратора

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "secret.txt").write_text("top secret", encoding="utf-8")
    _winapi.CreateJunction(str(outside_dir), str(ws / "junction"))

    result = await read(ctx, path="junction/secret.txt")
    assert not result.ok and "Путь вне рабочей папки" in result.content
    result = await write(ctx, path="junction/new.txt", content="x")
    assert not result.ok and "Путь вне рабочей папки" in result.content
    assert not (outside_dir / "new.txt").exists()


# ---------- Защищённые файлы ----------


@pytest.mark.parametrize(
    "path",
    [".env", ".env.local", "sub/.env", "certs/server.pem", "id.key", ".git/config", ".git/hooks/pre-commit"],
)
async def test_protected_files_not_writable(ctx: ToolContext, ws: Path, path: str) -> None:
    result = await write(ctx, path=path, content="X=1")
    assert not result.ok and "защищён" in result.content
    assert not (ws / path).exists()


async def test_edit_env_rejected(ctx: ToolContext, ws: Path) -> None:
    (ws / ".env").write_text("KEY=secret\n", encoding="utf-8", newline="")
    result = await edit(ctx, path=".env", old_string="secret", new_string="leaked")
    assert not result.ok and "защищён" in result.content
    assert (ws / ".env").read_text(encoding="utf-8") == "KEY=secret\n"


def test_is_protected() -> None:
    assert is_protected(".ENV")
    assert is_protected("repo/.git/hooks/post-checkout")
    assert not is_protected("environment.py")
    assert not is_protected(".github/config.yml")
    assert not is_protected("src/keys.py")


# ---------- read_file ----------


async def test_read_offset_limit(ctx: ToolContext, ws: Path) -> None:
    (ws / "big.txt").write_text(
        "\n".join(f"строка {i}" for i in range(1, 1001)), encoding="utf-8", newline=""
    )
    result = await read(ctx, path="big.txt", offset=500, limit=10)
    assert result.ok
    lines = result.content.splitlines()
    assert lines[0] == "   500\tстрока 500"
    assert lines[9] == "   509\tстрока 509"
    assert lines[-1] == "(строки 500–509 из 1000)"
    assert len(lines) == 11


async def test_read_defaults_and_tail(ctx: ToolContext, ws: Path) -> None:
    (ws / "a.txt").write_text("один\r\nдва\r\nтри\r\n", encoding="utf-8", newline="")
    result = await read(ctx, path="a.txt")
    assert result.content == "     1\tодин\n     2\tдва\n     3\tтри\n(строки 1–3 из 3)"
    tail = await read(ctx, path="a.txt", offset=3, limit=100)
    assert tail.content.endswith("(строки 3–3 из 3)")
    assert not (await read(ctx, path="a.txt", offset=4)).ok


async def test_read_line_numbers_match_editor(ctx: ToolContext, ws: Path) -> None:
    # \f и одиночный \r внутри строки не должны сбивать нумерацию, как в str.splitlines()
    (ws / "odd.txt").write_bytes(b"a\x0cb\nc\rd\nlast")
    result = await read(ctx, path="odd.txt")
    assert result.content.splitlines()[-1] == "(строки 1–3 из 3)"
    assert "     3\tlast" in result.content


async def test_read_errors(ctx: ToolContext, ws: Path) -> None:
    (ws / "img.bin").write_bytes(b"PNG\x00\x01\x02")
    (ws / "empty.txt").write_bytes(b"")
    (ws / "dir").mkdir()
    assert "бинарный" in (await read(ctx, path="img.bin")).content
    assert "не найден" in (await read(ctx, path="nope.txt")).content
    assert "папка" in (await read(ctx, path="dir")).content
    empty = await read(ctx, path="empty.txt")
    assert empty.ok and "пуст" in empty.content


# ---------- write_file ----------


async def test_write_creates_parents_and_refuses_overwrite(ctx: ToolContext, ws: Path) -> None:
    result = await write(ctx, path="a/b/привет.txt", content="Привет")
    assert result.ok
    assert result.content == "Файл a/b/привет.txt создан (12 байт)"  # кириллица — 2 байта на букву
    assert (ws / "a" / "b" / "привет.txt").read_text(encoding="utf-8") == "Привет"

    again = await write(ctx, path="a/b/привет.txt", content="другое")
    assert not again.ok and "уже существует" in again.content

    forced = await write(ctx, path="a/b/привет.txt", content="другое", overwrite=True)
    assert forced.ok and "перезаписан" in forced.content


async def test_write_keeps_newlines_as_is(ctx: ToolContext, ws: Path) -> None:
    await write(ctx, path="unix.txt", content="a\nb\n")
    assert (ws / "unix.txt").read_bytes() == b"a\nb\n"  # без подмены на \r\n в Windows


# ---------- edit_file ----------


async def test_edit_two_matches(ctx: ToolContext, ws: Path) -> None:
    (ws / "c.py").write_text("x = 1\nprint(x)\nx = 1\n", encoding="utf-8", newline="")
    result = await edit(ctx, path="c.py", old_string="x = 1", new_string="x = 2")
    assert not result.ok and "2 раз" in result.content
    assert (ws / "c.py").read_text(encoding="utf-8") == "x = 1\nprint(x)\nx = 1\n"

    result = await edit(ctx, path="c.py", old_string="x = 1", new_string="x = 2", replace_all=True)
    assert result.ok and "замен: 2" in result.content
    assert (ws / "c.py").read_text(encoding="utf-8") == "x = 2\nprint(x)\nx = 2\n"


async def test_edit_unique_returns_diff(ctx: ToolContext, ws: Path) -> None:
    (ws / "README.md").write_text("# Демо\n\nПрограма для тестов\n", encoding="utf-8", newline="")
    result = await edit(ctx, path="README.md", old_string="Програма", new_string="Программа")
    assert result.ok
    assert "--- a/README.md" in result.content and "+++ b/README.md" in result.content
    assert "-Програма для тестов" in result.content
    assert "+Программа для тестов" in result.content


async def test_edit_not_found_hints_reread(ctx: ToolContext, ws: Path) -> None:
    (ws / "f.txt").write_text("hello\n", encoding="utf-8", newline="")
    result = await edit(ctx, path="f.txt", old_string="bye", new_string="hi")
    assert not result.ok and "Прочитай файл заново" in result.content


async def test_edit_crlf_file(ctx: ToolContext, ws: Path) -> None:
    (ws / "win.txt").write_bytes(b"one\r\ntwo\r\nthree\r\n")
    result = await edit(ctx, path="win.txt", old_string="one\ntwo", new_string="1\n2")
    assert result.ok
    assert (ws / "win.txt").read_bytes() == b"1\r\n2\r\nthree\r\n"


async def test_edit_diff_truncated(ctx: ToolContext, ws: Path) -> None:
    (ws / "long.txt").write_text("a\n" * 200, encoding="utf-8", newline="")
    result = await edit(ctx, path="long.txt", old_string="a", new_string="b", replace_all=True)
    assert result.ok and "diff обрезан" in result.content
    assert len(result.content.splitlines()) <= 82  # заголовок + 80 строк + пометка


# ---------- list_tree ----------


def make_project(ws: Path) -> None:
    (ws / ".gitignore").write_text("build/\n*.log\n", encoding="utf-8", newline="")
    (ws / "AGENTS.md").write_text("root", encoding="utf-8", newline="")
    (ws / "README.md").write_text("x" * 2048, encoding="utf-8", newline="")
    (ws / "debug.log").write_text("log", encoding="utf-8", newline="")
    (ws / ".hidden").write_text("h", encoding="utf-8", newline="")
    for d in ("build", "node_modules/pkg", ".git", "__pycache__", "src/core/deep", "sub"):
        (ws / d).mkdir(parents=True, exist_ok=True)
    (ws / "build" / "out.bin").write_text("b", encoding="utf-8", newline="")
    (ws / "src" / "main.py").write_text("print(1)", encoding="utf-8", newline="")
    (ws / "src" / "core" / "agent.py").write_text("", encoding="utf-8", newline="")
    (ws / "src" / "core" / "deep" / "x.py").write_text("", encoding="utf-8", newline="")
    (ws / "sub" / "AGENTS.md").write_text("sub rules", encoding="utf-8", newline="")


async def test_list_tree_rules(ctx: ToolContext, ws: Path) -> None:
    make_project(ws)
    result = await tree(ctx)
    assert result.ok
    lines = result.content.splitlines()
    assert lines[0] == "./ [AGENTS.md]"
    # папки первыми, с «/», вложенность — 2 пробела
    assert lines[1:4] == ["  src/", "    core/", "    main.py (0.0 КБ)"]
    assert "  sub/ [AGENTS.md]" in lines
    assert "  README.md (2.0 КБ)" in lines
    text = result.content
    for hidden in ("build", "debug.log", "node_modules", ".git", "__pycache__", ".hidden", ".gitignore"):
        assert hidden not in text
    assert "agent.py" not in text  # depth=2: содержимое src/core не показываем


async def test_list_tree_depth_and_hidden(ctx: ToolContext, ws: Path) -> None:
    make_project(ws)
    shallow = await tree(ctx, depth=1)
    assert "main.py" not in shallow.content and "  src/" in shallow.content

    deep = await tree(ctx, path="src", depth=3)
    assert deep.content.splitlines()[0] == "src/"
    assert "      x.py (0.0 КБ)" in deep.content.splitlines()  # src → core → deep → x.py: 3 уровня

    hidden = await tree(ctx, show_hidden=True)
    assert ".hidden" in hidden.content and ".gitignore" in hidden.content
    assert ".git/" not in hidden.content  # .git пропускается всегда


async def test_list_tree_limit(ctx: ToolContext, ws: Path) -> None:
    for i in range(520):
        (ws / f"f{i:03}.txt").write_text("", encoding="utf-8", newline="")
    result = await tree(ctx)
    lines = result.content.splitlines()
    assert len(lines) == 1 + 500 + 1
    assert lines[-1] == "… и ещё 20"


async def test_list_tree_errors(ctx: ToolContext, ws: Path) -> None:
    (ws / "file.txt").write_text("", encoding="utf-8", newline="")
    assert "не найдена" in (await tree(ctx, path="nope")).content
    assert "это файл" in (await tree(ctx, path="file.txt")).content
    empty = await tree(ctx)
    assert empty.ok


# ---------- Регистрация ----------


def test_specs_register_and_validate() -> None:
    reg = ToolRegistry()
    for tool in fs_tools():
        reg.register(tool)
    assert [s.name for s in reg.specs()] == ["read_file", "list_tree", "edit_file", "write_file"]
    assert reg.validate("read_file", {}) == ["поле path: обязательное"]
    assert reg.validate("list_tree", {"depth": 9}) == ["поле depth: должно быть не больше 5"]
    assert reg.get("read_file").spec.read_only and reg.get("list_tree").spec.read_only  # type: ignore[union-attr]
    assert not reg.get("write_file").spec.destructive  # type: ignore[union-attr]
