"""Classify the shell constructs understood by the command approval policy."""

from __future__ import annotations

import posixpath
import re
import shlex
from typing import Literal

from assistant.contracts import PolicyDecision, Shell

_ACTION = Literal["allow", "ask", "deny"]
_RANK = {"allow": 0, "ask": 1, "deny": 2}
_BACKTICK = "\x60"
_DYNAMIC = "__shell_expansion__"
_MAX_DEPTH = 16
_SIMPLE_EXPANSION = re.compile(r"\$\{[A-Za-z_][A-Za-z_0-9]*\}")
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]*=")
_FORK_FUNCTION = re.compile(r"^\s*:\s*\(\s*\)\s*\{", re.MULTILINE)
_PWSH_WORD = re.compile(r"""(?:\x60[^\r\n]|[^\s\x60'"]+|'(?:''|[^'])*'|"(?:\x60.|[^"\x60])*")+""")
_PROTECTED_ENV = re.compile(r"/proc/(?:[^/\s]+/)+environ(?:$|[)\]]|[,\s])")
_PREFIXES = {"if", "then", "elif", "else", "while", "until", "do", "!", "command", "exec", "nohup", "time"}
_WRAPPERS = {"env", "sudo", "doas"}
_READERS = {
    "cat",
    "cp",
    "dd",
    "grep",
    "head",
    "tail",
    "less",
    "more",
    "sed",
    "awk",
    "strings",
    "xxd",
    "od",
    "base64",
    "wc",
    "read",
    "get-content",
    "type",
    "gc",
    "select-string",
}
_PWSH_REMOVE = {"remove-item", "rm", "ri", "del", "erase", "rd", "rmdir"}
_SHELL_NAMES: tuple[Shell, ...] = ("bash", "zsh", "pwsh")


def _decision(action: _ACTION, reason: str) -> PolicyDecision:
    return PolicyDecision(action=action, reason=reason)


def _sections(
    text: str, shell: Shell, start: int = 0, end: str = "", depth: int = 0
) -> tuple[list[str], int]:
    """Find executable sections while preserving quotes for the shell-specific lexer."""
    if depth >= _MAX_DEPTH:
        raise ValueError("Слишком много вложенных подкоманд.")
    escape = _BACKTICK if shell == "pwsh" else "\\"
    sections: list[str] = []
    fragment: list[str] = []
    quote = ""
    index = start
    while index < len(text):
        char = text[index]
        following = text[index + 1 : index + 2]
        if char == escape and quote != "'" and following:
            if following != "\n":
                fragment.extend((char, following))
            index += 2
            continue
        if not quote and char == end:
            sections.append("".join(fragment))
            return sections, index + 1
        if char == quote:
            if shell == "pwsh" and char == following:
                fragment.extend((char, char))
                index += 2
                continue
            quote = ""
        elif not quote and char in {"'", '"'}:
            quote = char
        elif quote != "'" and (char + following == "$(" or (shell != "pwsh" and char == _BACKTICK)):
            size = 1 if char == _BACKTICK else 2
            nested, index = _sections(text, shell, index + size, _BACKTICK if size == 1 else ")", depth + 1)
            sections.extend(nested)
            fragment.append(_DYNAMIC)
            continue
        elif not quote:
            expansion = _SIMPLE_EXPANSION.match(text, index) if char == "$" else None
            if expansion is not None:
                fragment.append(expansion[0])
                index = expansion.end()
                continue
            if char == "#" and (not fragment or fragment[-1].isspace()):
                line_end = text.find("\n", index)
                index = len(text) if line_end == -1 else line_end
                continue
            if char in ";|&\n\r{}()":
                sections.append("".join(fragment))
                fragment.clear()
                if char == "(":
                    nested, index = _sections(text, shell, index + 1, ")", depth + 1)
                    sections.extend(nested)
                    continue
                index += 1
                continue
        fragment.append(char)
        index += 1
    if quote or end:
        raise ValueError("Незакрытая кавычка или подкоманда.")
    sections.append("".join(fragment))
    return sections, index


def _words(section: str, shell: Shell) -> list[str]:
    if shell == "pwsh":
        return [
            re.sub(r"\x60(.)", r"\1", word).replace('"', "").replace("'", "")
            for word in _PWSH_WORD.findall(section)
        ]
    lexer = shlex.shlex(section, posix=True, punctuation_chars="<>")
    lexer.whitespace_split = True
    lexer.commenters = ""
    return list(lexer)


def _command_name(word: str) -> str:
    basename = word.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    return basename.removesuffix(".exe").removesuffix(".com")


def _head(words: list[str]) -> tuple[str, list[str]]:
    while words:
        name = _command_name(words[0])
        if name in _PREFIXES or _ASSIGNMENT.match(words[0]):
            words = words[1:]
        elif name in _WRAPPERS:
            words = words[1:]
            if words and words[0] == "--":
                words = words[1:]
            if words and words[0].startswith("-"):
                return name, words
        else:
            return name, words[1:]
    return "", []


def _root_target(argument: str) -> bool:
    for prefix in ("-path:", "-literalpath:"):
        if argument.casefold().startswith(prefix):
            argument = argument[len(prefix) :]
    path = argument.replace("\\", "/").rstrip(",").casefold()
    if path in {"~", "$home", "${home}", "$env:userprofile", "$env:systemdrive"}:
        return True
    if re.fullmatch(r"(?:[a-z]:)?/+(?:\*)?", path):
        return True
    return path in {"~/*", "$home/*", "${home}/*", "$env:userprofile/*"} or posixpath.normpath(path) in {
        "/",
        "//",
        "~",
        "$home",
        "${home}",
        "$env:userprofile",
    }


def _git_arguments(args: list[str]) -> list[str]:
    index = 0
    options_with_values = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env"}
    while index < len(args) and args[index].startswith("-"):
        index += 2 if args[index] in options_with_values else 1
    return args[index:]


def _evaluate(words: list[str], shell: Shell, depth: int) -> PolicyDecision | None:
    name, args = _head(words)
    lowered = [arg.casefold() for arg in args]
    if not name:
        return None
    if name in {"shutdown", "reboot", "halt", "poweroff", "format-volume", "format"} or (
        name == "mkfs" or name.startswith("mkfs.")
    ):
        return _decision("deny", "Команда затрагивает систему или файловую систему.")
    if name == "dd" and any(arg.startswith("of=/dev/") for arg in lowered):
        return _decision("deny", "Запись напрямую в устройство запрещена.")
    if (name in _READERS or any("<" in arg for arg in args)) and any(
        _PROTECTED_ENV.search(arg) for arg in args
    ):
        return _decision("deny", "Чтение окружения другого процесса запрещено.")
    if shell == "pwsh" and name in _PWSH_REMOVE:
        switches = [arg.partition(":")[0] for arg in lowered]
        recursive = any(arg.startswith("-r") and "-recurse".startswith(arg) for arg in switches)
        if recursive and any(_root_target(arg) for arg in args):
            return _decision("deny", "Удаление корня диска или домашнего каталога запрещено.")
        return _decision("ask", "Команда удаляет файлы.")
    if name == "rm":
        options = args[: args.index("--")] if "--" in args else args
        recursive = any(
            arg == "--recursive" or re.fullmatch(r"-[A-Za-z]*[rR][A-Za-z]*", arg) for arg in options
        )
        force = any(arg == "--force" or re.fullmatch(r"-[A-Za-z]*f[A-Za-z]*", arg) for arg in options)
        if recursive and any(_root_target(arg) for arg in args):
            return _decision("deny", "Удаление корня диска или домашнего каталога запрещено.")
        if recursive or force:
            return _decision("ask", "Рекурсивное или принудительное удаление требует подтверждения.")
    if name == "git":
        git_args = _git_arguments(args)
        if git_args[:1] == ["push"] or (git_args[:1] == ["reset"] and "--hard" in git_args):
            return _decision("ask", "Операция Git может менять удалённый репозиторий или удалять изменения.")
    if (
        (re.fullmatch(r"pip(?:[0-9.]+)?", name) and lowered[:1] == ["install"])
        or (name.startswith("python") and lowered[:3] == ["-m", "pip", "install"])
        or (name == "npm" and lowered[:1] in (["install"], ["i"]))
    ):
        return _decision("ask", "Установка пакетов требует подтверждения.")
    if name in {"kill", "stop-process", "chown", "invoke-expression", "iex", "eval", "source", "."} or (
        name == "chmod"
        and any(arg == "--recursive" or re.fullmatch(r"-[A-Za-z]*R[A-Za-z]*", arg) for arg in args)
    ):
        return _decision("ask", "Команда требует подтверждения.")
    if name in {*_SHELL_NAMES, "sh", "powershell"}:
        flag = "-command" if name in {"pwsh", "powershell"} and "-command" in lowered else "-c"
        if flag in lowered and lowered.index(flag) + 1 < len(args) and depth + 1 < _MAX_DEPTH:
            nested_shell: Shell = "pwsh" if name in {"pwsh", "powershell"} else "bash"
            return _classify(args[lowered.index(flag) + 1], nested_shell, depth + 1)
        return _decision("ask", "Вызов оболочки с непрозрачным содержимым требует подтверждения.")
    if name in _WRAPPERS or _DYNAMIC in name or "$" in name:
        return _decision("ask", "Команда вычисляется динамически или запускается через обёртку.")
    return None


def _classify(cmd: str, shell: Shell, depth: int = 0) -> PolicyDecision:
    if "\0" in cmd or not cmd.strip():
        return _decision("deny", "Команда пуста или содержит недопустимый символ.")
    if shell != "pwsh" and _FORK_FUNCTION.search(cmd):
        return _decision("deny", "Опасная конструкция создания процессов.")
    best = _decision("allow", "Команда разрешена.")
    try:
        sections, _ = _sections(cmd, shell)
        for section in sections:
            decision = _evaluate(_words(section, shell), shell, depth)
            if decision and _RANK[decision.action] > _RANK[best.action]:
                best = decision
            if best.action == "deny":
                break
    except ValueError as exc:
        return _decision("ask", f"Команду нельзя однозначно разобрать: {exc}")
    return best


def classify(cmd: str, shell: Shell, network: bool, mode: str) -> PolicyDecision:
    """Apply the strictest decision across subcommands and execution modes."""
    result = _classify(cmd, shell)
    if result.action != "allow":
        return result
    if mode == "local":
        return _decision("ask", "Команда будет выполняться на локальном компьютере.")
    if network:
        return _decision("ask", "Команда запрашивает доступ к сети.")
    return result
