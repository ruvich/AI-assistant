"""ToolRegistry: реестр инструментов и проверка аргументов по JSON Schema."""

from __future__ import annotations

import re
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from assistant.contracts import Tool, ToolSpec

TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")

_TYPE_NAMES = {
    "string": "строка",
    "integer": "целое число",
    "number": "число",
    "boolean": "логическое значение",
    "array": "массив",
    "object": "объект",
    "null": "null",
}


def _type_name(value: Any) -> str:
    if isinstance(value, list):
        return " или ".join(_TYPE_NAMES.get(v, str(v)) for v in value)
    return _TYPE_NAMES.get(value, str(value))


def _field(path: list[str | int], extra: str | int | None = None) -> str:
    parts = [*path, extra] if extra is not None else list(path)
    out = ""
    for p in parts:
        if isinstance(p, int):
            out += f"[{p}]"
        else:
            out += f".{p}" if out else str(p)
    return out


def _messages(error: ValidationError) -> list[str]:
    """Сообщения об ошибке на русском: «поле path: обязательное»."""
    path = list(error.absolute_path)
    where = f"поле {_field(path)}" if path else "аргументы"
    v, expected, inst = error.validator, error.validator_value, error.instance

    if v == "required" and isinstance(inst, dict):
        return [f"поле {_field(path, name)}: обязательное" for name in expected if name not in inst]
    if v == "additionalProperties" and isinstance(inst, dict):
        allowed = set(error.schema.get("properties", {}))
        patterns = [re.compile(p) for p in error.schema.get("patternProperties", {})]
        extra = [k for k in inst if k not in allowed and not any(p.search(k) for p in patterns)]
        return [f"поле {_field(path, name)}: неизвестное поле" for name in extra]
    if v == "type":
        return [f"{where}: ожидается {_type_name(expected)}"]
    if v == "enum":
        return [f"{where}: допустимые значения: {', '.join(map(repr, expected))}"]
    if v == "const":
        return [f"{where}: допустимое значение: {expected!r}"]
    if v == "minimum":
        return [f"{where}: должно быть не меньше {expected}"]
    if v == "maximum":
        return [f"{where}: должно быть не больше {expected}"]
    if v == "exclusiveMinimum":
        return [f"{where}: должно быть больше {expected}"]
    if v == "exclusiveMaximum":
        return [f"{where}: должно быть меньше {expected}"]
    if v == "minLength":
        return [f"{where}: минимальная длина {expected}"]
    if v == "maxLength":
        return [f"{where}: максимальная длина {expected}"]
    if v == "minItems":
        return [f"{where}: минимум элементов: {expected}"]
    if v == "maxItems":
        return [f"{where}: максимум элементов: {expected}"]
    if v == "pattern":
        return [f"{where}: не соответствует шаблону {expected}"]
    if v in ("oneOf", "anyOf"):
        return [f"{where}: не подходит ни под один из допустимых вариантов"]
    return [f"{where}: {error.message}"]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._validators: dict[str, Draft202012Validator] = {}

    def register(self, tool: Tool) -> None:
        spec = tool.spec
        if not TOOL_NAME_RE.match(spec.name):
            raise ValueError(f"Недопустимое имя инструмента: {spec.name!r}")
        if spec.name in self._tools:
            raise ValueError(f"Инструмент {spec.name!r} уже зарегистрирован")
        Draft202012Validator.check_schema(spec.parameters)
        self._tools[spec.name] = tool
        self._validators[spec.name] = Draft202012Validator(spec.parameters)

    def unregister(self, name: str) -> None:
        """Удаляет инструмент; отсутствующее имя игнорируется."""
        self._tools.pop(name, None)
        self._validators.pop(name, None)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[ToolSpec]:
        """Спецификации в порядке регистрации (стабильный порядок важен для кэша префикса)."""
        return [t.spec for t in self._tools.values()]

    def validate(self, name: str, args: dict[str, Any]) -> list[str]:
        """Список ошибок аргументов на русском; пустой список — аргументы валидны."""
        validator = self._validators.get(name)
        if validator is None:
            return [f"неизвестный инструмент {name}"]
        errors = sorted(
            validator.iter_errors(args), key=lambda e: (list(map(str, e.absolute_path)), e.message)
        )
        result: list[str] = []
        for error in errors:
            for msg in _messages(error):
                if msg not in result:
                    result.append(msg)
        return result

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)
