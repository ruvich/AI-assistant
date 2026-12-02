"""Трассировка. Заглушка PLAT-01 с финальными сигнатурами из PRD 4.2; полную реализацию
(OpenTelemetry → Phoenix) делает PLAT-06.

Использование:
    async with span("llm.chat", "LLM", {"model": "main"}) as s:
        ...
        s.set_attribute("output_tokens", usage.output_tokens)  # значения, известные после вызова
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from assistant.config import Settings

SpanKind = Literal["AGENT", "LLM", "TOOL", "CHAIN"]


class NoopSpan:
    """Минимальный интерфейс спана: реализация PLAT-06 отдаёт объект с теми же методами."""

    def set_attribute(self, key: str, value: Any) -> None:
        pass

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        pass


def init_tracing(settings: Settings) -> None:
    """PLAT-06: TracerProvider + OTLP-экспорт в Phoenix. Пока ничего не делает."""


@asynccontextmanager
async def span(name: str, kind: SpanKind, attrs: Mapping[str, Any] | None = None) -> AsyncIterator[NoopSpan]:
    """Спан вокруг блока кода. Исключения не перехватываются."""
    yield NoopSpan()


def current_trace_id() -> str:
    """Hex trace id текущего спана; без трассировки — "-"."""
    return "-"
