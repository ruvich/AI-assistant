"""Логи. Заглушка PLAT-01 с финальными сигнатурами из PRD 4.2; полную реализацию делает PLAT-05
(JSON в stdout и файл, bind_context, маскировка секретов)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import structlog

if TYPE_CHECKING:
    from assistant.config import Settings


def configure_logging(settings: Settings) -> None:
    """PLAT-05: structlog в JSON + ротация файла. Пока ничего не делает."""


def get_logger(name: str) -> Any:
    """Логгер модуля: get_logger(__name__).info("task.started", task_id=...)."""
    return structlog.get_logger(name)
