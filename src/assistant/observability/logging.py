"""Structured application and standard-library logs."""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from typing import TYPE_CHECKING, Any

import structlog
from structlog import contextvars, processors, stdlib

from assistant.observability import tracing

if TYPE_CHECKING:
    from assistant.config import Settings

EVENT_NAMES = frozenset(
    {
        "task.started",
        "task.finished",
        "task.failed",
        "llm.call",
        "tool.started",
        "tool.finished",
        "approval.requested",
        "approval.resolved",
        "mcp.connected",
        "mcp.error",
        "job.fired",
        "memory.recall_failed",
        "context.compacted",
        "skill.invalid",
        "skill.duplicate",
    }
)

_MASK = "***"
_SECRET_FIELD = re.compile(r"token|key|password|secret|authorization", re.IGNORECASE)
_SECRET_TEXT = re.compile(
    r"sk-[A-Za-z0-9_-]{16,}|(?:ghp_|github_pat_)[A-Za-z0-9_-]+|(?<!\d)\d{8,10}:[A-Za-z0-9_-]{35}"
)
_MAX_DEPTH = 16


@contextmanager
def bind_context(**fields: Any) -> Iterator[None]:
    """Add task or session fields to logs for the duration of a `with` block."""
    with contextvars.bound_contextvars(**fields):
        yield


def _record_context(_logger: Any, _name: str, event: dict[str, Any]) -> dict[str, Any]:
    record = event["_record"]
    timestamp = datetime.fromtimestamp(record.created, tz=UTC)
    event["timestamp"] = timestamp.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    event.setdefault("trace_id", tracing.current_trace_id())
    return event


def _redact(value: Any, depth: int = 0) -> Any:
    if isinstance(value, str):
        return _SECRET_TEXT.sub(_MASK, value)
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return _SECRET_TEXT.sub(_MASK, value.decode("utf-8", errors="replace"))
    if depth >= _MAX_DEPTH:
        return _MASK
    if isinstance(value, Mapping):
        cleaned = {}
        for key, item in value.items():
            name = str(key)
            cleaned[_SECRET_TEXT.sub(_MASK, name)] = (
                _MASK if _SECRET_FIELD.search(name) else _redact(item, depth + 1)
            )
        return cleaned
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_redact(item, depth + 1) for item in value]
    return _SECRET_TEXT.sub(_MASK, str(value))


def _redact_event(_logger: Any, _name: str, event: dict[str, Any]) -> dict[str, Any]:
    return _redact(event)


def configure_logging(settings: Settings) -> None:
    """Write JSON logs to stdout and rotate the configured UTF-8 file."""
    path = settings.observability.log_file
    path.parent.mkdir(parents=True, exist_ok=True)

    formatter = stdlib.ProcessorFormatter(
        foreign_pre_chain=[stdlib.ExtraAdder()],
        processors=[
            contextvars.merge_contextvars,
            stdlib.add_log_level,
            stdlib.add_logger_name,
            _record_context,
            processors.format_exc_info,
            stdlib.ProcessorFormatter.remove_processors_meta,
            _redact_event,
            processors.JSONRenderer(),
        ],
    )
    stdout = logging.StreamHandler(sys.stdout)
    file = RotatingFileHandler(path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
    for handler in (stdout, file):
        handler.setFormatter(formatter)
    # A failed sink must not make stdlib print the original, unmasked arguments to stderr.
    logging.raiseExceptions = False
    logging.basicConfig(level=logging.INFO, handlers=[stdout, file], force=True)
    for name in ("uvicorn", "uvicorn.access", "uvicorn.error", "aiogram"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True
        logger.disabled = False

    structlog.configure(
        processors=[stdlib.filter_by_level, stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=stdlib.LoggerFactory(),
        wrapper_class=stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )


def get_logger(name: str) -> Any:
    """Return the module's structlog logger."""
    return structlog.get_logger(name)
