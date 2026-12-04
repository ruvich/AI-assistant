"""OpenInference spans exported to Phoenix over OTLP HTTP."""

from __future__ import annotations

import json
import logging
import re
import traceback
from asyncio import CancelledError
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager, nullcontext
from contextvars import ContextVar
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExportResult

if TYPE_CHECKING:
    from assistant.config import Settings

SpanKind = Literal["AGENT", "LLM", "TOOL", "CHAIN"]

_MAX_TEXT = 2000
_WARNING_INTERVAL = 60
_PROMPT = "llm.token_count.prompt"
_COMPLETION = "llm.token_count.completion"
_TOTAL = "llm.token_count.total"
_CACHE_READ = "llm.token_count.prompt_details.cache_read"
_LLM_ATTRIBUTES = {
    "model": "llm.model_name",
    "input_tokens": _PROMPT,
    "output_tokens": _COMPLETION,
    "total_tokens": _TOTAL,
    "cached_tokens": _CACHE_READ,
}
_TOKEN_COUNTS = frozenset({_PROMPT, _COMPLETION, _TOTAL, _CACHE_READ})
_INLINE_SECRET = re.compile(
    r"""(?P<field>(?<![\w.-])["']?[\w.-]*(?:token|key|password|secret|authorization)[\w.-]*"""
    r"""["']?\s*[:=]\s*)(?P<value>"(?:\\.|[^"\\])*(?:"|$)|'(?:\\.|[^'\\])*(?:'|$)"""
    r"""|(?:bearer|basic)\s+[^\s,;}\]]+|[^\s,;}\]"']+)""",
    re.IGNORECASE,
)
_URI_PASSWORD = re.compile(r"(?P<account>\b[\w+.-]+://[^:/\s@]+:)[^/\s@]+(?=@)")
_IN_PHOENIX_EXPORT = ContextVar("in_phoenix_export", default=False)
_provider: TracerProvider | None = None
_init_lock = Lock()


class _ExporterDiagnostics(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not _IN_PHOENIX_EXPORT.get()


_EXPORTER_FILTER = _ExporterDiagnostics()


class _PhoenixExporter(OTLPSpanExporter):
    def __init__(self, endpoint: str) -> None:
        super().__init__(endpoint=endpoint, timeout=5)
        self._last_warning: float | None = None
        self._warning_lock = Lock()
        for name in (OTLPSpanExporter.__module__, "opentelemetry.exporter.otlp.common.http"):
            logging.getLogger(name).addFilter(_EXPORTER_FILTER)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        token = _IN_PHOENIX_EXPORT.set(True)
        try:
            try:
                result = super().export(spans)
            except Exception:  # noqa: BLE001 - keep exporter failures in this background layer.
                result = SpanExportResult.FAILURE
        finally:
            _IN_PHOENIX_EXPORT.reset(token)
        if result is SpanExportResult.FAILURE:
            self._warn()
        return result

    def _warn(self) -> None:
        from assistant.observability.logging import get_logger

        with self._warning_lock:
            now = monotonic()
            if self._last_warning is not None and now - self._last_warning < _WARNING_INTERVAL:
                return
            self._last_warning = now
        get_logger(__name__).warning("phoenix.export_failed", retry_interval_s=_WARNING_INTERVAL)


def init_tracing(settings: Settings) -> None:
    """Configure the application's batch exporter once for this process."""
    global _provider
    with _init_lock:
        if _provider is not None:
            return
        observability = settings.observability
        exporter = _PhoenixExporter(observability.otlp_endpoint)
        provider = TracerProvider(resource=Resource({"service.name": observability.service_name}))
        provider.add_span_processor(BatchSpanProcessor(exporter))
        _provider = provider


def _safe_text(text: str) -> str:
    from assistant.observability.logging import _redact

    def replace(match: re.Match[str]) -> str:
        value = match["value"]
        quote = value[0] if value.startswith(('"', "'")) else ""
        return f"{match['field']}{quote}***{quote}"

    masked = _INLINE_SECRET.sub(replace, _redact(text))
    return _URI_PASSWORD.sub(r"\g<account>***", masked)[:_MAX_TEXT]


def _attribute_text(value: Any) -> str:
    from assistant.observability.logging import _redact

    if isinstance(value, str):
        if value.lstrip().startswith(("{", "[")):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                return _safe_text(value)
        else:
            return _safe_text(value)
    return _safe_text(json.dumps(_redact(value), ensure_ascii=False))


class _Span:
    def __init__(self, raw: trace.Span, kind: SpanKind) -> None:
        self._raw = raw
        self._aliases = _LLM_ATTRIBUTES if kind == "LLM" else {"name": "tool.name"} if kind == "TOOL" else {}
        self._counts: dict[str, int] = {}

    @property
    def trace_id(self) -> str:
        return _trace_id(self._raw)

    def set_attribute(self, key: str, value: Any) -> None:
        self.set_attributes({key: value})

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        from assistant.observability.logging import _SECRET_FIELD

        if not self._raw.is_recording():
            return
        clean: dict[str, str | int | float | bool] = {}
        for alias, value in attributes.items():
            if value is None:
                continue
            key = self._aliases.get(alias, alias)
            if key in _TOKEN_COUNTS and type(value) is int:
                clean[key] = value
                if key in {_PROMPT, _COMPLETION}:
                    self._counts[key] = value
            elif _SECRET_FIELD.search(key):
                clean[_safe_text(key)] = "***"
            else:
                clean[_safe_text(key)] = (
                    value
                    if isinstance(value, (int, float, bool)) and key not in {"input.value", "output.value"}
                    else _attribute_text(value)
                )
        if (
            _TOTAL not in clean
            and {_PROMPT, _COMPLETION} <= self._counts.keys()
            and (_PROMPT in clean or _COMPLETION in clean)
        ):
            clean[_TOTAL] = self._counts[_PROMPT] + self._counts[_COMPLETION]
        self._raw.set_attributes(clean)


@asynccontextmanager
async def span(
    name: str, kind: SpanKind, attrs: Mapping[str, Any] | None = None, *, activate: bool = True
) -> AsyncIterator[_Span]:
    """Keep a span current across awaits unless the caller streams across task boundaries."""
    tracer = trace.get_tracer(__name__, tracer_provider=_provider)
    raw = tracer.start_span(name, attributes={"openinference.span.kind": kind})
    context = (
        trace.use_span(raw, record_exception=False, set_status_on_exception=False)
        if activate
        else nullcontext()
    )
    try:
        with context:
            current = _Span(raw, kind)
            if attrs:
                current.set_attributes(attrs)
            try:
                yield current
            except (Exception, CancelledError) as exc:
                if raw.is_recording():
                    message = _safe_text(str(exc))
                    raw.set_status(trace.Status(trace.StatusCode.ERROR, message))
                    raw.record_exception(
                        exc,
                        attributes={
                            "exception.message": message,
                            "exception.stacktrace": _safe_text("".join(traceback.format_exception(exc))),
                        },
                        escaped=True,
                    )
                raise
    finally:
        raw.end()


def _trace_id(span: trace.Span) -> str:
    context = span.get_span_context()
    return trace.format_trace_id(context.trace_id) if context.is_valid else "-"


def current_trace_id() -> str:
    """Return the current trace ID, or a dash outside a trace."""
    return _trace_id(trace.get_current_span())
