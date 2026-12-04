from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Iterator
from unittest.mock import Mock

import httpx
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from assistant.config import ObservabilityCfg, Settings
from assistant.contracts import Message
from assistant.llm.client import HttpLLMClient
from assistant.observability import logging as app_logging
from assistant.observability import tracing


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    memory = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(memory))
    monkeypatch.setattr(tracing, "_provider", provider)
    yield memory
    provider.shutdown()


async def test_parentage_and_openinference_attributes(exporter: InMemorySpanExporter) -> None:
    assert tracing.current_trace_id() == "-"
    async with tracing.span("agent.task", "AGENT", {"session.id": "s1", "user.id": "owner"}):
        trace_id = tracing.current_trace_id()
        assert len(trace_id) == 32
        async with tracing.span("agent.step", "CHAIN", {"step": 1}):
            async with tracing.span("llm.chat", "LLM", {"model": "main"}) as llm:
                llm.set_attribute("input_tokens", 12)
                llm.set_attributes({"output_tokens": 5, "cached_tokens": 2})
            async with tracing.span("tool.run", "TOOL", {"name": "echo"}) as tool:
                tool.set_attribute("output.value", "tool result")
        assert tracing.current_trace_id() == trace_id
    assert tracing.current_trace_id() == "-"

    spans = {item.name: item for item in exporter.get_finished_spans()}
    agent, step, llm, tool = (spans[name] for name in ("agent.task", "agent.step", "llm.chat", "tool.run"))
    assert agent.parent is None and step.parent == agent.context
    assert llm.parent == step.context and tool.parent == step.context
    assert agent.attributes["openinference.span.kind"] == "AGENT"
    assert step.attributes["openinference.span.kind"] == "CHAIN"
    assert llm.attributes["openinference.span.kind"] == "LLM"
    assert tool.attributes["openinference.span.kind"] == "TOOL"
    assert llm.attributes["llm.model_name"] == "main"
    assert llm.attributes["llm.token_count.prompt"] == 12
    assert llm.attributes["llm.token_count.completion"] == 5
    assert llm.attributes["llm.token_count.total"] == 17
    assert tool.attributes["tool.name"] == "echo"
    assert agent.attributes["session.id"] == "s1"


async def test_attributes_and_exception_are_redacted(exporter: InMemorySpanExporter) -> None:
    sample = "sk-" + "x" * 20
    original = "opaque-fixture-value"
    with pytest.raises(RuntimeError, match="password"):
        async with tracing.span("tool.run", "TOOL", {"input.value": json.dumps({"api_key": original})}) as op:
            op.set_attribute("output.value", "x" * 1999 + sample + "tail")
            op.set_attribute("http.authorization", original)
            raise RuntimeError(f"password={original} {sample}")

    [span] = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert "***" in span.status.description
    assert span.attributes["http.authorization"] == "***"
    assert json.loads(span.attributes["input.value"])["api_key"] == "***"
    assert len(span.attributes["output.value"]) == 2000
    [event] = span.events
    assert event.name == "exception"
    assert all(original not in str(value) and sample not in str(value) for value in event.attributes.values())
    assert original not in span.status.description and sample not in span.status.description
    assert tracing.current_trace_id() == "-"


async def test_production_setup_batches_and_uses_configured_service(monkeypatch: pytest.MonkeyPatch) -> None:
    memory = InMemorySpanExporter()
    factory = Mock(return_value=memory)
    monkeypatch.setattr(tracing, "_provider", None)
    monkeypatch.setattr(tracing, "_PhoenixExporter", factory)
    settings = Settings(
        observability=ObservabilityCfg(
            service_name="assistant-test", otlp_endpoint="http://127.0.0.1:9999/v1/traces"
        )
    )
    tracing.init_tracing(settings)
    provider = tracing._provider
    assert provider is not None
    try:
        tracing.init_tracing(settings)
        assert tracing._provider is provider
        factory.assert_called_once_with("http://127.0.0.1:9999/v1/traces")
        async with tracing.span("agent.task", "AGENT"):
            pass
        assert provider.force_flush(timeout_millis=2000)
        [span] = memory.get_finished_spans()
        assert span.resource.attributes["service.name"] == "assistant-test"
    finally:
        provider.shutdown()


def test_unavailable_phoenix_warns_at_most_once_per_minute(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    logger = Mock()
    monkeypatch.setattr(app_logging, "get_logger", lambda _: logger)
    times = iter([100.0, 101.0, 159.9, 160.0])
    monkeypatch.setattr(tracing, "monotonic", lambda: next(times))

    def fail(_self: object, _spans: object) -> SpanExportResult:
        logging.getLogger("opentelemetry.exporter.otlp.common.http").warning("OTLP retry details")
        return SpanExportResult.FAILURE

    monkeypatch.setattr(tracing.OTLPSpanExporter, "export", fail)
    exporter = tracing._PhoenixExporter("http://127.0.0.1:9999/v1/traces")
    try:
        for _ in range(4):
            assert exporter.export(()) is SpanExportResult.FAILURE
        assert logger.warning.call_count == 2
        assert "OTLP retry details" not in caplog.text
    finally:
        exporter.shutdown()


async def test_client_traces_request_response_and_exported_trace_id(exporter: InMemorySpanExporter) -> None:
    observed = {}
    fixture_secret = "sk-" + "x" * 20

    def response(request: httpx.Request) -> httpx.Response:
        observed.update(json.loads(request.content))
        delta = {"choices": [{"delta": {"content": "response " + fixture_secret}, "finish_reason": "stop"}]}
        usage = {"choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11}}
        text = "".join(f"data: {json.dumps(event)}\n\n" for event in (delta, usage)) + "data: [DONE]\n\n"
        return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})

    async with HttpLLMClient(Settings(), api_key="fake", transport=httpx.MockTransport(response)) as client:
        events = [
            event async for event in client.stream([Message(role="user", content=f"input {fixture_secret}")])
        ]
    assert events
    [span] = exporter.get_finished_spans()
    assert span.name == "llm.chat"
    assert observed["metadata"]["trace_id"] == f"{span.context.trace_id:032x}"
    assert json.loads(span.attributes["input.value"])["content"] == "input ***"
    assert json.loads(span.attributes["output.value"])["content"] == "response ***"
    assert span.attributes["llm.token_count.total"] == 11


async def test_embedding_trace_summarizes_vectors(exporter: InMemorySpanExporter) -> None:
    def response(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [0.25, 0.5]}], "usage": {"prompt_tokens": 4}},
        )

    async with HttpLLMClient(Settings(), api_key="fake", transport=httpx.MockTransport(response)) as client:
        assert await client.embed(["embedding prompt"]) == [[0.25, 0.5]]

    [span] = exporter.get_finished_spans()
    assert span.name == "llm.embed"
    assert json.loads(span.attributes["input.value"]) == ["embedding prompt"]
    assert json.loads(span.attributes["output.value"]) == {"vectors": 1, "dimensions": 2}
    assert span.attributes["llm.token_count.total"] == 4


async def test_closing_chat_stream_from_another_task_does_not_change_parent(
    exporter: InMemorySpanExporter,
) -> None:
    def response(_request: httpx.Request) -> httpx.Response:
        event = {"choices": [{"delta": {"content": "first part"}}]}
        return httpx.Response(200, text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")

    async with (
        HttpLLMClient(Settings(), api_key="fake", transport=httpx.MockTransport(response)) as client,
        tracing.span("agent.task", "AGENT"),
    ):
        parent_id = trace.get_current_span().get_span_context().span_id
        stream = client.stream([Message(role="user", content="hello")])
        await anext(stream)
        assert trace.get_current_span().get_span_context().span_id == parent_id
        await asyncio.create_task(stream.aclose())
        assert trace.get_current_span().get_span_context().span_id == parent_id

    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert spans["llm.chat"].parent == spans["agent.task"].context
