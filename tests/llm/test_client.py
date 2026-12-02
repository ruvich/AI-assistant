from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
import respx

from assistant.config import LlmCfg, Settings
from assistant.contracts import LLMDone, LLMError, Message, TextDelta, ToolCall, ToolSpec
from assistant.llm.client import HttpLLMClient, parse_arguments, to_openai_messages, to_openai_tools

FIXTURES = Path(__file__).parent / "fixtures"
BASE = "http://gw.test/v1"
CHAT_URL = f"{BASE}/chat/completions"
EMBED_URL = f"{BASE}/embeddings"
SSE_HEADERS = {"content-type": "text/event-stream"}


def sse(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def sse_response(name: str, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(200, content=sse(name), headers={**SSE_HEADERS, **(headers or {})})


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("ASSISTANT_CONFIG", str(tmp_path / "missing.yaml"))
    monkeypatch.chdir(tmp_path)
    return Settings(llm=LlmCfg(base_url=BASE, main_model="gpt-main", cheap_model="gpt-cheap"))


class Sleeps:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


@pytest.fixture
def sleeps() -> Sleeps:
    return Sleeps()


@pytest.fixture
async def client(settings: Settings, sleeps: Sleeps) -> AsyncIterator[HttpLLMClient]:
    c = HttpLLMClient(settings, api_key="sk-test", sleep=sleeps)
    yield c
    await c.aclose()


async def collect(client: HttpLLMClient, **kwargs: object) -> list[object]:
    return [e async for e in client.stream([Message(role="user", content="привет")], **kwargs)]  # type: ignore[arg-type]


# ---------- Стриминг текста ----------


@respx.mock
async def test_text_stream_three_deltas_and_usage(client: HttpLLMClient) -> None:
    route = respx.post(CHAT_URL).mock(
        return_value=sse_response("text_stream.sse", {"x-litellm-response-cost": "0.0031"})
    )
    events = await collect(client, trace_meta={"session_id": "s_1", "task_id": "t_1"})

    deltas = [e for e in events if isinstance(e, TextDelta)]
    assert [d.text for d in deltas] == ["Привет", ", как ", "дела?"]
    done = events[-1]
    assert isinstance(done, LLMDone) and len(events) == 4
    assert done.message.content == "Привет, как дела?" and done.message.tool_calls == []
    assert done.finish_reason == "stop"
    assert (done.usage.input_tokens, done.usage.output_tokens, done.usage.cached_tokens) == (120, 7, 64)
    assert done.usage.cost_usd == pytest.approx(0.0031)

    request = route.calls.last.request
    assert request.headers["authorization"] == "Bearer sk-test"
    body = json.loads(request.content)
    assert body["model"] == "gpt-main"  # алиас main → llm.main_model
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert body["messages"] == [{"role": "user", "content": "привет"}]
    assert body["metadata"]["session_id"] == "s_1" and body["metadata"]["task_id"] == "t_1"
    assert "trace_id" in body["metadata"]
    assert "tools" not in body


# ---------- Tool calls ----------


@respx.mock
async def test_two_tool_calls_split_arguments(client: HttpLLMClient) -> None:
    respx.post(CHAT_URL).mock(return_value=sse_response("tool_calls.sse"))
    events = await collect(client)
    assert not any(isinstance(e, TextDelta) for e in events)
    done = events[-1]
    assert isinstance(done, LLMDone)
    assert done.finish_reason == "tool_calls"
    assert done.message.content is None
    assert done.message.tool_calls == [
        ToolCall(id="call_a", name="read_file", arguments={"path": "доки/a.txt", "limit": 10}),
        ToolCall(id="call_b", name="list_tree", arguments={"path": ".", "depth": 2}),
    ]
    assert done.usage.input_tokens == 300 and done.usage.cost_usd is None


@respx.mock
async def test_broken_json_arguments_become_raw(client: HttpLLMClient) -> None:
    respx.post(CHAT_URL).mock(return_value=sse_response("bad_args.sse"))
    done = (await collect(client))[-1]
    assert isinstance(done, LLMDone)
    first, second = done.message.tool_calls
    assert first.arguments == {"__raw__": '{"path": "a.txt"'}
    assert second.arguments == {}  # пустая строка → {}


def test_parse_arguments() -> None:
    assert parse_arguments("") == {}
    assert parse_arguments("  ") == {}
    assert parse_arguments('{"a": 1}') == {"a": 1}
    assert parse_arguments("[1, 2]") == {"__raw__": "[1, 2]"}
    assert parse_arguments("{oops") == {"__raw__": "{oops"}


# ---------- Ретраи и ошибки ----------


@respx.mock
async def test_retry_503_503_then_success(client: HttpLLMClient, sleeps: Sleeps) -> None:
    route = respx.post(CHAT_URL).mock(
        side_effect=[
            httpx.Response(503, text="busy"),
            httpx.Response(503, text="busy"),
            sse_response("text_stream.sse"),
        ]
    )
    events = await collect(client)
    assert isinstance(events[-1], LLMDone)
    assert route.call_count == 3
    assert sleeps.calls == [1.0, 2.0]


@respx.mock
async def test_400_raises_without_retry(client: HttpLLMClient, sleeps: Sleeps) -> None:
    route = respx.post(CHAT_URL).mock(return_value=httpx.Response(400, text="x" * 2000))
    with pytest.raises(LLMError) as info:
        await collect(client)
    assert info.value.status == 400 and info.value.retryable is False
    assert len(str(info.value)) < 600  # тело обрезано до 500 символов
    assert route.call_count == 1 and sleeps.calls == []


@respx.mock
async def test_retries_exhausted(client: HttpLLMClient, sleeps: Sleeps) -> None:
    route = respx.post(CHAT_URL).mock(return_value=httpx.Response(429, text="rate limit"))
    with pytest.raises(LLMError) as info:
        await collect(client)
    assert info.value.status == 429 and info.value.retryable is True
    assert route.call_count == 4  # 1 + 3 повтора
    assert sleeps.calls == [1.0, 2.0, 4.0]


@respx.mock
async def test_connect_error_retried(client: HttpLLMClient, sleeps: Sleeps) -> None:
    route = respx.post(CHAT_URL).mock(
        side_effect=[httpx.ConnectError("refused"), sse_response("text_stream.sse")]
    )
    events = await collect(client)
    assert isinstance(events[-1], LLMDone) and route.call_count == 2 and sleeps.calls == [1.0]


class _BreaksAfterText(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'data: {"choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}\n\n'
        raise httpx.ReadTimeout("stalled")


@respx.mock
async def test_no_retry_after_text_emitted(client: HttpLLMClient, sleeps: Sleeps) -> None:
    route = respx.post(CHAT_URL).mock(
        return_value=httpx.Response(200, stream=_BreaksAfterText(), headers=SSE_HEADERS)
    )
    received: list[object] = []
    with pytest.raises(LLMError) as info:
        async for event in client.stream([Message(role="user", content="hi")]):
            received.append(event)
    assert [e.text for e in received if isinstance(e, TextDelta)] == ["Hello"]
    assert info.value.retryable is False
    assert route.call_count == 1 and sleeps.calls == []


# ---------- complete() и embed() ----------


@respx.mock
async def test_complete_uses_cheap_and_returns_done(client: HttpLLMClient) -> None:
    route = respx.post(CHAT_URL).mock(return_value=sse_response("text_stream.sse"))
    tool = ToolSpec(name="echo", description="d", parameters={"type": "object", "properties": {}})
    done = await client.complete([Message(role="user", content="сожми")], tools=[tool])
    assert isinstance(done, LLMDone) and done.message.content == "Привет, как дела?"
    body = json.loads(route.calls.last.request.content)
    assert body["model"] == "gpt-cheap"
    assert body["tools"] == [
        {"type": "function", "function": {"name": "echo", "description": "d", "parameters": tool.parameters}}
    ]


@respx.mock
async def test_embed_batches_and_order(client: HttpLLMClient) -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        data = [{"index": i, "embedding": [float(len(t)), float(i)]} for i, t in enumerate(texts)]
        return httpx.Response(200, json={"data": list(reversed(data))})  # порядок восстанавливается по index

    route = respx.post(EMBED_URL).mock(side_effect=reply)
    texts = [f"t{i}" for i in range(130)]
    vectors = await client.embed(texts)
    assert route.call_count == 3  # 64 + 64 + 2
    assert [len(json.loads(c.request.content)["input"]) for c in route.calls] == [64, 64, 2]
    assert json.loads(route.calls[0].request.content)["model"] == "embed"
    assert len(vectors) == 130
    assert vectors[0] == [2.0, 0.0] and vectors[65] == [3.0, 1.0]
    assert await client.embed([]) == []


@respx.mock
async def test_embed_retries_then_fails_on_4xx(client: HttpLLMClient, sleeps: Sleeps) -> None:
    respx.post(EMBED_URL).mock(side_effect=[httpx.Response(502), httpx.Response(401, text="Invalid key")])
    with pytest.raises(LLMError) as info:
        await client.embed(["a"])
    assert info.value.status == 401 and "Invalid key" in str(info.value)
    assert sleeps.calls == [1.0]


# ---------- Преобразование сообщений ----------


def test_to_openai_messages_and_tools() -> None:
    msgs = [
        Message(role="system", content="sys", kind="agents_md"),
        Message(role="user", content="Создай файл"),
        Message(
            role="assistant",
            content=None,
            tool_calls=[ToolCall(id="call_1", name="write_file", arguments={"path": "ф.py", "content": "1"})],
        ),
        Message(role="tool", content="ok", tool_call_id="call_1", name="write_file"),
        Message(role="user", content="[Конспект]", kind="summary"),
    ]
    out = to_openai_messages(msgs)
    assert out[0] == {"role": "system", "content": "sys"}  # kind наружу не уходит
    assert out[2]["tool_calls"][0] == {
        "id": "call_1",
        "type": "function",
        "function": {"name": "write_file", "arguments": '{"path": "ф.py", "content": "1"}'},
    }
    assert out[3] == {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
    assert all("kind" not in m for m in out)
    assert to_openai_tools([]) == []


def test_missing_key_raises(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ASSISTANT_LLM_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ASSISTANT_LLM_KEY"):
        HttpLLMClient(settings)
