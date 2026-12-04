"""HttpLLMClient — единственная точка выхода к моделям: LiteLLM Proxy по OpenAI-совместимому HTTP API.

Ручная проверка: uv run python -m assistant.llm.client "Привет"
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Self

import httpx

from assistant.config import Settings, get_settings
from assistant.contracts import LLMDone, LLMError, LLMEvent, Message, TextDelta, ToolCall, ToolSpec, Usage
from assistant.observability.tracing import current_trace_id, init_tracing, span

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
RETRY_EXCEPTIONS: tuple[type[Exception], ...] = (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout)
RETRY_DELAYS_S = (1.0, 2.0, 4.0)
EMBED_BATCH = 64
ERROR_BODY_LIMIT = 500
COST_HEADER = "x-litellm-response-cost"

SleepFn = Callable[[float], Awaitable[None]]


# ---------- Преобразование в формат OpenAI (раздел 4.3) ----------


def to_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Message → OpenAI. Поле kind наружу не отправляется."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content or ""})
        elif m.role == "assistant" and m.tool_calls:
            out.append(
                {
                    "role": "assistant",
                    "content": m.content,
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {
                                "name": c.name,
                                "arguments": json.dumps(c.arguments, ensure_ascii=False),
                            },
                        }
                        for c in m.tool_calls
                    ],
                }
            )
        else:
            out.append({"role": m.role, "content": m.content or ""})
    return out


def to_openai_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in tools
    ]


def parse_arguments(raw: str) -> dict[str, Any]:
    """Аргументы tool call: пустая строка → {}; не JSON-объект → {"__raw__": строка}."""
    if not raw.strip():
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {"__raw__": raw}
    return value if isinstance(value, dict) else {"__raw__": raw}


def parse_usage(data: dict[str, Any] | None, cost_header: str | None = None) -> Usage:
    data = data or {}
    details = data.get("prompt_tokens_details") or {}
    cost: float | None = None
    if cost_header:
        try:
            cost = float(cost_header)
        except ValueError:
            cost = None
    return Usage(
        input_tokens=int(data.get("prompt_tokens") or 0),
        cached_tokens=int(details.get("cached_tokens") or 0),
        output_tokens=int(data.get("completion_tokens") or 0),
        cost_usd=cost,
    )


class _ToolCallAcc:
    """Сборка одного tool call из фрагментов стрима."""

    def __init__(self) -> None:
        self.id: str | None = None
        self.name: str | None = None
        self.arguments: list[str] = []

    def feed(self, fragment: dict[str, Any]) -> None:
        if fragment.get("id") and self.id is None:
            self.id = fragment["id"]
        fn = fragment.get("function") or {}
        if fn.get("name") and self.name is None:
            self.name = fn["name"]
        if fn.get("arguments"):
            self.arguments.append(fn["arguments"])


class _Retry(Exception):
    """Временная ошибка до начала вывода: можно повторить запрос."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _error_body(text: str) -> str:
    return text.strip()[:ERROR_BODY_LIMIT]


# ---------- Клиент ----------


class HttpLLMClient:
    def __init__(
        self,
        settings: Settings,
        *,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: SleepFn = asyncio.sleep,
    ) -> None:
        self.settings = settings
        key = api_key if api_key is not None else settings.secret("ASSISTANT_LLM_KEY")
        self._http = httpx.AsyncClient(
            base_url=settings.llm.base_url,
            timeout=settings.llm.request_timeout_s,
            headers={"Authorization": f"Bearer {key}"},
            transport=transport,
        )
        self._sleep = sleep
        self._aliases = {
            "main": settings.llm.main_model,
            "cheap": settings.llm.cheap_model,
            "embed": settings.llm.embed_model,
        }

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def _model(self, model: str) -> str:
        return self._aliases.get(model, model)

    # --- chat ---

    def _chat_body(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None,
        model: str,
        trace_meta: dict[str, str] | None,
    ) -> dict[str, Any]:
        metadata = {"trace_id": current_trace_id(), **(trace_meta or {})}
        body: dict[str, Any] = {
            "model": model,
            "messages": to_openai_messages(messages),
            "stream": True,
            "stream_options": {"include_usage": True},
            "metadata": metadata,
        }
        if tools:
            body["tools"] = to_openai_tools(tools)
        return body

    async def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        model: str = "main",
        trace_meta: dict[str, str] | None = None,
    ) -> AsyncIterator[LLMEvent]:
        model_name = self._model(model)
        async with span("llm.chat", "LLM", {"model": model_name}, activate=False) as sp:
            if sp.trace_id != "-":
                trace_meta = {"trace_id": sp.trace_id, **(trace_meta or {})}
            body = self._chat_body(messages, tools, model_name, trace_meta)
            if messages:
                sp.set_attribute(
                    "input.value", messages[-1].model_dump(mode="json", exclude={"kind"}, exclude_none=True)
                )
            attempt = 0
            while True:
                emitted = False
                try:
                    async for event in self._stream_once(body):
                        if isinstance(event, TextDelta):
                            emitted = True
                            yield event
                        else:
                            sp.set_attributes(
                                {
                                    "input_tokens": event.usage.input_tokens,
                                    "output_tokens": event.usage.output_tokens,
                                    "cached_tokens": event.usage.cached_tokens,
                                    "output.value": event.message.model_dump(
                                        mode="json", exclude={"kind"}, exclude_none=True
                                    ),
                                }
                            )
                            yield event
                            return
                except RETRY_EXCEPTIONS as exc:
                    if emitted:
                        raise LLMError(f"Обрыв ответа шлюза моделей: {type(exc).__name__}") from exc
                    error: _Retry = _Retry(f"Шлюз моделей недоступен: {type(exc).__name__}")
                except _Retry as exc:
                    error = exc
                if attempt >= len(RETRY_DELAYS_S):
                    raise LLMError(str(error), status=error.status, retryable=True)
                await self._sleep(RETRY_DELAYS_S[attempt])
                attempt += 1

    async def _stream_once(self, body: dict[str, Any]) -> AsyncIterator[LLMEvent]:
        async with self._http.stream("POST", "/chat/completions", json=body) as resp:
            if resp.status_code >= 400:
                text = _error_body((await resp.aread()).decode("utf-8", "replace"))
                if resp.status_code in RETRY_STATUSES:
                    raise _Retry(f"Шлюз моделей ответил {resp.status_code}: {text}", status=resp.status_code)
                raise LLMError(f"Шлюз моделей ответил {resp.status_code}: {text}", status=resp.status_code)

            cost_header = resp.headers.get(COST_HEADER)
            parts: list[str] = []
            calls: dict[int, _ToolCallAcc] = {}
            finish_reason: str | None = None
            usage_data: dict[str, Any] | None = None

            async for line in resp.aiter_lines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue  # пустые строки, комментарии ": ping", event:
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError as exc:
                    raise LLMError(f"Некорректный чанк стрима: {_error_body(payload)}") from exc
                if chunk.get("error"):
                    raise LLMError(f"Ошибка шлюза моделей: {_error_body(json.dumps(chunk['error']))}")
                if chunk.get("usage"):
                    usage_data = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    parts.append(delta["content"])
                    yield TextDelta(text=delta["content"])
                for pos, fragment in enumerate(delta.get("tool_calls") or []):
                    index = fragment.get("index", pos)
                    calls.setdefault(index, _ToolCallAcc()).feed(fragment)
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]

            tool_calls = [
                ToolCall(
                    id=acc.id or f"call_{index}",
                    name=acc.name or "",
                    arguments=parse_arguments("".join(acc.arguments)),
                )
                for index, acc in sorted(calls.items())
            ]
            text = "".join(parts)
            message = Message(
                role="assistant", content=text if text or not tool_calls else None, tool_calls=tool_calls
            )
            yield LLMDone(
                message=message,
                usage=parse_usage(usage_data, cost_header),
                finish_reason=finish_reason or ("tool_calls" if tool_calls else "stop"),
            )

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        model: str = "cheap",
        trace_meta: dict[str, str] | None = None,
    ) -> LLMDone:
        async for event in self.stream(messages, tools, model=model, trace_meta=trace_meta):
            if isinstance(event, LLMDone):
                return event
        raise LLMError("Стрим завершился без финального ответа")

    # --- embeddings ---

    async def embed(self, texts: list[str], model: str = "embed") -> list[list[float]]:
        model_name = self._model(model)
        vectors: list[list[float]] = []
        async with span(
            "llm.embed", "LLM", {"model": model_name, "count": len(texts), "input.value": texts[:1]}
        ) as sp:
            prompt_tokens: int | None = None
            for start in range(0, len(texts), EMBED_BATCH):
                batch = texts[start : start + EMBED_BATCH]
                data = await self._post_json("/embeddings", {"model": model_name, "input": batch})
                items = sorted(data.get("data") or [], key=lambda d: d["index"])
                if len(items) != len(batch):
                    raise LLMError(f"Шлюз вернул {len(items)} эмбеддингов вместо {len(batch)}")
                vectors.extend(item["embedding"] for item in items)
                usage = data.get("usage")
                if isinstance(usage, dict) and isinstance(tokens := usage.get("prompt_tokens"), int):
                    prompt_tokens = (prompt_tokens or 0) + tokens
            if prompt_tokens is not None:
                sp.set_attributes({"input_tokens": prompt_tokens, "output_tokens": 0})
            sp.set_attribute(
                "output.value", {"vectors": len(vectors), "dimensions": len(vectors[0]) if vectors else 0}
            )
        return vectors

    async def _post_json(self, url: str, body: dict[str, Any]) -> dict[str, Any]:
        attempt = 0
        while True:
            try:
                resp = await self._http.post(url, json=body)
                if resp.status_code < 400:
                    return resp.json()
                text = _error_body(resp.text)
                if resp.status_code not in RETRY_STATUSES:
                    raise LLMError(
                        f"Шлюз моделей ответил {resp.status_code}: {text}", status=resp.status_code
                    )
                error = _Retry(f"Шлюз моделей ответил {resp.status_code}: {text}", status=resp.status_code)
            except RETRY_EXCEPTIONS as exc:
                error = _Retry(f"Шлюз моделей недоступен: {type(exc).__name__}")
            if attempt >= len(RETRY_DELAYS_S):
                raise LLMError(str(error), status=error.status, retryable=True)
            await self._sleep(RETRY_DELAYS_S[attempt])
            attempt += 1


# ---------- Ручная проверка ----------


async def _demo(text: str) -> int:
    settings = get_settings()
    try:
        client = HttpLLMClient(settings)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 2
    async with client:
        init_tracing(settings)
        try:
            async for event in client.stream([Message(role="user", content=text)]):
                if isinstance(event, TextDelta):
                    print(event.text, end="", flush=True)
                else:
                    print(f"\n\n[finish_reason={event.finish_reason}] {event.usage.model_dump()}")
        except LLMError as exc:
            print(f"\nОшибка LLM (status={exc.status}): {exc}", file=sys.stderr)
            return 1
    return 0


def main() -> None:
    text = " ".join(sys.argv[1:]) or "Привет"
    raise SystemExit(asyncio.run(_demo(text)))


if __name__ == "__main__":
    main()
