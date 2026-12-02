"""MockLLMClient — детерминированная замена LLM для тестов, без сети."""

from __future__ import annotations

import hashlib
import math
import re
import uuid
from collections.abc import AsyncIterator
from typing import Any

from assistant.contracts import LLMDone, LLMEvent, Message, TextDelta, ToolCall, ToolSpec, Usage

CHUNK_SIZE = 8
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _usage() -> Usage:
    return Usage(input_tokens=10, output_tokens=5)


def text_reply(text: str) -> LLMDone:
    """Ответ assistant без инструментов."""
    return LLMDone(message=Message(role="assistant", content=text), usage=_usage(), finish_reason="stop")


def tool_call(name: str, /, **args: Any) -> LLMDone:
    """Ответ assistant с одним вызовом инструмента: tool_call("read_file", path="a.txt")."""
    call = ToolCall(id=f"call_{uuid.uuid4().hex[:8]}", name=name, arguments=args)
    return LLMDone(
        message=Message(role="assistant", content=None, tool_calls=[call]),
        usage=_usage(),
        finish_reason="tool_calls",
    )


class MockLLMClient:
    """Каждый вызов stream/complete берёт следующий элемент сценария.

    Строка — ответ assistant без инструментов; LLMDone — отдаётся как есть.
    Сценарий закончился — AssertionError. calls хранит (messages, tools) каждого вызова.
    """

    def __init__(self, script: list[str | LLMDone], embed_dim: int = 1536) -> None:
        self.script: list[str | LLMDone] = list(script)
        self.embed_dim = embed_dim
        self.calls: list[tuple[list[Message], list[ToolSpec] | None]] = []
        self.models: list[str] = []
        self.embed_calls: list[list[str]] = []

    @property
    def remaining(self) -> int:
        return len(self.script)

    def _next(self, messages: list[Message], tools: list[ToolSpec] | None, model: str) -> LLMDone:
        self.calls.append(([m.model_copy(deep=True) for m in messages], list(tools) if tools else tools))
        self.models.append(model)
        if not self.script:
            raise AssertionError(f"MockLLMClient: сценарий закончился (вызов №{len(self.calls)})")
        item = self.script.pop(0)
        done = text_reply(item) if isinstance(item, str) else item
        return done.model_copy(deep=True)

    async def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        model: str = "main",
        trace_meta: dict[str, str] | None = None,
    ) -> AsyncIterator[LLMEvent]:
        done = self._next(messages, tools, model)
        text = done.message.content or ""
        for i in range(0, len(text), CHUNK_SIZE):
            yield TextDelta(text=text[i : i + CHUNK_SIZE])
        yield done

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        model: str = "cheap",
        trace_meta: dict[str, str] | None = None,
    ) -> LLMDone:
        return self._next(messages, tools, model)

    async def embed(self, texts: list[str], model: str = "embed") -> list[list[float]]:
        self.embed_calls.append(list(texts))
        return [self._vector(t) for t in texts]

    def _vector(self, text: str) -> list[float]:
        """Хэши слов → индексы, L2-нормировка. Одинаковые слова дают близкие векторы."""
        vec = [0.0] * self.embed_dim
        for word in _WORD_RE.findall(text.lower()):
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            vec[int.from_bytes(digest[:8], "big") % self.embed_dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0:
            vec[0] = 1.0  # пустой текст: ненулевой вектор, чтобы косинус был определён
            return vec
        return [x / norm for x in vec]
