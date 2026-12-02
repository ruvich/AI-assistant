"""Подсчёт токенов контекста (CORE-07) по tiktoken o200k_base.

Это оценка «как видит модель»: точное число зависит от провайдера, но для решения
«пора ли сжимать историю» и для /context её достаточно.
"""

from __future__ import annotations

import json
from functools import lru_cache

import tiktoken

from assistant.contracts import Message, ToolSpec
from assistant.llm.client import to_openai_tools

ENCODING = "o200k_base"
PER_MESSAGE = 4  # служебные токены роли и разделителей на каждое сообщение


@lru_cache(maxsize=1)
def encoder() -> tiktoken.Encoding:
    """Энкодер загружается один раз (при первом вызове tiktoken скачивает словарь и кэширует его)."""
    return tiktoken.get_encoding(ENCODING)


def count_text(text: str) -> int:
    if not text:
        return 0
    return len(encoder().encode(text, disallowed_special=()))


def count_message(message: Message) -> int:
    total = PER_MESSAGE + count_text(message.content or "")
    if message.tool_calls:
        calls = [c.model_dump() for c in message.tool_calls]
        total += count_text(json.dumps(calls, ensure_ascii=False))
    return total


def count_tools(tools: list[ToolSpec] | None) -> int:
    if not tools:
        return 0
    return count_text(json.dumps(to_openai_tools(tools), ensure_ascii=False))


def count(messages: list[Message], tools: list[ToolSpec] | None = None) -> int:
    """Токены запроса: на сообщение 4 + content + json(tool_calls); плюс json описаний инструментов."""
    return sum(count_message(m) for m in messages) + count_tools(tools)
