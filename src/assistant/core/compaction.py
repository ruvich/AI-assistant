"""Сжатие истории сессии (compaction, CORE-07).

Старая часть истории заменяется конспектом от дешёвой модели; последние сообщения остаются как есть.
Граница сжатия никогда не разрывает пару «assistant с tool_calls → его tool-ответы»: иначе следующий
запрос к модели будет отклонён.
"""

from __future__ import annotations

from assistant.contracts import LLMClient, Message, SessionStore

SUMMARY_PREFIX = "[Конспект предыдущей части диалога]\n"
SUMMARY_PROMPT = (
    "Сожми диалог в конспект до 500 слов. Сохрани: цели владельца, принятые решения, созданные и "
    "изменённые файлы с путями, команды и их итог, незавершённые задачи, факты о владельце. Не выдумывай."
)
TRANSCRIPT_ITEM_LIMIT = 2000  # символов на сообщение в тексте для суммаризации


def find_cut(history: list[Message], keep_last: int) -> int:
    """Индекс, с которого история сохраняется; всё до него сжимается. 0 — сжимать нечего.

    По правилу тикета граница сдвигается назад до сообщения role=user. Если такой границы нет
    (одна длинная задача: единственный user в начале), допускается граница перед ответом assistant —
    она тоже не разрывает пары tool_calls / tool.
    """
    first = 1 if history and history[0].kind == "summary" else 0  # прошлую summary саму по себе не сжимаем
    start = min(len(history) - max(keep_last, 0), len(history) - 1)
    if start <= first:
        return 0
    for cut in range(start, first, -1):
        if history[cut].role == "user":
            return cut
    for cut in range(start, first, -1):
        if history[cut].role == "assistant":
            return cut
    return 0


def _clip(text: str, limit: int = TRANSCRIPT_ITEM_LIMIT) -> str:
    return text if len(text) <= limit else text[:limit] + f" […ещё {len(text) - limit} символов]"


def render_transcript(messages: list[Message]) -> str:
    """История в виде текста для модели-суммаризатора."""
    lines: list[str] = []
    for m in messages:
        if m.kind == "summary":
            lines.append(f"Предыдущий конспект:\n{m.content or ''}")
        elif m.role == "user":
            lines.append(f"Владелец: {_clip(m.content or '')}")
        elif m.role == "assistant":
            if m.content:
                lines.append(f"Ассистент: {_clip(m.content)}")
            for call in m.tool_calls:
                lines.append(f"Ассистент вызвал {call.name}({_clip(str(call.arguments), 500)})")
        elif m.role == "tool":
            lines.append(f"Результат {m.name or 'инструмента'}: {_clip(m.content or '')}")
    return "\n\n".join(lines)


async def compact_history(
    sessions: SessionStore,
    llm: LLMClient,
    session_id: str,
    keep_last: int,
    current_request: str | None = None,
) -> bool:
    """Сжимает историю сессии. True — сжатие выполнено, False — сжимать нечего.

    current_request — текст задачи, которая выполняется прямо сейчас: если её сообщение уходит
    в конспект, текст дописывается к нему дословно, чтобы модель не потеряла саму просьбу.
    """
    history = await sessions.load_history(session_id)
    cut = find_cut(history, keep_last)
    if cut <= 0:
        return False

    old = history[:cut]
    done = await llm.complete(
        [
            Message(role="system", content=SUMMARY_PROMPT),
            Message(role="user", content=render_transcript(old)),
        ],
        model="cheap",
        trace_meta={"session_id": session_id, "purpose": "compaction"},
    )
    text = (done.message.content or "").strip() or "(конспект пуст)"
    tail_has_request = any(m.role == "user" and m.kind == "normal" for m in history[cut:])
    if current_request and not tail_has_request:
        text += f"\n\nТекущий запрос владельца (выполняется сейчас): {current_request}"
    summary = Message(role="user", kind="summary", content=SUMMARY_PREFIX + text)
    await sessions.compact(session_id, summary, cut)
    return True
