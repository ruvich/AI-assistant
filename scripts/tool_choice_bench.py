from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any

import httpx

from assistant.config import get_settings
from assistant.contracts import AgentEvent, Task, TaskCancelled
from assistant.core.agent import Agent
from assistant.core.skills import SkillRegistry
from assistant.llm.client import HttpLLMClient
from assistant.tools.calendar_caldav import CalendarCreateEventTool, CalendarListEventsTool
from assistant.tools.calendar_ics import ScheduleGetTool
from assistant.tools.fs import EditFileTool, ListTreeTool, ReadFileTool, WriteFileTool
from assistant.tools.github import (
    GitHubCreateIssueTool,
    GitHubGetFileTool,
    GitHubListIssuesTool,
    GitHubListPullsTool,
)
from assistant.tools.market import MarketSearchTool
from assistant.tools.registry import ToolRegistry
from assistant.tools.reminders import ReminderCancelTool, ReminderCreateTool, ReminderListTool
from assistant.tools.search import FetchUrlTool, WebSearchTool
from assistant.tools.skill_tool import LoadSkillTool
from tests.fakes import FakeExecutorFactory, InMemorySessionStore

BENCH_CASES: list[tuple[str, str | None]] = [
    # web-research
    ("Найди в интернете, когда вышел Python 3.13", "web_search"),
    ("Поищи актуальную погоду в Томске на завтра", "web_search"),
    ("Прочитай содержимое страницы https://example.com", "fetch_url"),
    # reminders
    ("Напомни через 30 минут выключить духовку", "reminder_create"),
    ("Какие у меня сейчас стоят напоминания?", "reminder_list"),
    ("Отмени напоминание j_1234567890ab", "reminder_cancel"),
    # calendar
    ("Что у меня запланировано в личном календаре на завтра?", "calendar_list_events"),
    ("Запиши встречу с куратором в пятницу в 15:00", "calendar_create_event"),
    ("Посмотри мои события в календаре на следующую неделю", "calendar_list_events"),
    # study-schedule
    ("Какие пары завтра по расписанию?", "schedule_get"),
    ("Покажи расписание занятий на эту неделю", "schedule_get"),
    ("Во сколько первая пара в четверг?", "schedule_get"),
    # github
    ("Покажи открытые issue в репозитории", "github_list_issues"),
    ("Создай новое issue с названием Исправить баг", "github_create_issue"),
    ("Какие сейчас открыты pull request в репо?", "github_list_pulls"),
    # shopping
    ("Найди наушники Sony WH-1000XM5 и сравни цены", "market_search"),
    ("Где дешевле купить клавиатуру Keychron K2?", "market_search"),
    # без инструментов
    ("Привет! Как дела?", None),
    ("Объясни простыми словами, что такое бинарный поиск", None),
    ("Напиши стихотворение про кота из четырёх строк", None),
]


class _NoopPool:
    pass


async def _run_direct_case(query: str) -> str | None:
    settings = get_settings()
    llm = HttpLLMClient(settings)
    sessions = InMemorySessionStore()
    executors = FakeExecutorFactory()
    skills = SkillRegistry(settings.skills_dirs)

    registry = ToolRegistry()
    pool = _NoopPool()
    for tool in (
        ReadFileTool(),
        ListTreeTool(),
        EditFileTool(),
        WriteFileTool(),
        LoadSkillTool(skills),
        WebSearchTool(settings),
        FetchUrlTool(),
        GitHubListIssuesTool(settings),
        GitHubCreateIssueTool(settings),
        GitHubListPullsTool(settings),
        GitHubGetFileTool(settings),
        ReminderCreateTool(pool, settings),
        ReminderListTool(pool, settings),
        ReminderCancelTool(pool),
        CalendarListEventsTool(settings),
        CalendarCreateEventTool(settings),
        ScheduleGetTool(settings),
        MarketSearchTool(settings),
    ):
        registry.register(tool)

    agent = Agent(
        llm=llm,
        registry=registry,
        sessions=sessions,
        executors=executors,
        settings=settings,
        skills=skills,
    )

    first_tool: str | None = None
    cancel = asyncio.Event()

    async def emit(event: AgentEvent) -> None:
        nonlocal first_tool
        if event.type == "tool_started" and first_tool is None:
            name = str(event.data.get("name", ""))
            if name != "load_skill":
                first_tool = name
                cancel.set()

    async def approve_no(_summary: str, _details: dict[str, Any]) -> bool:
        return False

    sid = await sessions.create(user_id=settings.owner.user_id, channel="api")
    task = Task(id="t_bench", user_id=settings.owner.user_id, session_id=sid, channel="api", text=query)
    try:
        await agent.run_task(task, emit=emit, approve=approve_no, cancel=cancel)
    except TaskCancelled:
        pass
    return first_tool


async def _run_api_case(client: httpx.AsyncClient, query: str) -> str | None:
    s_resp = await client.post("/api/v1/sessions", json={"channel": "api", "title": "bench"})
    s_resp.raise_for_status()
    session_id = s_resp.json()["id"]

    t_resp = await client.post(
        "/api/v1/tasks",
        json={"session_id": session_id, "text": query, "channel": "api"},
    )
    t_resp.raise_for_status()
    task_id = t_resp.json()["task_id"]

    first_tool: str | None = None
    async with client.stream("GET", "/api/v1/events", timeout=60.0) as stream:
        async for line in stream.aiter_lines():
            if not line.startswith("data:"):
                continue
            import json

            ev = json.loads(line[5:].strip())
            if ev.get("task_id") != task_id:
                continue
            ev_type = ev.get("type")
            data = ev.get("data") or {}
            if ev_type == "tool_started" and first_tool is None:
                name = str(data.get("name", ""))
                if name != "load_skill":
                    first_tool = name
            elif ev_type == "approval_request":
                req_id = data.get("request_id")
                await client.post(f"/api/v1/approvals/{req_id}", json={"allowed": False})
            elif ev_type in ("final", "error"):
                break
    return first_tool


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", action="store_true", help="Прогон через HTTP API запущенного сервера")
    args = parser.parse_args()

    settings = get_settings()
    passed = 0
    misses: list[str] = []

    if args.api:
        base_url = f"http://{settings.server.host}:{settings.server.port}"
        token = settings.secret("ASSISTANT_API_TOKEN")
        async with httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {token}"},
        ) as client:
            for query, expected in BENCH_CASES:
                actual = await _run_api_case(client, query)
                if actual == expected:
                    passed += 1
                    print(f"[OK]   {query!r} -> {actual}")
                else:
                    misses.append(f"- {query!r}: ожидалось {expected}, получено {actual}")
                    print(f"[MISS] {query!r} -> получено {actual}, ожидалось {expected}")
    else:
        for query, expected in BENCH_CASES:
            actual = await _run_direct_case(query)
            if actual == expected:
                passed += 1
                print(f"[OK]   {query!r} -> {actual}")
            else:
                misses.append(f"- {query!r}: ожидалось {expected}, получено {actual}")
                print(f"[MISS] {query!r} -> получено {actual}, ожидалось {expected}")

    total = len(BENCH_CASES)
    accuracy = (passed / total) * 100
    print(f"\nИтого: {passed}/{total} ({accuracy:.1f}%)")
    if misses:
        print("Промахи:")
        print("\n".join(misses))

    return 0 if accuracy >= 85.0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
