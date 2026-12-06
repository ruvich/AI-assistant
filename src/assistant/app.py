"""Сборка одного процесса ассистента и управление временем жизни его ресурсов."""

from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Protocol

import asyncpg

from assistant.config import Settings
from assistant.contracts import AgentRunner, ExecutorFactory, LongTermMemory
from assistant.core.agent import Agent
from assistant.core.skills import SkillRegistry
from assistant.llm.client import HttpLLMClient
from assistant.mcp.manager import McpManager
from assistant.observability.logging import configure_logging, get_logger
from assistant.observability.tracing import init_tracing
from assistant.runtime.approvals import PgApprovalService
from assistant.runtime.bus import InProcessEventBus
from assistant.runtime.notifier import Notifier
from assistant.runtime.queue import PgTaskQueue, Worker
from assistant.sandbox.local_executor import make_executor_factory
from assistant.scheduler.scheduler import Scheduler
from assistant.storage.db import create_pool, migrate
from assistant.storage.memory import PgLongTermMemory
from assistant.storage.sessions import PgSessionStore
from assistant.tools.calendar_caldav import CalendarCreateEventTool, CalendarListEventsTool
from assistant.tools.calendar_ics import ScheduleGetTool
from assistant.tools.fs import fs_tools
from assistant.tools.github import (
    GitHubCreateIssueTool,
    GitHubGetFileTool,
    GitHubListIssuesTool,
    GitHubListPullsTool,
)
from assistant.tools.market import MarketSearchTool
from assistant.tools.memory_tools import ForgetTool, RecallTool, RememberTool
from assistant.tools.registry import ToolRegistry
from assistant.tools.reminders import ReminderCancelTool, ReminderCreateTool, ReminderListTool
from assistant.tools.search import FetchUrlTool, WebSearchTool
from assistant.tools.shell import RunShellTool
from assistant.tools.skill_tool import LoadSkillTool

log = get_logger(__name__)


class Service(Protocol):
    async def start(self) -> None: ...
    async def stop(self) -> None: ...


@dataclass
class App:
    settings: Settings
    pool: asyncpg.Pool
    sessions: PgSessionStore
    memory: LongTermMemory | None
    llm: HttpLLMClient
    registry: ToolRegistry
    skills: SkillRegistry
    executors: ExecutorFactory
    agent: AgentRunner
    bus: InProcessEventBus
    queue: PgTaskQueue
    approvals: PgApprovalService
    notifier: Notifier
    worker: Worker
    # INT-02 и INT-05 подключают свои службы здесь.
    mcp_manager: Service | None = None
    scheduler: Service | None = None
    telegram: Service | None = None
    _resources: AsyncExitStack = field(default_factory=AsyncExitStack, repr=False)

    async def start(self) -> None:
        try:
            token = self.settings.secret("TELEGRAM_BOT_TOKEN")
        except RuntimeError:
            telegram = None
        else:
            if self.telegram is None:
                from assistant.channels.telegram_bot import TelegramBot

                bot = TelegramBot(self, token)
                self._resources.push_async_callback(bot.close)
                await bot.connect()
                self.telegram = bot
            telegram = self.telegram
        if self.settings.mcp_servers and self.mcp_manager is None:
            log.warning("mcp.unavailable", ticket="INT-02")
        for service in (self.mcp_manager, self.worker, self.scheduler, telegram):
            if service is not None:
                await service.start()
                self._resources.push_async_callback(service.stop)

    async def aclose(self) -> None:
        await self._resources.aclose()


def build_tools(app: App) -> None:
    for tool in fs_tools():
        app.registry.register(tool)
    app.registry.register(LoadSkillTool(app.skills))
    app.registry.register(RunShellTool())
    if app.memory is not None:
        app.registry.register(RememberTool(app.memory))
        app.registry.register(RecallTool(app.memory))
        app.registry.register(ForgetTool(app.memory))
    # INT: ключи (Tavily, GitHub, CalDAV, ICS) читаются при вызове — без них инструмент вернёт ошибку модели
    settings = app.settings
    for tool in (
        WebSearchTool(settings),  # INT-03
        FetchUrlTool(),
        GitHubListIssuesTool(settings),  # INT-04
        GitHubCreateIssueTool(settings),
        GitHubListPullsTool(settings),
        GitHubGetFileTool(settings),
        ReminderCreateTool(app.pool, settings),  # INT-05
        ReminderListTool(app.pool, settings),
        ReminderCancelTool(app.pool),
        CalendarListEventsTool(settings),  # INT-06
        CalendarCreateEventTool(settings),
        ScheduleGetTool(settings),  # INT-07
        MarketSearchTool(settings),  # INT-09
    ):
        app.registry.register(tool)


class _McpService:
    """McpManager останавливается методом close(), а App ждёт от служб stop()."""

    def __init__(self, manager: McpManager) -> None:
        self.manager = manager

    async def start(self) -> None:
        await self.manager.start()

    async def stop(self) -> None:
        await self.manager.close()


async def build_app(settings: Settings) -> App:
    """Подготовить зависимости. Lifespan запускает службы и закрывает App."""
    configure_logging(settings)
    init_tracing(settings)
    async with AsyncExitStack() as resources:
        pool = await create_pool(settings)
        resources.push_async_callback(pool.close)
        await migrate(pool)
        llm = await resources.enter_async_context(HttpLLMClient(settings))
        executors = make_executor_factory(settings)
        await executors.close_all()
        resources.push_async_callback(executors.close_all)
        sessions = PgSessionStore(pool)
        registry = ToolRegistry()
        skills = SkillRegistry(settings.skills_dirs)
        memory = PgLongTermMemory(pool, llm)
        agent = Agent(llm, registry, sessions, executors, settings, memory=memory, skills=skills)
        bus = InProcessEventBus()
        queue = PgTaskQueue(pool)
        approvals = PgApprovalService(pool, bus)
        worker = Worker(
            queue, agent, bus, approvals, memory=memory, approval_timeout_s=settings.agent.approval_timeout_s
        )
        app = App(
            settings=settings,
            pool=pool,
            sessions=sessions,
            memory=memory,
            llm=llm,
            registry=registry,
            skills=skills,
            executors=executors,
            agent=agent,
            bus=bus,
            queue=queue,
            approvals=approvals,
            notifier=Notifier(bus),
            worker=worker,
        )
        build_tools(app)
        if settings.mcp_servers:  # INT-02: инструменты MCP регистрируются в общем реестре при start()
            app.mcp_manager = _McpService(McpManager(settings, registry))
        app.scheduler = Scheduler(pool, app.notifier, queue, sessions, settings)  # INT-05
        app._resources = resources.pop_all()
        return app
