# AGENTS.md — инструкции для ИИ-агентов команды

## Назначение проекта

Персональный ИИ-ассистент одного владельца (лабораторная работа 1). Самописное ядро агента с нативным
tool calling поверх HTTP и harness вокруг него: LLM-шлюз LiteLLM, краткосрочная и долговременная память
(PostgreSQL 16 + pgvector), Docker-песочница для shell и кода, наблюдаемость (structlog + OpenTelemetry →
Arize Phoenix), два интерфейса — CLI и Telegram — с общей очередью задач и общей памятью. Один процесс
`assistant serve` (API, воркер, планировщик, Telegram-бот, MCP-менеджер) и тонкий клиент `assistant chat`.
Источник правды — `docs/PRD.docx` (разделы 2–5: архитектура, схема данных, контракты, API).

## Команды

```bash
uv sync                  # установить зависимости
uv run pytest            # тесты
uv run ruff check .      # линтер
uv run ruff format .     # форматирование
```

## Жёсткие ограничения

- **`src/assistant/contracts.py` не менять без ревью.** Контракты (разделы 4–5 PRD) меняются только отдельным
  PR с пометкой `contract:` и согласием всех четверых; до слияния такого PR код под новый контракт не пишется.
  `contracts.py` и `config.py` после Дня 1 меняются только добавлением полей.
- Никаких агентских фреймворков (LangChain, LlamaIndex, AutoGen, CrewAI, Semantic Kernel, OpenAI Agents SDK,
  smolagents, pydantic-ai) и SDK провайдеров (`openai`, `anthropic`). Цикл агента, tool calling и MCP-клиент —
  свои, поверх httpx.
- Все вызовы моделей (включая эмбеддинги и сжатие контекста) — только через LiteLLM Proxy (`LLMClient`).
- Не добавлять зависимости, кроме перечисленных в разделе «Технологии» тикета.
- Создавать и менять только файлы из «Ключевых файлов» своего тикета. Если без изменения чужого файла
  не обойтись — остановиться и описать, что и зачем нужно изменить.
- Секреты — только в `.env` (в git только `.env.example`); не попадают в песочницу, промпт, логи и трейсы.
- Название проекта (`app.name` в `config.yaml`) — на видном месте в каждом интерфейсе.
- Ничего «на вырост»: только то, что нужно для критериев.

## Структура репозитория

Каждый файл принадлежит одному тикету; в чужие файлы — только через PR с ревью владельца трека.

```
assistant/
├── pyproject.toml                  # PLAT-01  uv-проект; [project.scripts] assistant = "assistant.cli_entry:main"
├── .env.example                    # PLAT-01  все переменные окружения без значений
├── config.yaml                     # PLAT-01  конфиг (раздел 4.4)
├── docker-compose.yml              # PLAT-01  postgres, litellm, phoenix
├── AGENTS.md                       # CORE-01  инструкции для ИИ-агентов команды
├── README.md                       # все      запуск за 5 команд
├── .github/workflows/ci.yml        # PLAT-01  ruff + pytest + gitleaks
├── infra/
│   ├── litellm/config.yaml         # PLAT-02  модели main / cheap / embed, fallback, учёт в БД
│   ├── postgres/init.sql           # PLAT-01  CREATE DATABASE litellm; CREATE DATABASE assistant
│   └── sandbox/Dockerfile          # PLAT-03  bash + pwsh + python3 + git, пользователь sandbox
├── scripts/
│   ├── create_keys.py              # PLAT-02  виртуальный ключ LiteLLM с бюджетом
│   ├── mcp_test_server.py          # INT-01   тестовый MCP-сервер (stdio и HTTP)
│   ├── tool_choice_bench.py        # INT-08   бенчмарк выбора инструментов
│   └── e2e.py                      # INT-10   прогон сценариев демо через HTTP API
├── skills/                         # CORE-06 (hello), INT-08 (остальные)
│   ├── hello/SKILL.md
│   ├── web-research/SKILL.md
│   ├── reminders/SKILL.md
│   ├── calendar/SKILL.md
│   ├── study-schedule/SKILL.md
│   ├── github/SKILL.md
│   └── shopping/SKILL.md
├── data/                           # .gitignore: workspaces/, logs/
├── src/assistant/
│   ├── contracts.py                # CORE-01  все общие типы и интерфейсы (раздел 4.1)
│   ├── config.py                   # CORE-01  Settings: config.yaml + .env
│   ├── cli_entry.py                # SRV-04   команды serve / chat / migrate
│   ├── app.py                      # SRV-04   composition root: создаёт и связывает модули
│   ├── llm/client.py               # CORE-02  HttpLLMClient
│   ├── llm/mock.py                 # CORE-01  MockLLMClient
│   ├── core/agent.py               # CORE-03  цикл агента
│   ├── core/context.py             # CORE-03, CORE-05  ContextBuilder
│   ├── core/prompts.py             # CORE-05  системный промпт
│   ├── core/agents_md.py           # CORE-05  иерархия AGENTS.md
│   ├── core/skills.py              # CORE-06  SkillRegistry
│   ├── core/tokens.py              # CORE-07  подсчёт токенов
│   ├── core/compaction.py          # CORE-07  сжатие истории
│   ├── tools/registry.py           # CORE-01  ToolRegistry + валидация
│   ├── tools/fs.py                 # CORE-04  read_file, list_tree, edit_file, write_file
│   ├── tools/skill_tool.py         # CORE-06  load_skill
│   ├── tools/delegate.py           # CORE-08  delegate_task (сабагент)
│   ├── tools/shell.py              # PLAT-04  run_shell
│   ├── tools/memory_tools.py       # SRV-07   remember, recall, forget
│   ├── tools/search.py             # INT-03   web_search, fetch_url
│   ├── tools/github.py             # INT-04   github_*
│   ├── tools/reminders.py          # INT-05   reminder_create / list / cancel
│   ├── tools/calendar_caldav.py    # INT-06   calendar_list_events, calendar_create_event
│   ├── tools/calendar_ics.py       # INT-07   schedule_get
│   ├── tools/market.py             # INT-09   market_search
│   ├── sandbox/docker_executor.py  # PLAT-03  DockerExecutor + DockerExecutorFactory
│   ├── sandbox/local_executor.py   # PLAT-04  LocalExecutor (pwsh на Windows, zsh на macOS)
│   ├── sandbox/policy.py           # PLAT-04  allow / ask / deny для команд
│   ├── observability/logging.py    # PLAT-01 (заглушка), PLAT-05
│   ├── observability/tracing.py    # PLAT-01 (заглушка), PLAT-06
│   ├── storage/db.py               # SRV-01   пул asyncpg, миграции
│   ├── storage/migrations/001_init.sql  # SRV-01
│   ├── storage/sessions.py         # SRV-02   PgSessionStore
│   ├── storage/memory.py           # SRV-07   PgLongTermMemory
│   ├── runtime/bus.py              # SRV-03   EventBus
│   ├── runtime/queue.py            # SRV-03   PgTaskQueue + Worker
│   ├── runtime/approvals.py        # SRV-03   ApprovalService
│   ├── runtime/notifier.py         # SRV-03   Notifier
│   ├── server/api.py               # SRV-04   FastAPI + SSE
│   ├── channels/cli.py             # SRV-05
│   ├── channels/telegram_bot.py    # SRV-06
│   ├── mcp/jsonrpc.py              # INT-01
│   ├── mcp/stdio_transport.py      # INT-01
│   ├── mcp/client.py               # INT-01   McpClient
│   ├── mcp/http_transport.py       # INT-02   Streamable HTTP
│   ├── mcp/manager.py              # INT-02   McpManager → Tool
│   └── scheduler/scheduler.py      # INT-05   цикл по таблице jobs
└── tests/                          # подкаталог на модуль; tests/fakes.py — CORE-01, tests/conftest.py — SRV-01
```

## Тестирование без сети и БД

`tests/fakes.py` и `assistant.llm.mock` дают заглушки по контрактам: `MockLLMClient` (+ хелпер `tool_call`),
`InMemorySessionStore`, `FakeRunner`, `FakeExecutor`, `FakeExecutorFactory`, `EchoTool`,
`approve_yes` / `approve_no`, `collect_events()`. Пока настоящий модуль не готов, работайте на них.

## Правила работы команды (раздел 14 PRD)

- Ветки: одна ветка на тикет, имя `TICKET-ID-кратко` (например `CORE-03-agent-loop`); слияние в `main`
  только через PR.
- Ревью: каждый PR смотрит один человек из другого трека; ревьюер проверяет пункт «Проверка» тикета, а не стиль.
- Зелёный CI (ruff, mypy, pytest, gitleaks) — обязательное условие слияния.
- Заглушки не удаляются, пока настоящая реализация не прошла тесты на том же контракте; после замены
  заглушка остаётся в `tests/fakes/`.
- Тикет готов, когда выполнены все Acceptance Criteria, команды из «Проверки» проходят, PR слит, статус
  в сводной таблице обновлён.

## Порядок работы над тикетом

1. Перечисли Acceptance Criteria и как каждый будет проверен.
2. Напиши тесты из раздела «Проверка».
3. Напиши реализацию.
4. Запусти: `uv run ruff check . && uv run pytest -q`.
5. Покажи итог: изменённые файлы и вывод тестов.

Если агент предлагает изменить контракт — это вопрос на синхронизацию команды, а не правка в PR.
