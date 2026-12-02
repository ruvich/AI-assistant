# Ядро (CORE): что нужно доделать, чтобы всё заработало вместе

Состояние на 2026-12-02. Ядро агента готово (CORE-01…07) и проверено тестами на **заглушках** —
временных заменах модулей других треков (они лежат в `tests/fakes.py` и `src/assistant/llm/mock.py`).
Ниже — по пунктам, кто и что должен подключить или учесть в своём тикете, чтобы ядро заработало по-настоящему.

Код ядра при подключении менять не нужно: оно работает через контракты из `src/assistant/contracts.py`.

**Быстрый поиск своих пунктов:**

| Тикет | Пункты |
|---|---|
| Вся команда | 1, 2 |
| PLAT-02 | 3, 4 |
| PLAT-03 | 5 |
| PLAT-04 | 6 |
| PLAT-05 | 7 |
| PLAT-06 | 8 |
| PLAT (ВМ, CI) | 9 |
| SRV-01 | 10 |
| SRV-02 | 11 |
| SRV-03 | 12 |
| SRV-04 | 13, 14 |
| SRV-05, SRV-06 | 15 |
| SRV-07 | 16 |
| INT-02 | 17 |
| INT-05 | 18 |
| INT-08 | 19 |
| INT-10 / демо | 20 |
| CORE (после шлюза) | 21, 22 |

---

## Вся команда

### 1. Согласовать правку контракта
- **Кто:** все четверо (правило 14.1 PRD).
- **Что:** в `src/assistant/contracts.py` к классу `Executor` добавлен `@runtime_checkable`. Без этого `ToolContext` не создаётся вообще — pydantic не может проверить поле `executor`. Сигнатуры не менялись.
- **Что сделать:** просмотреть и одобрить (PR с пометкой `contract:`).

### 2. Решить про mypy
- **Кто:** все, исполняет PLAT-01.
- **Что:** раздел 14.1 требует mypy в CI, но в тикете PLAT-01 его нет и в зависимостях тоже.
- **Что сделать:** либо добавить `mypy` в dev-зависимости и шаг в `.github/workflows/ci.yml`, либо убрать из правил.

---

## PLAT

### 3. Поднять шлюз LiteLLM и выдать ключ
- **Кто:** PLAT-02.
- **Сейчас:** вместо модели — `MockLLMClient` (отвечает по заранее записанному сценарию). Настоящий клиент `HttpLLMClient` (`src/assistant/llm/client.py`) уже готов, но ему не к чему подключаться.
- **Что сделать:**
  - создать `infra/litellm/config.yaml` с алиасами `main`, `cheap`, `main-fallback`, `embed` (без него контейнер litellm из `docker-compose.yml` не стартует);
  - создать ключ приложения (`scripts/create_keys.py`) и вписать его в `.env` как `ASSISTANT_LLM_KEY`.
- **Как проверить:** `uv run python -m assistant.llm.client "Привет"` печатает ответ модели и расход токенов.

### 4. Расширить проверку «запрещённых библиотек» в CI
- **Кто:** PLAT-02.
- **Сейчас:** по тикету CI ищет только `import openai`, `import anthropic` и адреса их API.
- **Что сделать:** добавить проверку `uv.lock` на весь список из раздела 1.4: `langchain`, `llama-index`, `autogen`, `crewai`, `semantic-kernel`, `openai-agents`, `smolagents`, `pydantic-ai`, `openai`, `anthropic`.

### 5. Песочница вместо заглушки
- **Кто:** PLAT-03.
- **Сейчас:** `FakeExecutorFactory` из `tests/fakes.py` — только записывает команды, ничего не выполняет.
- **Заменить на:** `DockerExecutorFactory` (`src/assistant/sandbox/docker_executor.py`).
- **Важно:**
  - объект исполнителя обязан иметь `kind`, `shells`, `exec(...)`, `close()` — ровно как в контракте `Executor`, иначе ядро его не примет;
  - монтировать `skills/` в контейнер как `/skills` **только на чтение**: инструмент `load_skill` сообщает модели, что файлы навыка лежат в `/skills/<имя>/`.

### 6. Инструмент run_shell
- **Кто:** PLAT-04.
- **Что сделать:** зарегистрировать `RunShellTool` в `build_tools` (см. пункт 13).
- **Важно:**
  - у `run_shell` должно быть `destructive=False`: подтверждение по политике (allow / ask / deny) инструмент спрашивает сам через `ctx.approve(...)`. Если поставить `True`, ядро будет спрашивать подтверждение на **каждую** команду, даже `ls`;
  - `LocalExecutor` должен иметь тот же набор методов, что и в пункте 5.

### 7. Логи
- **Кто:** PLAT-05.
- **Сейчас:** `src/assistant/observability/logging.py` — пустая заглушка.
- **Что сделать:** реализовать, **не меняя** сигнатуры `get_logger(name)` и `configure_logging(settings)`.
- **Учесть:** ядро уже пишет события `memory.recall_failed`, `context.compacted`, `skill.invalid`, `skill.duplicate` — добавить их в список единых имён событий.

### 8. Трейсы
- **Кто:** PLAT-06.
- **Сейчас:** `src/assistant/observability/tracing.py` — пустая заглушка.
- **Важно:**
  - `span(...)` должен **отдавать объект** с методами `set_attribute(ключ, значение)` и `set_attributes(словарь)`: ядро дописывает число токенов и результат в уже открытый спан (`async with span(...) as sp: sp.set_attribute(...)`). Если отдавать `None`, ядро упадёт;
  - должна быть функция `init_tracing(settings)` — её вызовет SRV-04 при старте;
  - ядро уже открывает спаны `agent.task`, `agent.step`, `tool.run`, `llm.chat`, `llm.embed`.

### 9. Словарь токенизатора на ВМ
- **Кто:** PLAT (настройка ВМ).
- **Что:** библиотека `tiktoken` при первом подсчёте токенов скачивает из интернета словарь `o200k_base` (несколько МБ).
- **Что сделать:** если на ВМ нет интернета — скачать словарь заранее и указать папку в переменной `TIKTOKEN_CACHE_DIR`. В CI на GitHub интернет есть, там ничего делать не нужно.

---

## SRV

### 10. Часовой пояс в таблице jobs
- **Кто:** SRV-01.
- **Что:** в PRD у колонки `jobs.timezone` стоит `DEFAULT 'Asia/Tomsk'`, а владелец в Амстердаме: в `config.yaml` указано `owner.timezone: Europe/Amsterdam`.
- **Что сделать:** при создании задания записывать `settings.owner.timezone` (или поменять DEFAULT). Иначе «напомни в 9 утра» сработает на 6 часов раньше.

### 11. Хранилище сессий
- **Кто:** SRV-02.
- **Сейчас:** `InMemorySessionStore` из `tests/fakes.py` (история в памяти, пропадает при перезапуске).
- **Заменить на:** `PgSessionStore(pool)` (`src/assistant/storage/sessions.py`).
- **Важно — вести себя точно как заглушка**, на этом держится сжатие истории:
  - сохранять только сообщения с `kind` `normal` и `summary`, остальные пропускать;
  - `load_history` — неархивные сообщения, **конспект (summary) всегда первым**, дальше по порядку;
  - `compact(session_id, summary, keep_from_index)` — пометить архивными первые `keep_from_index` сообщений из `load_history` (включая старый конспект) и добавить новый конспект;
  - название сессии — первые 60 символов первого сообщения владельца.
- **Как проверить:** прогнать на Pg те же сценарии, что в `tests/core/test_contracts.py` (тесты `test_session_store_*`) и `tests/core/test_compaction.py`.

### 12. Воркер вызывает настоящий агент
- **Кто:** SRV-03.
- **Сейчас:** `FakeRunner` из `tests/fakes.py` (отвечает «Эхо: …»).
- **Заменить на:** `Agent(...)` из `src/assistant/core/agent.py`.
- **⚠️ Разница в событиях:** `FakeRunner` **сам** отправляет `task_started`, а настоящий `Agent` — **нет** (по PRD 5.3 это делает воркер). Воркер должен отправлять `task_started` сам; проверить, что с `Agent` оно приходит ровно один раз.
- **Как вызывать:**
  ```python
  async def approve(summary: str, details: dict) -> bool:
      return await approvals.request(task.user_id, task.id, summary, details,
                                     timeout_s=settings.agent.approval_timeout_s)

  result = await agent.run_task(task, emit=bus.publish, approve=approve, cancel=cancel_event)
  ```
- **Не делать за агента:** сообщение владельца агент **сам** сохраняет в историю — воркер и каналы не должны сохранять его повторно.
- **Как ставить статус задачи:**

  | Что вернул `run_task` | Статус | Событие |
  |---|---|---|
  | `FinalResult` (в т.ч. «Остановлено: достигнут лимит шагов») | `done` | `final` уже отправил агент |
  | исключение `TaskCancelled` | `cancelled` | — |
  | исключение `LLMError` | `failed` | `error` с понятным текстом (бюджет / шлюз недоступен) |
  | любое другое исключение | `failed` | `error` «Внутренняя ошибка, см. лог» |

### 13. Собрать приложение (app.py)
- **Кто:** SRV-04.
- **Что сделать:** в `src/assistant/app.py` создать настоящие объекты вместо заглушек и зарегистрировать инструменты:
  ```python
  from assistant.core.agent import Agent
  from assistant.core.skills import SkillRegistry
  from assistant.llm.client import HttpLLMClient
  from assistant.tools.fs import fs_tools
  from assistant.tools.registry import ToolRegistry
  from assistant.tools.skill_tool import LoadSkillTool

  llm = HttpLLMClient(settings)                     # пункт 3
  skills = SkillRegistry(settings.skills_dirs)
  registry = ToolRegistry()

  def build_tools(app) -> None:
      for tool in fs_tools():                       # файлы (CORE-04)
          registry.register(tool)
      registry.register(LoadSkillTool(skills))      # навыки (CORE-06)
      # каждый владелец добавляет свою строку: run_shell (PLAT-04), remember/recall/forget (SRV-07),
      # web_search (INT-03), github_* (INT-04), reminder_* (INT-05), calendar_* (INT-06), schedule_get (INT-07)

  agent = Agent(llm, registry, sessions, executors, settings, memory=memory, skills=skills)
  ```
- **При остановке сервера:** `await llm.aclose()`.

### 14. Эндпоинты /context и /compact
- **Кто:** SRV-04.
- **Что сделать:**

  | Эндпоинт | Что вызвать | Ошибки |
  |---|---|---|
  | `GET /api/v1/sessions/{id}/context` | `await agent.context_breakdown(id)` | `KeyError` → 404 |
  | `POST /api/v1/sessions/{id}/compact` | `await agent.compact(id)` → `{"before", "after"}` | `KeyError` → 404 |

- **Важно:** проверку «в сессии сейчас идёт задача → 409» для `/compact` делает **API**, ядро её не делает.

### 15. Команды в CLI и Telegram
- **Кто:** SRV-05 (CLI), SRV-06 (Telegram).
- **Что учесть:**
  - свои команды (`/new`, `/resume`, `/sessions`, `/context`, `/compact`, `/stop`, `/memory`, `/reminders`, `/help`, `/exit`) канал обрабатывает **сам** и в задачу не отправляет;
  - **все остальные** строки на `/` отправлять в задачу как есть: `/hello привет` — это ручной вызов навыка, его разберёт ядро;
  - показывать событие `notification` с `source="system"`: так ядро сообщает «Контекст сжат: было N, стало M токенов».

### 16. Долговременная память
- **Кто:** SRV-07.
- **Сейчас:** агент создаётся с `memory=None` — блок «Факты о владельце» в контексте пуст.
- **Что сделать:** передать `PgLongTermMemory(pool, llm)` в `Agent(..., memory=memory)` (пункт 13).
- **Учесть:** ядро вызывает `memory.recall(user_id, текст_задачи, k=5)` один раз перед первым шагом. Если `recall` упал, задача продолжается без фактов (в логе — `memory.recall_failed`).

---

## INT

### 17. MCP-инструменты в общий реестр
- **Кто:** INT-02.
- **Что учесть:** `McpManager` регистрирует инструменты в **тот же** `ToolRegistry`, что и ядро (пункт 13). Имена должны подходить под `^[a-z][a-z0-9_]{1,63}$` (иначе `register` бросит `ValueError`), дубликаты запрещены. Инструменты с `destructive=True` ядро само отправит на подтверждение владельцу.

### 18. Часовой пояс в напоминаниях
- **Кто:** INT-05.
- **Что:** брать часовой пояс из `settings.owner.timezone` (сейчас `Europe/Amsterdam`), а не `Asia/Tomsk` из примеров PRD. Касается описания инструмента `reminder_create`, ответа «Напоминание … на … (часовой пояс)» и расчёта cron.

### 19. Файлы навыков SKILL.md
- **Кто:** INT-08.
- **Что учесть:**
  - имя папки = поле `name` (например, `skills/github/SKILL.md` → `name: github`), только `a-z`, `0-9`, `-`;
  - **если в `description` есть двоеточие с пробелом — брать текст в кавычки**, иначе YAML не разберётся и навык молча пропадёт (будет только warning в логе). Образец: `skills/hello/SKILL.md`;
  - перезапуск сервера после правки навыков не нужен — они перечитываются сами.
- **Как проверить:** `uv run python -c "from assistant.core.skills import SkillRegistry; r = SkillRegistry(['skills']); print(r.names(), r.errors)"` — в `errors` должно быть пусто.

### 20. Рабочая папка для демо
- **Кто:** не назначено в PRD — предлагается INT-10 (e2e-сценарии).
- **Что:** сценарий Я1 (таблица 12.1) требует проект `demo/` с `demo/AGENTS.md` в рабочей папке ассистента `data/workspaces/owner/`. Папка `data/` не попадает в git, поэтому на стенде её не будет.
- **Что сделать:** хранить заготовку в репозитории (например, `demo-workspace/`: главный `AGENTS.md` + `demo/` с README, `AGENTS.md` и парой тестов) и копировать в `data/workspaces/owner/` перед демо и перед `scripts/e2e.py`.

---

## CORE (после появления шлюза)

### 21. Живые проверки ядра
- **Кто:** владелец CORE, после пункта 3.
- **Что проверить:**

  | Тикет | Сценарий | Ожидание |
  |---|---|---|
  | CORE-02 | `uv run python -m assistant.llm.client "Привет"` | ответ модели; запрос виден в LiteLLM UI |
  | CORE-03 | «создай файл a.txt с текстом 1 и прочитай его» | файл в `data/workspaces/owner` |
  | CORE-05 | в `data/workspaces/owner/AGENTS.md` правило «Отвечай, начиная со слова Принято» | ответ начинается с «Принято» |
  | CORE-06 | «поприветствуй меня по-пиратски» | модель сама вызывает `load_skill("hello")` |
  | CORE-07 | 15–20 длинных шагов (нужны ещё пункты 13 и 15) | в CLI уведомление о сжатии; `/context` показывает снижение |

### 22. Регрессия длинных сессий
- **Кто:** владелец CORE, День 6 (после ворот Г2).
- **Что:** 2–3 живые сессии по 30+ шагов на стенде; проверить, что сжатие срабатывает, история не ломается, просьба владельца не теряется. Найденные баги — в issues.
- **Примечание:** сабагенты (`delegate_task`, остальная часть CORE-08) — бонус «вау», делать не планируется. Убрать «сабагент» из шага 9 сценария демо (12.2).

---

## Справка: чем ядро отличается от PRD
- **Сжатие одной длинной задачи:** если в истории нет подходящего сообщения владельца для границы, граница ставится перед ответом ассистента, а текст текущей просьбы дописывается к конспекту — иначе задача из 30 шагов не сжималась бы вообще.
- **Время** — в блоке «Сейчас: …» перед сообщением владельца, а не в системном промпте: так провайдер может кэшировать неизменное начало запроса.
- **`ContextBuilder.build(..., pinned_skill=...)`** — дополнительный необязательный параметр для ручного вызова навыка.
- **Новая зависимость `pathspec`** — разбор `.gitignore` в `list_tree` (указана в тикете CORE-04).
- **`data/try_agent.py`** — локальное демо цикла агента с поддельной моделью; в git не попадает.
