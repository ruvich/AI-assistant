# Ассистент — персональный ИИ-ассистент

Самописное ядро агента с нативным tool calling и harness вокруг него: LLM-шлюз LiteLLM, память
(PostgreSQL 16 + pgvector), Docker-песочница, наблюдаемость (Arize Phoenix), интерфейсы CLI и Telegram.
Требования и архитектура — в [docs/PRD.docx](docs/PRD.docx), правила для ИИ-помощников — в [AGENTS.md](AGENTS.md).

## Требования

- Linux-ВМ для основного стенда. Шлюз можно проверить локально на Windows с Docker Desktop и Ollama.
- Docker с Compose v2
- [uv](https://docs.astral.sh/uv/) — Python 3.12 он установит сам

## Запуск за 5 команд

```bash
cp .env.example .env          # 1. заполнить: LITELLM_MASTER_KEY, POSTGRES_PASSWORD и адреса БД
docker compose up -d          # 2. Postgres, LiteLLM (127.0.0.1:4000), Phoenix (127.0.0.1:6006)
uv sync                       # 3. зависимости проекта
uv run assistant migrate      # 4. схема БД (появится в SRV-01)
uv run assistant serve        # 5. сервер; в другом терминале — uv run assistant chat
```

Проверка инфраструктуры:

```bash
docker compose ps                     # все три сервиса — healthy (до 2 минут после старта)
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:6006   # 200 — Phoenix
```

## Два уровня памяти

**История диалога** хранится в PostgreSQL отдельно для каждой сессии. CLI и Telegram
видят одну историю. Команда `/resume` продолжает последний диалог, а `/resume ID` открывает
конкретный. При сжатии старые сообщения остаются в архиве. В контекст попадают сводка
и последние неархивные сообщения.

**Долговременная память** хранит факты владельца между сессиями. Например, скажите
«Запомни, я пью кофе без сахара», начните новый диалог через `/new` и спросите
«Какой кофе мне сделать?». Перед ответом ассистент ищет подходящие факты по смыслу
и по словам с учётом русской морфологии. Факты с косинусной близостью выше 0,92
обновляются на месте.

Модель может вызвать `remember` для записи и `recall` для поиска. После успешной задачи
воркер также анализирует в фоне последние 20 активных сообщений и сохраняет до пяти фактов.
Для этого нужны модели `cheap` и `embed` в LiteLLM. Автоматически извлечённые факты
могут появиться с небольшой задержкой. Не отправляйте в диалог пароли и ключи.

В CLI команда `/memory` показывает последние 20 фактов, а `/memory кофе` ищет по запросу.
Чтобы удалить факт, попросите ассистента забыть его и подтвердите вызов `forget`.
Удаление факта сохраняет исходную переписку. Если в ней осталось это сведение,
оно может снова попасть в память при следующем извлечении.

## Telegram

Бот запускается внутри `uv run assistant serve` и получает обновления через long polling.
Без `TELEGRAM_BOT_TOKEN` сервер работает только с локальными клиентами.

1. Откройте [@BotFather](https://t.me/BotFather). Для нового бота выполните `/newbot`.
   В отображаемое имя включите значение `app.name` из `config.yaml` (по умолчанию «Ассистент»).
   Имя существующего бота можно изменить через `/setname`.
2. Запишите выданный токен в `TELEGRAM_BOT_TOKEN` в локальном `.env`.
   В `TELEGRAM_OWNER_ID` укажите числовой Telegram ID владельца. Его можно найти в экспорте
   данных своего аккаунта Telegram Desktop в формате JSON, в поле `personal_information.user_id`.
   Не публикуйте токен и не передавайте его в сообщениях.
3. Перезапустите сервер и отправьте боту `/start` в личном чате. Для одного токена запускайте
   один экземпляр сервера. Бот покажет название проекта и команды.

Команда `/new` создаёт диалог, `/sessions` показывает пять последних, `/resume [id]` продолжает
выбранный диалог. Без ID открывается последний диалог любого канала. Используйте `/context` для
просмотра контекста и `/stop` для отмены задачи. Для перехода из Telegram в терминал выполните
`uv run assistant chat --resume`. Подтверждение можно дать в любом канале, учитывается первое решение.

## Шлюз LiteLLM с Ollama на Windows

Откройте Ollama и Docker Desktop на одном компьютере. Контейнер LiteLLM обращается к Ollama через
`host.docker.internal:11434`. Модели выполняются локально и не требуют ключа внешнего провайдера.

Если нужно выбрать другой диск, настройте `OLLAMA_MODELS` в переменных пользователя и полностью
перезапустите Ollama перед загрузкой.

```powershell
ollama pull qwen3:4b
ollama pull qwen3:0.6b
ollama pull qwen3-embedding:4b
ollama list
```

`main` использует `qwen3:4b` с вызовом инструментов. Алиасы `cheap` и `main-fallback` используют одну
меньшую модель `qwen3:0.6b`. Резервный маршрут помогает при сбое основной модели, пока Ollama доступна.
`embed` использует `qwen3-embedding:4b` с выходом в 1536 измерений. Для диалога окно контекста выставлено
на 8192 токена в настройках шлюза и ассистента.

Если `.env` ещё отсутствует, скопируйте `.env.example`. Укажите локальный `LITELLM_MASTER_KEY`
с префиксом `sk-`, задайте `POSTGRES_PASSWORD` и подставьте пароль в URL обеих баз данных.
Если Windows запрещает привязку к порту 5432, укажите `POSTGRES_PORT=15432` и порт 15432 в `DATABASE_URL`.
Для `LITELLM_DATABASE_URL` используется адрес контейнера `postgres:5432`.

```powershell
docker compose up -d --wait postgres litellm
uv run python scripts/create_keys.py
```

Запишите выданный `assistant-app` в `.env` как `ASSISTANT_LLM_KEY`. Скрипт также выдаёт ключи для `core`,
`plat`, `srv` и `int`. Повторный запуск пропускает существующие алиасы. LiteLLM показывает исходный
ключ только при создании. Локальные модели не создают расходов на платный API.

Проверка после выдачи ключа:

- `uv run python -m assistant.llm.client "Привет"` должен вывести ответ `main`.
- `POST /v1/chat/completions` с неверным ключом должен вернуть HTTP 401.
- `POST /v1/embeddings` с `model: embed` и тестовой строкой должен вернуть вектор из 1536 чисел.
- Если `qwen3:4b` ещё не загружена, а `qwen3:0.6b` уже есть, запрос к `main` позволяет проверить
  переход на `main-fallback`.

## Наблюдаемость и расходы

- [Phoenix](http://127.0.0.1:6006) показывает трассировки запросов модели.
- В [LiteLLM Admin UI](http://127.0.0.1:4000/ui) откройте **Usage**. Там можно посмотреть расходы за
  выбранный период по датам, моделям и виртуальным ключам. Логин `admin`, пароль — значение
  `LITELLM_MASTER_KEY` из `.env`. [Документация LiteLLM](https://docs.litellm.ai/docs/proxy/cost_tracking)

Если веб-интерфейс недоступен, запустите из корня проекта:

```powershell
uv run python scripts/usage_report.py --days 7
```

Отчёт за календарные дни UTC, включая сегодня, показывает число запросов, токены и сумму в USD
по дню и модели из таблицы `LiteLLM_SpendLogs` базы `litellm`. Для Compose-адреса `postgres` скрипт
подключается через `127.0.0.1` и `POSTGRES_PORT` из `.env`. Для отдельной базы или подключения с
учётной записью только для чтения задайте `LITELLM_REPORT_DATABASE_URL`.

### Проверка бюджета на локальном стенде

Обычные алиасы Ollama имеют нулевую стоимость. На тестовом стенде добавьте в `model_list` файла
`infra/litellm/config.yaml` отдельный алиас с условной ценой. Стоимость учитывается только внутри
LiteLLM. [Настройка тарифов](https://docs.litellm.ai/docs/proxy/custom_pricing)

```yaml
  - model_name: budget-check
    litellm_params:
      model: ollama_chat/qwen3:0.6b
      api_base: http://host.docker.internal:11434
    model_info:
      input_cost_per_token: 0.0005
      output_cost_per_token: 0.0005
```

1. Перезапустите LiteLLM на тестовом стенде командой `docker compose restart litellm`.
2. В разделе **Virtual Keys** создайте одноразовый ключ с доступом только к `budget-check`.
   В **Budget Settings** задайте **Max Budget (USD)** равным `0.01` и оставьте расход на нуле.
   Через API этому соответствует `POST /key/generate` с `max_budget: 0.01` и `models: ["budget-check"]`.
   [Бюджеты виртуальных ключей](https://docs.litellm.ai/docs/proxy/key_budgets)
3. В PowerShell 7 подставьте новый ключ локально в `$probeKey` и отправляйте запросы, пока шлюз
   не вернёт ошибку бюджета. Между запросами дайте LiteLLM несколько секунд на обновление расхода.

   ```powershell
   $headers = @{ Authorization = "Bearer $probeKey" }
   $body = @{
       model = 'budget-check'
       messages = @(@{ role = 'user'; content = 'Reply only OK. This local request checks the disposable key budget. /no_think' })
       max_tokens = 12
   } | ConvertTo-Json -Depth 4
   Invoke-RestMethod http://127.0.0.1:4000/v1/chat/completions -Method Post `
       -Headers $headers -ContentType 'application/json' -Body $body
   ```

4. Убедитесь, что был хотя бы один успешный запрос, в **Usage** появился расход, а следующая
   попытка завершилась ошибкой с `Budget exceeded`. Для проверки диагностической команды ассистента
   запустите в PowerShell со следующими переменными. После проверки закройте этот терминал.

   ```powershell
   $env:ASSISTANT_LLM_KEY = $probeKey
   $env:ASSISTANT__LLM__MAIN_MODEL = 'budget-check'
   uv run python -m assistant.llm.client "Проверка лимита"
   ```

   Команда должна показать ошибку шлюза о бюджете и вернуть ненулевой код. Пользовательское сообщение
   в основном CLI относится к `SRV-08`.
5. Удалите одноразовый ключ и тестовый алиас, затем перезапустите LiteLLM на тестовом стенде.

## Разработка

```bash
uv run pytest            # тесты
uv run ruff check .      # линтер
uv run ruff format .     # форматирование
```

CI (GitHub Actions) на каждый PR: `ruff check`, `ruff format --check`, `pytest` с Postgres + pgvector,
`gitleaks` по всей истории.
