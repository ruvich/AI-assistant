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

## Разработка

```bash
uv run pytest            # тесты
uv run ruff check .      # линтер
uv run ruff format .     # форматирование
```

CI (GitHub Actions) на каждый PR: `ruff check`, `ruff format --check`, `pytest` с Postgres + pgvector,
`gitleaks` по всей истории.
