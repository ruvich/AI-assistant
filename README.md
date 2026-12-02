# Ассистент — персональный ИИ-ассистент

Самописное ядро агента с нативным tool calling и harness вокруг него: LLM-шлюз LiteLLM, память
(PostgreSQL 16 + pgvector), Docker-песочница, наблюдаемость (Arize Phoenix), интерфейсы CLI и Telegram.
Требования и архитектура — в [docs/PRD.docx](docs/PRD.docx), правила для ИИ-помощников — в [AGENTS.md](AGENTS.md).

## Требования

- Linux-ВМ (разработка и демонстрация — не на личной системе)
- Docker с Compose v2
- [uv](https://docs.astral.sh/uv/) — Python 3.12 он установит сам

## Запуск за 5 команд

```bash
cp .env.example .env          # 1. заполнить: ключ провайдера, LITELLM_MASTER_KEY, POSTGRES_PASSWORD и адреса БД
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

## Разработка

```bash
uv run pytest            # тесты
uv run ruff check .      # линтер
uv run ruff format .     # форматирование
```

CI (GitHub Actions) на каждый PR: `ruff check`, `ruff format --check`, `pytest` с Postgres + pgvector,
`gitleaks` по всей истории.
