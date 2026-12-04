"""Сводка использования LiteLLM по дням и моделям."""

import argparse
import asyncio
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import asyncpg
from dotenv import load_dotenv

QUERY = """
    SELECT "startTime"::date AS day,
           COALESCE(NULLIF(model_group, ''), NULLIF(model, ''), '(unknown)') AS model,
           count(*) AS requests,
           COALESCE(sum(prompt_tokens), 0) AS input_tokens,
           COALESCE(sum(completion_tokens), 0) AS output_tokens,
           COALESCE(sum(total_tokens), 0) AS total_tokens,
           COALESCE(sum(spend::numeric), 0) AS usd
    FROM "LiteLLM_SpendLogs"
    WHERE "startTime" >= $1::date
      AND "startTime" < $2::date
    GROUP BY 1, 2
    ORDER BY 1 DESC, 2
"""


def positive_days(value: str) -> int:
    days = int(value)
    if days < 1:
        raise argparse.ArgumentTypeError("Укажите положительное число дней.")
    return days


def connection_options() -> dict[str, str | int]:
    if report_url := os.getenv("LITELLM_REPORT_DATABASE_URL"):
        return {"dsn": report_url}

    dsn = os.getenv("LITELLM_DATABASE_URL", "")
    if not dsn:
        raise ValueError
    if urlsplit(dsn).hostname == "postgres":
        return {
            "dsn": dsn,
            "host": "127.0.0.1",
            "port": int(os.getenv("POSTGRES_PORT", "5432")),
        }
    return {"dsn": dsn}


async def fetch_usage(days: int) -> list[asyncpg.Record]:
    today = datetime.now(UTC).date()
    first_day = today - timedelta(days=min(days - 1, today.toordinal() - 1))
    next_day = today + timedelta(days=1)
    conn = await asyncpg.connect(
        **connection_options(),
        timeout=10,
        command_timeout=30,
        server_settings={"timezone": "UTC"},
    )
    try:
        async with conn.transaction(readonly=True):
            return await conn.fetch(QUERY, first_day, next_day)
    finally:
        await conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--days",
        type=positive_days,
        default=7,
        help="Число календарных дней UTC, включая сегодня (по умолчанию 7).",
    )
    args = parser.parse_args()
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")

    try:
        rows = asyncio.run(fetch_usage(args.days))
    except ValueError:
        print(
            "Проверьте адрес базы LiteLLM в LITELLM_DATABASE_URL "
            "или LITELLM_REPORT_DATABASE_URL и значение POSTGRES_PORT.",
            file=sys.stderr,
        )
        return 1
    except asyncpg.UndefinedTableError:
        print("Таблица LiteLLM_SpendLogs недоступна. Проверьте базу и запуск LiteLLM.", file=sys.stderr)
        return 1
    except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError):
        print("Не удалось прочитать базу LiteLLM. Проверьте подключение и права доступа.", file=sys.stderr)
        return 1

    if not rows:
        print(f"За последние {args.days} дн. (UTC) запросов нет.")
        return 0

    print("Дата (UTC)\tМодель\tЗапросы\tТокены входа\tТокены выхода\tВсего токенов\tUSD")
    for row in rows:
        fields = [str(value) for value in row[:-1]]
        print(*fields, f"{row['usd']:.6f}", sep="\t")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
