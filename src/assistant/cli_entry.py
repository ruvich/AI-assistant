"""Точка входа команды assistant."""

import argparse
import asyncio

from assistant.config import Settings, get_settings
from assistant.storage.db import create_pool, migrate


async def _migrate(settings: Settings) -> None:
    pool = await create_pool(settings)
    try:
        version = await migrate(pool)
        print(f"{settings.app.name} — версия схемы {version}")
    finally:
        await pool.close()


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(prog="assistant", description=settings.app.name)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="Применить миграции PostgreSQL")
    args = parser.parse_args()
    if args.command == "migrate":
        asyncio.run(_migrate(settings))


if __name__ == "__main__":
    main()
