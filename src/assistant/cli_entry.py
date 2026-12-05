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
    commands.add_parser("serve", help="Запустить HTTP API и воркер")
    chat = commands.add_parser("chat", help="Открыть диалог (клиент SRV-05)")
    target = chat.add_mutually_exclusive_group()
    target.add_argument("--resume", action="store_true", help="Продолжить последний диалог")
    target.add_argument("--session", metavar="ID", help="Открыть указанную сессию")
    args = parser.parse_args()
    if args.command == "migrate":
        asyncio.run(_migrate(settings))
    elif args.command == "serve":
        import uvicorn

        from assistant.server.api import create_app

        print(f"{settings.app.name} — http://{settings.server.host}:{settings.server.port}")
        uvicorn.run(
            create_app(settings),
            host=settings.server.host,
            port=settings.server.port,
            workers=1,
            access_log=False,
        )
    elif args.command == "chat":
        try:
            from assistant.channels.cli import run_chat
        except ModuleNotFoundError as exc:
            if exc.name != "assistant.channels.cli":
                raise
            parser.error(f"{settings.app.name} — клиент chat ещё не подключён (SRV-05)")
        asyncio.run(run_chat(settings, resume=args.resume, session_id=args.session))


if __name__ == "__main__":
    main()
