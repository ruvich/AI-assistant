from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from croniter import croniter

from assistant.config import Settings
from assistant.contracts import ToolContext, ToolResult, ToolSpec, new_id
from assistant.scheduler.scheduler import compute_next_cron_utc


class ReminderCreateTool:
    def __init__(self, pool: Any, settings: Settings):
        self._pool = pool
        self._settings = settings
        tz_name = settings.owner.timezone
        self.spec = ToolSpec(
            name="reminder_create",
            description=(
                f"Создаёт разовое или повторяющееся напоминание владельцу (часовой пояс: {tz_name}). "
                "Передай text и ровно один параметр времени: at (ISO локальное время), in_minutes или cron. "
                "Для «через 2 часа» используй in_minutes=120."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Текст напоминания"},
                    "at": {"type": "string", "description": "Точное локальное время в формате ISO 8601"},
                    "in_minutes": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Через сколько минут напомнить",
                    },
                    "cron": {
                        "type": "string",
                        "description": "5-польное cron-выражение, например '0 9 * * 1-5'",
                    },
                },
                "required": ["text"],
                "additionalProperties": False,
            },
            read_only=False,
            destructive=False,
            source="builtin",
        )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        text = str(args.get("text", "")).strip()
        if not text:
            return ToolResult(ok=False, content="Текст напоминания не может быть пустым.")

        at_val = args.get("at")
        in_min_val = args.get("in_minutes")
        cron_val = args.get("cron")

        provided = [x is not None and str(x).strip() != "" for x in (at_val, in_min_val, cron_val)]
        if sum(provided) != 1:
            return ToolResult(
                ok=False,
                content="Нужно указать ровно один параметр времени: at, in_minutes или cron.",
            )

        tz_name = self._settings.owner.timezone
        tz = ZoneInfo(tz_name)
        now_utc = datetime.now(UTC)
        cron_expr: str | None = None

        try:
            if in_min_val is not None:
                minutes = int(in_min_val)
                if minutes < 1:
                    return ToolResult(ok=False, content="in_minutes должно быть положительным числом.")
                run_utc = now_utc + timedelta(minutes=minutes)
            elif at_val is not None:
                parsed = datetime.fromisoformat(str(at_val).strip())
                if parsed.tzinfo is None:
                    local_dt = parsed.replace(tzinfo=tz)
                else:
                    local_dt = parsed.astimezone(tz)
                run_utc = local_dt.astimezone(UTC)
                if run_utc <= now_utc:
                    return ToolResult(ok=False, content="Время напоминания at должно быть в будущем.")
            else:
                cron_expr = str(cron_val).strip()
                if not croniter.is_valid(cron_expr):
                    return ToolResult(ok=False, content=f"Некорректное cron-выражение: {cron_expr!r}")
                run_utc = compute_next_cron_utc(cron_expr, tz_name, now_utc)
        except ValueError as exc:
            return ToolResult(ok=False, content=f"Ошибка разбора времени: {exc}")

        job_id = new_id("j")
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO jobs (id, user_id, kind, payload, cron, timezone, next_run_at, status)
                VALUES ($1, $2, 'reminder', $3, $4, $5, $6, 'active')
                """,
                job_id,
                ctx.user_id,
                {"text": text},
                cron_expr,
                tz_name,
                run_utc,
            )

        local_run = run_utc.astimezone(tz)
        cron_note = f" (повтор: {cron_expr})" if cron_expr else ""
        return ToolResult(
            ok=True,
            content=f"Напоминание {job_id} на {local_run:%Y-%m-%d %H:%M} ({tz_name}){cron_note}",
        )


class ReminderListTool:
    def __init__(self, pool: Any, settings: Settings):
        self._pool = pool
        self._settings = settings
        self.spec = ToolSpec(
            name="reminder_list",
            description="Показывает список всех активных напоминаний и запланированных задач владельца.",
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            read_only=True,
            destructive=False,
            source="builtin",
        )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, kind, payload, cron, timezone, next_run_at
                FROM jobs
                WHERE user_id = $1 AND status = 'active'
                ORDER BY next_run_at ASC
                """,
                ctx.user_id,
            )

        if not rows:
            return ToolResult(ok=True, content="Активных напоминаний нет.")

        lines: list[str] = []
        for row in rows:
            job_id = row["id"]
            payload = dict(row["payload"] or {})
            text = payload.get("text") or payload.get("prompt") or ""
            tz_name = str(row["timezone"] or self._settings.owner.timezone)
            next_utc: datetime = row["next_run_at"]
            if next_utc.tzinfo is None:
                next_utc = next_utc.replace(tzinfo=UTC)
            local_dt = next_utc.astimezone(ZoneInfo(tz_name))
            cron_part = f" [cron: {row['cron']}]" if row["cron"] else ""
            lines.append(f"- {job_id}: {local_dt:%Y-%m-%d %H:%M} ({tz_name}) — {text}{cron_part}")

        return ToolResult(ok=True, content="\n".join(lines))


class ReminderCancelTool:
    def __init__(self, pool: Any):
        self._pool = pool
        self.spec = ToolSpec(
            name="reminder_cancel",
            description="Отменяет активное напоминание по его идентификатору (например, j_...).",
            parameters={
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "ID задания (j_...)"},
                },
                "required": ["id"],
                "additionalProperties": False,
            },
            read_only=False,
            destructive=False,
            source="builtin",
        )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        job_id = str(args.get("id", "")).strip()
        if not job_id:
            return ToolResult(ok=False, content="Укажите ID напоминания.")

        async with self._pool.acquire() as conn:
            res = await conn.execute(
                """
                UPDATE jobs
                SET status = 'cancelled'
                WHERE id = $1 AND user_id = $2 AND status = 'active'
                """,
                job_id,
                ctx.user_id,
            )

        if res == "UPDATE 0":
            return ToolResult(ok=False, content=f"Активное напоминание {job_id} не найдено.")
        return ToolResult(ok=True, content=f"Напоминание {job_id} отменено.")
