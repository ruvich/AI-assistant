from __future__ import annotations

import os
import time
from datetime import date, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import recurring_ical_events
from icalendar import Calendar

from assistant.config import Settings
from assistant.contracts import ToolContext, ToolResult, ToolSpec

_DAYS_RU = ("Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс")
_CACHE_TTL_S = 600.0


class ScheduleGetTool:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self._settings = settings
        self._client = client
        self._cache: dict[str, tuple[float, str]] = {}
        self.spec = ToolSpec(
            name="schedule_get",
            description=(
                "Читает расписание занятий или событий из внешнего ICS-календаря. "
                "date_from и date_to — YYYY-MM-DD; сегодняшняя дата есть в контексте."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "date_from": {"type": "string", "description": "Начальная дата YYYY-MM-DD"},
                    "date_to": {"type": "string", "description": "Конечная дата YYYY-MM-DD"},
                    "calendar": {"type": "string", "description": "Название календаря из конфига"},
                },
                "required": ["date_from", "date_to"],
                "additionalProperties": False,
            },
            read_only=True,
            destructive=False,
            source="builtin",
        )

    def _select_calendar(self, name: str | None) -> tuple[str, str]:
        cals = self._settings.integrations.external_calendars
        if not cals:
            raise ValueError("В config.yaml не настроены внешние календари (external_calendars)")

        if name:
            for item in cals:
                if item.name.lower() == name.strip().lower():
                    return item.name, item.url_env
            avail = ", ".join(c.name for c in cals)
            raise ValueError(f"Календарь {name!r} не найден. Доступные: {avail}")

        first = cals[0]
        return first.name, first.url_env

    async def _load_ics_text(self, source_url: str) -> str:
        now = time.monotonic()
        cached = self._cache.get(source_url)
        if cached is not None and (now - cached[0]) < _CACHE_TTL_S:
            return cached[1]

        if source_url.startswith(("http://", "https://")):
            if self._client is not None:
                resp = await self._client.get(source_url)
            else:
                async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                    resp = await client.get(source_url)
            if resp.status_code >= 400:
                raise RuntimeError(f"Не удалось скачать ICS (HTTP {resp.status_code})")
            ics_text = resp.text
        else:
            path_str = source_url.removeprefix("file://")
            path = Path(path_str)
            if not path.is_file():
                raise FileNotFoundError(f"Локальный ICS-файл не найден: {path}")
            ics_text = path.read_text(encoding="utf-8")

        self._cache[source_url] = (now, ics_text)
        return ics_text

    def _to_local_dt(self, raw_dt: Any, tz: ZoneInfo) -> datetime:
        if isinstance(raw_dt, datetime):
            if raw_dt.tzinfo is None:
                return raw_dt.replace(tzinfo=tz)
            return raw_dt.astimezone(tz)
        if isinstance(raw_dt, date):
            return datetime.combine(raw_dt, dt_time.min, tzinfo=tz)
        raise ValueError(f"Некорректная дата в ICS: {raw_dt!r}")

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        date_from_str = str(args.get("date_from", "")).strip()
        date_to_str = str(args.get("date_to", "")).strip()
        cal_name_arg = str(args.get("calendar", "")).strip() or None

        try:
            d_from = date.fromisoformat(date_from_str)
            d_to = date.fromisoformat(date_to_str)
            if d_to < d_from:
                return ToolResult(ok=False, content="date_to не может быть раньше date_from.")

            cal_name, url_env = self._select_calendar(cal_name_arg)
            source_url = os.environ.get(url_env, "").strip()
            if not source_url:
                try:
                    source_url = self._settings.secret(url_env).strip()
                except RuntimeError:
                    return ToolResult(ok=False, content=f"Не задана переменная окружения {url_env}.")
            ics_text = await self._load_ics_text(source_url)
            tz = ZoneInfo(self._settings.owner.timezone)
            start_dt = datetime.combine(d_from, dt_time.min, tzinfo=tz)
            end_dt = datetime.combine(d_to + timedelta(days=1), dt_time.min, tzinfo=tz)

            cal = Calendar.from_ical(ics_text)
            events = recurring_ical_events.of(cal).between(start_dt, end_dt)
        except (ValueError, RuntimeError, FileNotFoundError, httpx.HTTPError) as exc:
            return ToolResult(ok=False, content=f"Ошибка чтения расписания: {exc}")

        if not events:
            return ToolResult(ok=True, content=f"В календаре «{cal_name}» с {d_from} по {d_to} занятий нет.")

        parsed: list[tuple[datetime, str]] = []
        for ev in events:
            dtstart_prop = ev.get("DTSTART")
            if dtstart_prop is None:
                continue
            ev_start = self._to_local_dt(dtstart_prop.dt, tz)
            dtend_prop = ev.get("DTEND")
            ev_end = self._to_local_dt(dtend_prop.dt, tz) if dtend_prop else ev_start + timedelta(minutes=90)

            summary = str(ev.get("SUMMARY") or "Занятие").strip()
            location = str(ev.get("LOCATION") or "").strip()
            desc = str(ev.get("DESCRIPTION") or "").strip().replace("\n", " ")

            day_label = f"{_DAYS_RU[ev_start.weekday()]} {ev_start:%d.%m}"
            loc_part = f" ({location})" if location else ""
            desc_part = f" — {desc[:80]}" if desc else ""
            line = f"{day_label}: {ev_start:%H:%M}–{ev_end:%H:%M} {summary}{loc_part}{desc_part}"
            parsed.append((ev_start, line))

        parsed.sort(key=lambda pair: pair[0])
        return ToolResult(ok=True, content="\n".join(line for _, line in parsed))
