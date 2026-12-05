from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import caldav
from icalendar import Calendar, Event

from assistant.config import Settings
from assistant.contracts import ToolContext, ToolResult, ToolSpec


def _parse_date_range(date_from_str: str, date_to_str: str, tz: ZoneInfo) -> tuple[datetime, datetime]:
    d_from = date.fromisoformat(date_from_str.strip())
    d_to = date.fromisoformat(date_to_str.strip())
    if d_to < d_from:
        raise ValueError("date_to не может быть раньше date_from")
    start_dt = datetime.combine(d_from, time.min, tzinfo=tz)
    end_dt = datetime.combine(d_to + timedelta(days=1), time.min, tzinfo=tz)
    return start_dt, end_dt


def _to_tz(dt_val: Any, tz: ZoneInfo) -> datetime:
    if isinstance(dt_val, datetime):
        if dt_val.tzinfo is None:
            return dt_val.replace(tzinfo=tz)
        return dt_val.astimezone(tz)
    if isinstance(dt_val, date):
        return datetime.combine(dt_val, time.min, tzinfo=tz)
    raise ValueError(f"Неподдерживаемый тип даты: {type(dt_val)}")


class _CalDavHelper:
    def __init__(self, settings: Settings, client_factory: Callable[..., Any] | None = None):
        self._settings = settings
        self._client_factory = client_factory or caldav.DAVClient

    def get_calendar(self) -> Any:
        url = self._settings.secret("CALDAV_URL")
        username = self._settings.secret("CALDAV_USERNAME")
        password = self._settings.secret("CALDAV_PASSWORD")
        target_name = self._settings.integrations.caldav_calendar

        client = self._client_factory(url=url, username=username, password=password)
        principal = client.principal()
        calendars = principal.calendars()

        available: list[str] = []
        for cal in calendars:
            cal_name = str(getattr(cal, "name", "") or "")
            available.append(cal_name)
            if cal_name == target_name:
                return cal

        raise ValueError(
            f"Календарь {target_name!r} не найден. Доступные календари: {', '.join(available) or 'нет'}"
        )


class CalendarListEventsTool:
    def __init__(self, settings: Settings, client_factory: Callable[..., Any] | None = None):
        self._settings = settings
        self._helper = _CalDavHelper(settings, client_factory)
        self.spec = ToolSpec(
            name="calendar_list_events",
            description=(
                "Возвращает список событий из личного календаря за указанный период (YYYY-MM-DD). "
                "Вызывай, когда владелец спрашивает о своих планах, встречах или делах."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "date_from": {"type": "string", "description": "Начальная дата YYYY-MM-DD"},
                    "date_to": {"type": "string", "description": "Конечная дата YYYY-MM-DD"},
                },
                "required": ["date_from", "date_to"],
                "additionalProperties": False,
            },
            read_only=True,
            destructive=False,
            source="builtin",
        )

    def _sync_list(self, date_from: str, date_to: str) -> str:
        tz = ZoneInfo(self._settings.owner.timezone)
        start_dt, end_dt = _parse_date_range(date_from, date_to, tz)
        cal = self._helper.get_calendar()
        raw_events = cal.search(start=start_dt, end=end_dt, event=True, expand=True)

        items: list[tuple[datetime, str]] = []
        for ev in raw_events:
            ical = Calendar.from_ical(ev.data)
            for comp in ical.walk("VEVENT"):
                dtstart_prop = comp.get("DTSTART")
                if dtstart_prop is None:
                    continue
                ev_start = _to_tz(dtstart_prop.dt, tz)
                dtend_prop = comp.get("DTEND")
                if dtend_prop is not None:
                    ev_end = _to_tz(dtend_prop.dt, tz)
                else:
                    ev_end = ev_start + timedelta(hours=1)

                summary = str(comp.get("SUMMARY") or "Без названия")
                location = str(comp.get("LOCATION") or "").strip()
                loc_str = f" ({location})" if location else ""
                line = f"{ev_start:%Y-%m-%d %H:%M}–{ev_end:%H:%M} {summary}{loc_str}"
                items.append((ev_start, line))

        if not items:
            return f"Событий с {date_from} по {date_to} нет."

        items.sort(key=lambda pair: pair[0])
        return "\n".join(line for _, line in items)

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        date_from = str(args.get("date_from", "")).strip()
        date_to = str(args.get("date_to", "")).strip()
        try:
            text = await asyncio.to_thread(self._sync_list, date_from, date_to)
            return ToolResult(ok=True, content=text)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, content=f"Ошибка чтения личного календаря: {exc}")


class CalendarCreateEventTool:
    def __init__(self, settings: Settings, client_factory: Callable[..., Any] | None = None):
        self._settings = settings
        self._helper = _CalDavHelper(settings, client_factory)
        self.spec = ToolSpec(
            name="calendar_create_event",
            description=(
                "Создаёт новое событие в личном календаре владельца. Требует подтверждения владельца."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Название события"},
                    "start": {"type": "string", "description": "Дата и время начала в ISO формате"},
                    "duration_min": {"type": "integer", "minimum": 5, "maximum": 1440, "default": 60},
                    "description": {"type": "string", "default": ""},
                },
                "required": ["title", "start"],
                "additionalProperties": False,
            },
            read_only=False,
            destructive=True,
            source="builtin",
        )

    def _sync_create(self, title: str, start_iso: str, duration_min: int, description: str) -> str:
        tz = ZoneInfo(self._settings.owner.timezone)
        parsed_start = datetime.fromisoformat(start_iso.strip())
        if parsed_start.tzinfo is None:
            start_dt = parsed_start.replace(tzinfo=tz)
        else:
            start_dt = parsed_start.astimezone(tz)
        end_dt = start_dt + timedelta(minutes=duration_min)

        cal_obj = Calendar()
        cal_obj.add("prodid", "-//Assistant//CalDAV//RU")
        cal_obj.add("version", "2.0")

        event = Event()
        event.add("uid", f"{uuid.uuid4()}@assistant")
        event.add("dtstamp", datetime.now(ZoneInfo("UTC")))
        event.add("dtstart", start_dt)
        event.add("dtend", end_dt)
        event.add("summary", title)
        if description:
            event.add("description", description)

        cal_obj.add_component(event)

        cal = self._helper.get_calendar()
        cal.save_event(cal_obj.to_ical().decode("utf-8"))
        return f"Событие «{title}» создано на {start_dt:%Y-%m-%d %H:%M}–{end_dt:%H:%M} ({tz.key})."

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        title = str(args.get("title", "")).strip()
        if not title:
            return ToolResult(ok=False, content="Название события не может быть пустым.")
        start_iso = str(args.get("start", "")).strip()
        duration_min = int(args.get("duration_min", 60))
        description = str(args.get("description", "")).strip()

        try:
            text = await asyncio.to_thread(self._sync_create, title, start_iso, duration_min, description)
            return ToolResult(ok=True, content=text)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, content=f"Ошибка создания события в календаре: {exc}")
