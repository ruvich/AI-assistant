from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from assistant.config import IntegrationsCfg, OwnerCfg, Settings
from assistant.contracts import ToolContext
from assistant.tools.calendar_caldav import CalendarCreateEventTool, CalendarListEventsTool
from tests.fakes import FakeExecutor, approve_yes


async def _dummy_emit(_event: object) -> None:
    return None


def _make_ctx() -> ToolContext:
    return ToolContext(
        user_id="owner",
        session_id="s_test",
        task_id="t_test",
        workspace=Path("."),
        executor=FakeExecutor(),
        approve=approve_yes,
        emit=_dummy_emit,
    )


class _FakeCalendar:
    def __init__(self, name: str):
        self.name = name
        self.saved: list[str] = []

    def search(self, **_kwargs: Any) -> list[Any]:
        ics = (
            "BEGIN:VCALENDAR\r\n"
            "VERSION:2.0\r\n"
            "BEGIN:VEVENT\r\n"
            "DTSTART;TZID=Asia/Tomsk:20261204T150000\r\n"
            "DTEND;TZID=Asia/Tomsk:20261204T160000\r\n"
            "SUMMARY:Встреча с научруком\r\n"
            "LOCATION:Главный корпус\r\n"
            "END:VEVENT\r\n"
            "END:VCALENDAR\r\n"
        )
        return [SimpleNamespace(data=ics)]

    def save_event(self, ical_str: str) -> None:
        self.saved.append(ical_str)


def _settings() -> Settings:
    return Settings(
        owner=OwnerCfg(timezone="Asia/Tomsk"),
        integrations=IntegrationsCfg(caldav_calendar="Ассистент"),
    )


async def test_caldav_list_and_create(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CALDAV_URL", "https://yandex.ru")
    monkeypatch.setenv("CALDAV_USERNAME", "user")
    monkeypatch.setenv("CALDAV_PASSWORD", "pass")

    fake_cal = _FakeCalendar("Ассистент")

    def fake_factory(**_kwargs: Any) -> Any:
        principal = SimpleNamespace(calendars=lambda: [fake_cal])
        return SimpleNamespace(principal=lambda: principal)

    list_tool = CalendarListEventsTool(_settings(), client_factory=fake_factory)
    res_list = await list_tool.run({"date_from": "2026-12-01", "date_to": "2026-12-07"}, _make_ctx())
    assert res_list.ok is True
    assert "2026-12-04 15:00–16:00 Встреча с научруком (Главный корпус)" in res_list.content

    create_tool = CalendarCreateEventTool(_settings(), client_factory=fake_factory)
    assert create_tool.spec.destructive is True
    res_create = await create_tool.run(
        {"title": "Созвон команды", "start": "2026-12-05T18:00:00", "duration_min": 45},
        _make_ctx(),
    )
    assert res_create.ok is True
    assert "Созвон команды" in res_create.content
    assert len(fake_cal.saved) == 1
    assert "SUMMARY:Созвон команды" in fake_cal.saved[0]
