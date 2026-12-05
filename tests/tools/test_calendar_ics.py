from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

from assistant.config import ExternalCalendarCfg, IntegrationsCfg, OwnerCfg, Settings
from assistant.contracts import ToolContext
from assistant.tools.calendar_ics import ScheduleGetTool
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


@respx.mock
async def test_schedule_get_expands_weekly_rrule(monkeypatch: pytest.MonkeyPatch) -> None:
    ics_url = "https://example.org"
    monkeypatch.setenv("SCHEDULE_ICS_URL", ics_url)

    ics_body = (
        "BEGIN:VCALENDAR\r\n"
        "VERSION:2.0\r\n"
        "PRODID:-//Uni//Schedule//RU\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:math-1@uni\r\n"
        "DTSTART;TZID=Asia/Tomsk:20261126T084500\r\n"
        "DTEND;TZID=Asia/Tomsk:20261126T102000\r\n"
        "RRULE:FREQ=WEEKLY;COUNT=4\r\n"
        "SUMMARY:Математический анализ\r\n"
        "LOCATION:ауд. 314\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    respx.get(ics_url).mock(return_value=httpx.Response(200, text=ics_body))

    settings = Settings(
        owner=OwnerCfg(timezone="Asia/Tomsk"),
        integrations=IntegrationsCfg(
            external_calendars=[ExternalCalendarCfg(name="Расписание", url_env="SCHEDULE_ICS_URL")]
        ),
    )
    tool = ScheduleGetTool(settings)
    res = await tool.run({"date_from": "2026-12-03", "date_to": "2026-12-03"}, _make_ctx())

    assert res.ok is True
    assert "Чт 03.12: 08:45–10:20 Математический анализ (ауд. 314)" in res.content
