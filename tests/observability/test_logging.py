from __future__ import annotations

import asyncio
import io
import json
import logging
import sys
from collections.abc import Iterator
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pytest
import structlog

from assistant.config import ObservabilityCfg, Settings
from assistant.observability import tracing
from assistant.observability.logging import EVENT_NAMES, bind_context, configure_logging, get_logger

EARLY_LOG = get_logger("assistant.test")


@pytest.fixture
def log_stdout(monkeypatch: pytest.MonkeyPatch) -> io.StringIO:
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stream)
    return stream


@pytest.fixture
def log_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log_stdout: io.StringIO) -> Iterator[Path]:
    root = logging.getLogger()
    foreign_names = ("uvicorn", "uvicorn.error", "uvicorn.access", "aiogram", "aiogram.event")
    previous_config = structlog.get_config().copy()
    was_configured = structlog.is_configured()
    path = tmp_path / "logs" / "assistant.jsonl"

    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(root, "level", root.level)
    monkeypatch.setattr(logging, "raiseExceptions", logging.raiseExceptions)
    for name in foreign_names:
        logger = logging.getLogger(name)
        monkeypatch.setattr(logger, "handlers", [])
        monkeypatch.setattr(logger, "propagate", logger.propagate)
        monkeypatch.setattr(logger, "disabled", logger.disabled)

    configure_logging(Settings(observability=ObservabilityCfg(log_file=path)))
    try:
        yield path
    finally:
        for handler in root.handlers:
            handler.close()
        if was_configured:
            structlog.configure(**previous_config)
        else:
            structlog.reset_defaults()


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_json_to_stdout_and_file(log_file: Path, log_stdout: io.StringIO) -> None:
    EARLY_LOG.info("task.started", task_id="t1", detail="Русский текст\nна двух строках")

    [output] = records(log_file)
    assert [output] == [json.loads(line) for line in log_stdout.getvalue().splitlines()]
    assert output["level"] == "info"
    assert output["logger"] == "assistant.test"
    assert output["event"] == "task.started"
    assert output["task_id"] == "t1"
    assert output["detail"] == "Русский текст\nна двух строках"
    assert datetime.fromisoformat(output["timestamp"]).utcoffset().total_seconds() == 0
    assert output["event"] in EVENT_NAMES


def test_secret_redaction_covers_fields_text_and_tracebacks(log_file: Path, log_stdout: io.StringIO) -> None:
    samples = ("sk-" + "x" * 24, "ghp_" + "a" * 36, "github_pat_" + "z" * 35, "1234567890:" + "Q" * 35)
    get_logger("assistant.security").info(
        " ".join(samples),
        api_key="opaque-secret-one",
        request={"Authorization": "opaque-secret-two", "body": [{"access_password": "opaque-secret-three"}]},
        metadata={"detail": samples[0]},
    )
    try:
        raise RuntimeError(f"example failure with {samples[2]}")
    except RuntimeError:
        logging.getLogger("aiogram.event").exception("could not process event %s", samples[3])

    stdout = log_stdout.getvalue()
    file_content = log_file.read_text(encoding="utf-8")
    assert stdout == file_content
    for secret in (*samples, "opaque-secret-one", "opaque-secret-two", "opaque-secret-three"):
        assert secret not in file_content

    structured, exception = records(log_file)
    assert structured["event"] == "*** *** *** ***"
    assert structured["api_key"] == "***"
    assert structured["request"] == {"Authorization": "***", "body": [{"access_password": "***"}]}
    assert structured["metadata"]["detail"] == "***"
    assert exception["event"] == "could not process event ***"
    assert "RuntimeError: example failure with ***" in exception["exception"]


def test_uvicorn_and_aiogram_share_json_format(
    log_file: Path, log_stdout: io.StringIO, monkeypatch: pytest.MonkeyPatch
) -> None:
    uvicorn_access = logging.getLogger("uvicorn.access")
    aiogram = logging.getLogger("aiogram")
    old_stream = io.StringIO()
    monkeypatch.setattr(uvicorn_access, "handlers", [logging.StreamHandler(old_stream)])
    monkeypatch.setattr(uvicorn_access, "propagate", False)
    monkeypatch.setattr(aiogram, "handlers", [logging.StreamHandler(old_stream)])
    monkeypatch.setattr(aiogram, "propagate", False)
    monkeypatch.setattr(sys, "stdout", log_stdout)
    configure_logging(Settings(observability=ObservabilityCfg(log_file=log_file)))

    uvicorn_access.info("GET %s", "/health", extra={"request_id": "r1"})
    logging.getLogger("aiogram.event").warning("telegram update")
    rows = records(log_file)
    assert [(row["logger"], row["event"]) for row in rows] == [
        ("uvicorn.access", "GET /health"),
        ("aiogram.event", "telegram update"),
    ]
    assert rows[0]["request_id"] == "r1"
    assert not old_stream.getvalue()
    assert len(log_stdout.getvalue().splitlines()) == 2


async def test_context_is_task_local_and_restored(log_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tracing, "current_trace_id", lambda: "1" * 32)

    async def run(name: str) -> None:
        with bind_context(task_id=f"task-{name}", session_id=f"session-{name}"):
            await asyncio.sleep(0)
            EARLY_LOG.info("task.started", item=name)
            with bind_context(task_id=f"nested-{name}"):
                logging.getLogger("aiogram").info("job.fired", extra={"item": name})
            EARLY_LOG.info("task.finished", item=name)

    await asyncio.gather(run("one"), run("two"))
    EARLY_LOG.info("outside")

    rows = records(log_file)
    for row in rows[:-1]:
        item = row["item"]
        assert row["session_id"] == f"session-{item}"
        prefix = "nested" if row["event"] == "job.fired" else "task"
        assert row["task_id"] == f"{prefix}-{item}"
        assert row["trace_id"] == "1" * 32
    assert rows[-1]["event"] == "outside" and "task_id" not in rows[-1] and "session_id" not in rows[-1]


def test_log_rotation_keeps_five_backups(log_file: Path) -> None:
    [handler] = [h for h in logging.getLogger().handlers if isinstance(h, RotatingFileHandler)]
    assert handler.maxBytes == 10 * 1024 * 1024
    assert handler.backupCount == 5

    handler.maxBytes = 200
    for index in range(9):
        EARLY_LOG.info("llm.call", index=index, detail="x" * 220)

    assert len(list(log_file.parent.glob("assistant.jsonl.*"))) == 5
    assert records(log_file)[-1]["index"] == 8
    assert records(Path(f"{log_file}.1"))[-1]["index"] == 7
