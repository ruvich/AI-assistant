from __future__ import annotations

import base64
import time
from pathlib import Path

import httpx
import pytest
import respx

from assistant.config import IntegrationsCfg, Settings
from assistant.contracts import ToolContext
from assistant.tools.github import (
    GitHubCreateIssueTool,
    GitHubGetFileTool,
    GitHubListIssuesTool,
    GitHubListPullsTool,
)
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


def _settings() -> Settings:
    return Settings(integrations=IntegrationsCfg(github_default_repo="octocat/hello-world"))


@respx.mock
async def test_github_list_issues_filters_pull_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_testtoken1234567890")
    respx.get("https://api.github.com/repos/octocat/hello-world/issues").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "number": 1,
                    "state": "open",
                    "title": "Баг в поиске",
                    "html_url": "https://github.com/octocat/hello-world/issues/1",
                    "labels": [{"name": "bug"}],
                },
                {
                    "number": 2,
                    "state": "open",
                    "title": "PR фикс",
                    "html_url": "https://github.com/octocat/hello-world/pull/2",
                    "pull_request": {"url": "..."},
                    "labels": [],
                },
            ],
        )
    )

    tool = GitHubListIssuesTool(_settings())
    res = await tool.run({}, _make_ctx())

    assert res.ok is True
    assert "#1 [open] Баг в поиске (bug)" in res.content
    assert "#2" not in res.content


@respx.mock
async def test_github_create_issue_and_get_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_testtoken1234567890")
    respx.post("https://api.github.com/repos/octocat/hello-world/issues").mock(
        return_value=httpx.Response(
            201,
            json={"number": 7, "html_url": "https://github.com/octocat/hello-world/issues/7"},
        )
    )
    encoded = base64.b64encode(b"print('hello')\n").decode("ascii")
    respx.get("https://api.github.com/repos/octocat/hello-world/contents/main.py").mock(
        return_value=httpx.Response(200, json={"encoding": "base64", "content": encoded})
    )

    create_tool = GitHubCreateIssueTool(_settings())
    assert create_tool.spec.destructive is True
    create_res = await create_tool.run({"title": "Новая задача", "body": "Описание"}, _make_ctx())
    assert create_res.ok is True
    assert "Создан issue #7" in create_res.content

    file_tool = GitHubGetFileTool(_settings())
    file_res = await file_tool.run({"path": "main.py"}, _make_ctx())
    assert file_res.ok is True
    assert "print('hello')" in file_res.content


@respx.mock
async def test_github_rate_limit_and_invalid_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_testtoken1234567890")
    reset_ts = str(int(time.time()) + 180)
    respx.get("https://api.github.com/repos/octocat/hello-world/pulls").mock(
        return_value=httpx.Response(
            403,
            headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": reset_ts},
            json={"message": "API rate limit exceeded"},
        )
    )

    pulls_tool = GitHubListPullsTool(_settings())
    bad_repo_res = await pulls_tool.run({"repo": "../invalid"}, _make_ctx())
    assert bad_repo_res.ok is False
    assert "Некорректный формат репозитория" in bad_repo_res.content

    rate_res = await pulls_tool.run({}, _make_ctx())
    assert rate_res.ok is False
    assert "лимит GitHub API" in rate_res.content
