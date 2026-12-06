from __future__ import annotations

import base64
import math
import re
import time
from typing import Any

import httpx

from assistant.config import Settings
from assistant.contracts import ToolContext, ToolResult, ToolSpec

_REPO_RE = re.compile(r"^(?!\.+$)[A-Za-z0-9_.-]+/(?!\.+$)[A-Za-z0-9_.-]+$")
_MAX_FILE_CHARS = 20_000


class _GitHubClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self._settings = settings
        self._client = client

    def resolve_repo(self, raw_repo: Any) -> str:
        repo = str(raw_repo or "").strip() or self._settings.integrations.github_default_repo
        if ".." in repo or not _REPO_RE.fullmatch(repo):
            raise ValueError(f"Некорректный формат репозитория: {repo!r} (ожидается owner/name)")
        return repo

    def _headers(self) -> dict[str, str]:
        token = self._settings.secret("GITHUB_TOKEN")
        return {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def _format_http_error(self, resp: httpx.Response, repo: str) -> str:
        remaining = resp.headers.get("x-ratelimit-remaining")
        reset_raw = resp.headers.get("x-ratelimit-reset")
        if resp.status_code in (403, 429) and remaining == "0" and reset_raw:
            try:
                wait_sec = max(1, int(reset_raw) - int(time.time()))
                wait_min = max(1, math.ceil(wait_sec / 60))
                return f"Достигнут лимит GitHub API, повторите через {wait_min} мин."
            except ValueError:
                pass

        if resp.status_code == 401:
            return "Ошибка авторизации GitHub (401): проверьте переменную GITHUB_TOKEN."
        if resp.status_code == 403:
            return f"Доступ к ресурсу GitHub запрещён (403) для {repo}. Проверьте права токена."
        if resp.status_code == 404:
            return f"Репозиторий или файл не найден в GitHub (404): {repo}."
        return f"Ошибка GitHub API (HTTP {resp.status_code}): {resp.text[:300]}"

    async def request(
        self,
        method: str,
        path: str,
        repo: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        url = f"https://api.github.com{path}"
        headers = self._headers()

        if self._client is not None:
            resp = await self._client.request(method, url, headers=headers, params=params, json=json_body)
        else:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.request(method, url, headers=headers, params=params, json=json_body)

        if resp.status_code >= 400:
            raise RuntimeError(self._format_http_error(resp, repo))
        return resp.json()


class GitHubListIssuesTool:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self._gh = _GitHubClient(settings, client)
        self.spec = ToolSpec(
            name="github_list_issues",
            description=(
                "Возвращает список задач (issues) в репозитории GitHub. "
                "Вызывай, когда просят показать открытые или закрытые issues."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "repo": {
                        "type": "string",
                        "description": "Репозиторий owner/name (по умолчанию из конфига)",
                    },
                    "state": {"type": "string", "enum": ["open", "closed", "all"], "default": "open"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
                },
                "additionalProperties": False,
            },
            read_only=True,
            destructive=False,
            source="builtin",
        )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            repo = self._gh.resolve_repo(args.get("repo"))
            state = str(args.get("state", "open"))
            limit = int(args.get("limit", 10))
            data = await self._gh.request(
                "GET",
                f"/repos/{repo}/issues",
                repo=repo,
                params={"state": state, "per_page": min(100, limit * 2)},
            )
        except (ValueError, RuntimeError, httpx.HTTPError) as exc:
            return ToolResult(ok=False, content=str(exc))

        if not isinstance(data, list):
            return ToolResult(ok=False, content="Неожиданный ответ GitHub API.")

        issues = [item for item in data if "pull_request" not in item][:limit]
        if not issues:
            return ToolResult(ok=True, content=f"В {repo} нет issues со статусом {state}.")

        lines: list[str] = []
        for item in issues:
            num = item.get("number")
            st = item.get("state", state)
            title = item.get("title", "")
            url = item.get("html_url", "")
            labels = [lbl.get("name", "") for lbl in item.get("labels") or [] if lbl.get("name")]
            label_str = f" ({', '.join(labels)})" if labels else ""
            lines.append(f"#{num} [{st}] {title}{label_str} — {url}")

        return ToolResult(ok=True, content="\n".join(lines))


class GitHubCreateIssueTool:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self._gh = _GitHubClient(settings, client)
        self.spec = ToolSpec(
            name="github_create_issue",
            description=(
                "Создаёт новую задачу (issue) в репозитории GitHub. Требует подтверждения владельца."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Заголовок issue"},
                    "body": {"type": "string", "description": "Описание задачи", "default": ""},
                    "repo": {
                        "type": "string",
                        "description": "Репозиторий owner/name (по умолчанию из конфига)",
                    },
                },
                "required": ["title"],
                "additionalProperties": False,
            },
            read_only=False,
            destructive=True,
            source="builtin",
        )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        title = str(args.get("title", "")).strip()
        if not title:
            return ToolResult(ok=False, content="Заголовок issue не может быть пустым.")
        body = str(args.get("body", ""))

        try:
            repo = self._gh.resolve_repo(args.get("repo"))
            created = await self._gh.request(
                "POST",
                f"/repos/{repo}/issues",
                repo=repo,
                json_body={"title": title, "body": body},
            )
        except (ValueError, RuntimeError, httpx.HTTPError) as exc:
            return ToolResult(ok=False, content=str(exc))

        num = created.get("number")
        url = created.get("html_url", "")
        return ToolResult(ok=True, content=f"Создан issue #{num}: {url}")


class GitHubListPullsTool:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self._gh = _GitHubClient(settings, client)
        self.spec = ToolSpec(
            name="github_list_pulls",
            description="Возвращает список Pull Request'ов в репозитории GitHub.",
            parameters={
                "type": "object",
                "properties": {
                    "repo": {
                        "type": "string",
                        "description": "Репозиторий owner/name (по умолчанию из конфига)",
                    },
                    "state": {"type": "string", "enum": ["open", "closed", "all"], "default": "open"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
                },
                "additionalProperties": False,
            },
            read_only=True,
            destructive=False,
            source="builtin",
        )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            repo = self._gh.resolve_repo(args.get("repo"))
            state = str(args.get("state", "open"))
            limit = int(args.get("limit", 10))
            data = await self._gh.request(
                "GET",
                f"/repos/{repo}/pulls",
                repo=repo,
                params={"state": state, "per_page": limit},
            )
        except (ValueError, RuntimeError, httpx.HTTPError) as exc:
            return ToolResult(ok=False, content=str(exc))

        if not isinstance(data, list) or not data:
            return ToolResult(ok=True, content=f"В {repo} нет pull requests со статусом {state}.")

        lines = [
            f"#{pr.get('number')} [{pr.get('state', state)}] {pr.get('title', '')} — {pr.get('html_url', '')}"
            for pr in data[:limit]
        ]
        return ToolResult(ok=True, content="\n".join(lines))


class GitHubGetFileTool:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self._gh = _GitHubClient(settings, client)
        self.spec = ToolSpec(
            name="github_get_file",
            description="Читает содержимое файла из репозитория GitHub по указанному пути и ветке.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Путь к файлу в репозитории"},
                    "repo": {
                        "type": "string",
                        "description": "Репозиторий owner/name (по умолчанию из конфига)",
                    },
                    "ref": {"type": "string", "description": "Ветка, тег или SHA коммита", "default": "main"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            read_only=True,
            destructive=False,
            source="builtin",
        )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        file_path = str(args.get("path", "")).strip().lstrip("/")
        if not file_path:
            return ToolResult(ok=False, content="Путь к файлу не может быть пустым.")
        ref = str(args.get("ref", "main")).strip() or "main"

        try:
            repo = self._gh.resolve_repo(args.get("repo"))
            data = await self._gh.request(
                "GET",
                f"/repos/{repo}/contents/{file_path}",
                repo=repo,
                params={"ref": ref},
            )
        except (ValueError, RuntimeError, httpx.HTTPError) as exc:
            return ToolResult(ok=False, content=str(exc))

        if isinstance(data, list):
            return ToolResult(ok=False, content=f"{file_path} является директорией, а не файлом.")
        if not isinstance(data, dict) or "content" not in data:
            return ToolResult(ok=False, content="Не удалось получить содержимое файла из ответа GitHub.")

        encoding = data.get("encoding")
        raw_content = str(data.get("content", ""))
        if encoding == "base64":
            decoded = base64.b64decode(raw_content).decode("utf-8", errors="replace")
        else:
            decoded = raw_content

        if len(decoded) > _MAX_FILE_CHARS:
            decoded = decoded[:_MAX_FILE_CHARS] + "\n[… обрезано до 20 000 символов …]"

        return ToolResult(ok=True, content=decoded)
