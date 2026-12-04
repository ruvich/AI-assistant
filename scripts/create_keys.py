"""Create budgeted virtual keys for the assistant and its developers."""

import argparse
import os
import re
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

MODELS = ["main", "cheap", "main-fallback", "embed"]
DEFAULT_DEVELOPERS = ["core", "plat", "srv", "int"]


def key_exists(client: httpx.Client, alias: str) -> bool:
    response = client.get("/key/list", params={"key_alias": alias, "size": 1})
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict) or not isinstance(result.get("keys"), list):
        raise TypeError("LiteLLM вернул некорректный список ключей.")
    return bool(result["keys"])


def ensure_key(client: httpx.Client, alias: str, budget: int) -> str | None:
    if key_exists(client, alias):
        return None

    response = client.post(
        "/key/generate",
        json={
            "key_alias": alias,
            "models": MODELS,
            "max_budget": budget,
            "budget_duration": "7d",
        },
    )
    # Another invocation may have created this alias after the lookup.
    if response.status_code in (400, 409) and key_exists(client, alias):
        return None
    response.raise_for_status()
    result = response.json()
    key = result.get("key") if isinstance(result, dict) else None
    if not isinstance(key, str) or not key.startswith("sk-"):
        raise TypeError("LiteLLM вернул некорректный ключ.")
    return key


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:4000", help="Адрес LiteLLM без /v1")
    parser.add_argument(
        "developers",
        nargs="*",
        default=DEFAULT_DEVELOPERS,
        help="Имена разработчиков. По умолчанию core, plat, srv и int.",
    )
    args = parser.parse_args()
    if any(not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name) for name in args.developers):
        parser.error("Имена разработчиков должны состоять из строчных латинских букв, цифр и дефисов.")

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    master_key = os.getenv("LITELLM_MASTER_KEY", "")
    if not master_key.startswith("sk-") or len(master_key) <= 3:
        parser.error("Укажите LITELLM_MASTER_KEY в .env или окружении.")

    budgets = {"assistant-app": 5}
    budgets.update((f"assistant-dev-{name}", 2) for name in args.developers)
    with httpx.Client(
        base_url=args.base_url,
        headers={"Authorization": f"Bearer {master_key}"},
        timeout=30.0,
        trust_env=False,
    ) as client:
        for alias, budget in budgets.items():
            try:
                key = ensure_key(client, alias, budget)
            except httpx.HTTPStatusError as exc:
                print(f"{alias}: LiteLLM вернул HTTP {exc.response.status_code}.", file=sys.stderr)
                return 1
            except (httpx.RequestError, TypeError, ValueError):
                print(f"{alias}: нет ответа LiteLLM или получен некорректный ответ.", file=sys.stderr)
                return 1
            if key is None:
                print(f"{alias}: ключ уже существует.")
            else:
                print(f"{alias}: {key}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
