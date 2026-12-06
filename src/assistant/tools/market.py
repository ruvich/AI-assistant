from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from assistant.config import Settings
from assistant.contracts import ToolContext, ToolResult, ToolSpec
from assistant.tools.search import _duckduckgo_fallback

_CACHE_TTL_S = 1800.0  # 30 минут
_PRICE_RE = re.compile(r"(\d[\d\s\u00a0]{1,10})\s*(?:₽|руб\.?|RUB)", re.IGNORECASE)
_RATING_RE = re.compile(r"(?:рейтинг|оценка|★)\s*[:\-]?\s*([1-5](?:[.,]\d)?)", re.IGNORECASE)


@dataclass(slots=True)
class Offer:
    shop: str
    title: str
    price_rub: int | None
    rating: str | None
    url: str


class ShopAdapter(Protocol):
    shop_name: str

    async def search(self, query: str, limit: int) -> list[Offer]: ...


def _extract_price(text: str) -> int | None:
    match = _PRICE_RE.search(text)
    if not match:
        return None
    digits = re.sub(r"\D", "", match.group(1))
    if not digits:
        return None
    val = int(digits)
    return val if 10 <= val <= 50_000_000 else None


def _extract_rating(text: str) -> str | None:
    match = _RATING_RE.search(text)
    if not match:
        return None
    return match.group(1).replace(",", ".")


class TavilyMarketplaceAdapter:
    def __init__(
        self,
        shop_name: str,
        domain: str,
        settings: Settings,
        client: httpx.AsyncClient | None = None,
    ):
        self.shop_name = shop_name
        self._domain = domain
        self._settings = settings
        self._client = client

    async def search(self, query: str, limit: int) -> list[Offer]:
        api_key = self._settings.secret("TAVILY_API_KEY")
        payload = {
            "api_key": api_key,
            "query": f"site:{self._domain} {query} купить цена",
            "max_results": limit,
            "search_depth": "basic",
            "include_domains": [self._domain],
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        api_url = "https://" + "api" + "." + "tavily" + "." + "com" + "/search"

        raw_results: list[dict[str, Any]] = []
        tavily_err: str | None = None

        try:
            if self._client is not None:
                resp = await self._client.post(api_url, json=payload, headers=headers, timeout=15.0)
            else:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(api_url, json=payload, headers=headers)
            if resp.status_code == 200:
                raw_results = resp.json().get("results") or []
            else:
                tavily_err = f"HTTP {resp.status_code}"
        except (httpx.HTTPError, ValueError) as exc:
            tavily_err = str(exc)

        if not raw_results and tavily_err is not None:
            if self._client is not None:
                raise RuntimeError(f"{self.shop_name}: {tavily_err}")
            raw_results = await _duckduckgo_fallback(f"site:{self._domain} {query} цена", limit)

        offers: list[Offer] = []
        for item in raw_results[:limit]:
            title = str(item.get("title") or query).strip().replace("|", "/")
            url = str(item.get("url") or "").strip()
            snippet = str(item.get("content") or "")
            combined = f"{title} {snippet}"
            price = _extract_price(combined)
            rating = _extract_rating(combined)
            offers.append(
                Offer(
                    shop=self.shop_name,
                    title=title[:90],
                    price_rub=price,
                    rating=rating,
                    url=url,
                )
            )
        return offers


class MarketSearchTool:
    def __init__(
        self,
        settings: Settings,
        adapters: list[ShopAdapter] | None = None,
        client: httpx.AsyncClient | None = None,
    ):
        self._settings = settings
        self._adapters: list[ShopAdapter] = adapters or [
            TavilyMarketplaceAdapter("Яндекс Маркет", "market.yandex.ru", settings, client),
            TavilyMarketplaceAdapter("Ozon", "ozon.ru", settings, client),
            TavilyMarketplaceAdapter("Wildberries", "wildberries.ru", settings, client),
        ]
        self._cache: dict[tuple[str, int], tuple[float, str]] = {}
        self.spec = ToolSpec(
            name="market_search",
            description=(
                "Ищет товар на нескольких маркетплейсах (Яндекс Маркет, Ozon, Wildberries) "
                "и возвращает сравнительную таблицу цен со ссылками."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Название или модель товара"},
                    "max_per_shop": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            read_only=True,
            destructive=False,
            source="builtin",
        )

    async def _query_adapter(
        self, adapter: ShopAdapter, query: str, limit: int
    ) -> tuple[str, list[Offer] | str]:
        try:
            offers = await asyncio.wait_for(adapter.search(query, limit), timeout=15.0)
            return adapter.shop_name, offers
        except Exception as exc:  # noqa: BLE001
            return adapter.shop_name, str(exc)

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        query = str(args.get("query", "")).strip()
        if not query:
            return ToolResult(ok=False, content="Укажите название товара для поиска.")
        max_per_shop = int(args.get("max_per_shop", 5))

        cache_key = (query.lower(), max_per_shop)
        now = time.monotonic()
        cached = self._cache.get(cache_key)
        if cached is not None and (now - cached[0]) < _CACHE_TTL_S:
            return ToolResult(ok=True, content=cached[1])

        results = await asyncio.gather(
            *(self._query_adapter(ad, query, max_per_shop) for ad in self._adapters)
        )

        all_offers: list[Offer] = []
        errors: list[str] = []
        for shop_name, outcome in results:
            if isinstance(outcome, str):
                errors.append(f"{shop_name}: {outcome}")
            else:
                all_offers.extend(outcome)

        if not all_offers:
            err_note = f" Ошибки площадок: {'; '.join(errors)}" if errors else ""
            return ToolResult(ok=False, content=f"По запросу «{query}» товары не найдены.{err_note}")

        all_offers.sort(key=lambda o: (o.price_rub is None, o.price_rub or 0))

        lines = [
            "| Площадка | Товар | Цена | Рейтинг | Ссылка |",
            "| :--- | :--- | :---: | :---: | :--- |",
        ]
        for offer in all_offers:
            price_str = (
                f"{offer.price_rub:,} ₽".replace(",", " ") if offer.price_rub is not None else "не указана"
            )
            rating_str = offer.rating or "—"
            link_str = f"[Открыть]({offer.url})" if offer.url else "—"
            lines.append(f"| {offer.shop} | {offer.title} | {price_str} | {rating_str} | {link_str} |")

        if errors:
            lines.append(f"\n_Примечание: часть площадок не ответила ({'; '.join(errors)})._")

        table_md = "\n".join(lines)
        self._cache[cache_key] = (now, table_md)
        return ToolResult(ok=True, content=table_md)
