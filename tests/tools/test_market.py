from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

from assistant.config import Settings
from assistant.contracts import ToolContext
from assistant.tools.market import MarketSearchTool, Offer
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


class _BrokenAdapter:
    shop_name = "BrokenShop"

    async def search(self, query: str, limit: int) -> list[Offer]:
        raise RuntimeError("Таймаут магазина")


class _OkAdapter:
    def __init__(self, name: str, offers: list[Offer]):
        self.shop_name = name
        self._offers = offers

    async def search(self, query: str, limit: int) -> list[Offer]:
        return self._offers[:limit]


async def test_market_search_sorts_by_price_and_tolerates_shop_error() -> None:
    adapters = [
        _OkAdapter(
            "Ozon",
            [Offer("Ozon", "Sony WH-1000XM5 Black", 32990, "4.9", "https://ozon.ru")],
        ),
        _OkAdapter(
            "Яндекс Маркет",
            [
                Offer("Яндекс Маркет", "Sony WH-1000XM5 Silver", 29500, "4.8", "https://yandex.ru"),
                Offer("Яндекс Маркет", "Чехол для Sony WH-1000XM5", None, None, "https://yandex.ru"),
            ],
        ),
        _BrokenAdapter(),
    ]

    tool = MarketSearchTool(Settings(), adapters=adapters)
    res = await tool.run({"query": "Sony WH-1000XM5", "max_per_shop": 5}, _make_ctx())

    assert res.ok is True
    assert "| Площадка | Товар | Цена | Рейтинг | Ссылка |" in res.content
    pos_cheap = res.content.index("29 500 ₽")
    pos_expensive = res.content.index("32 990 ₽")
    pos_unknown = res.content.index("не указана")
    assert pos_cheap < pos_expensive < pos_unknown
    assert "BrokenShop" in res.content


@respx.mock
async def test_tavily_marketplace_adapter_parses_price(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
    respx.post("https://" + "api" + "." + "tavily" + "." + "com" + "/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Наушники Sony WH-1000XM5 — купить за 31 490 ₽",
                        "url": "https://ozon.ru",
                        "content": "Рейтинг 4.9. Быстрая доставка.",
                    }
                ]
            },
        )
    )

    tool = MarketSearchTool(Settings())
    res = await tool.run({"query": "Sony WH-1000XM5", "max_per_shop": 1}, _make_ctx())
    assert res.ok is True
    assert "31 490 ₽" in res.content
    assert "4.9" in res.content
