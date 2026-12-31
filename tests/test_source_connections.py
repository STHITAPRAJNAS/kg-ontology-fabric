"""The databases of other teams: the app must not take more connections there than it is allowed to."""
from __future__ import annotations

import asyncio
from typing import Any

import pytest

from enterprise_kg_fabric.adapters.outage import store_is_gone
from enterprise_kg_fabric.adapters.pgvector_store import PostgresPgVectorStoreAdapter


@pytest.mark.asyncio
async def test_questions_that_come_together_share_one_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each of the first questions after a start opened a pool of its own, and all but one were lost with their connections."""
    asyncpg = pytest.importorskip("asyncpg")
    made: list[dict[str, Any]] = []

    async def create_pool(**kw: Any) -> object:
        made.append(kw)
        await asyncio.sleep(0.01)
        return object()

    monkeypatch.setattr(asyncpg, "create_pool", create_pool)
    monkeypatch.setenv("KG_FABRIC_SOURCE_POOL_MAX", "3")
    store = PostgresPgVectorStoreAdapter(dsn="postgresql://a@own/x", embedding_provider=None, dsn_aliases={"team": "postgresql://a@team/x", "other": "postgresql://a@other/x"})
    pools = await asyncio.gather(*(store._get_pool_for_alias("team") for _ in range(8)), store._get_pool_for_alias("other"))
    assert len(set(map(id, pools))) == 2 and [m["dsn"].split("@")[1] for m in made] == ["team/x", "other/x"]
    assert {m["max_size"] for m in made} == {3}


def test_a_full_database_is_not_asked_again_at_once() -> None:
    asyncpg = pytest.importorskip("asyncpg")
    assert store_is_gone(asyncpg.TooManyConnectionsError("remaining connection slots are reserved"))
