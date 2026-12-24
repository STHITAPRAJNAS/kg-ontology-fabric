import pytest

from enterprise_kg_fabric.adapters.pgvector_store import _max_candidates


def test_a_large_tenant_gets_more_candidates_and_a_setting_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KG_FABRIC_KEYWORD_CANDIDATES", raising=False)
    assert [_max_candidates(n) for n in (100, 188_000, 1_866_092, 50_000_000)] == [12_000, 12_000, 59_714, 60_000]
    monkeypatch.setenv("KG_FABRIC_KEYWORD_CANDIDATES", "20000")
    assert _max_candidates(50_000_000) == 20_000
