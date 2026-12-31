"""The calls in docs/enterprise_setup_explained.md are ones that the app accepts."""
from __future__ import annotations

import json
import re
from pathlib import Path

from enterprise_kg_fabric.catalog_ingestor import WarehouseConnectorConfig, validate_connector_secret_refs
from enterprise_kg_fabric.connectors.base import ContentSourceConfig
from enterprise_kg_fabric.models import VectorKBRegistration

GUIDE = (Path(__file__).parents[1] / "docs" / "enterprise_setup_explained.md").read_text(encoding="utf-8")


def _bodies(route: str) -> list[dict]:
    return [json.loads(b) for b in re.findall(rf"\$URL{re.escape(route)} -H [^\n]*? -d '(.*?)'", GUIDE, re.S)]


def test_the_calls_in_the_guide_are_valid() -> None:
    for route, model in (("/v1/kbs/register", VectorKBRegistration), ("/v1/sources", ContentSourceConfig), ("/v1/catalog/connectors", WarehouseConnectorConfig)):
        assert _bodies(route), route
        for body in _bodies(route):
            assert not set(body) - set(model.model_fields), route
            model(**body)
    assert len(_bodies("/v1/kbs/register")) == GUIDE.count("$URL/v1/kbs/register ")
    for body in _bodies("/v1/catalog/connectors"):
        validate_connector_secret_refs(WarehouseConnectorConfig(**body))


def test_every_route_in_the_guide_exists() -> None:
    code = "".join(p.read_text(encoding="utf-8") for p in (Path(__file__).parents[1] / "src" / "enterprise_kg_fabric" / "api_routes").glob("*.py"))
    known = {re.sub(r"\{\w+\}", "*", r) for r in re.findall(r'@app\.\w+\("(/v1/[^"]+)"', code)}
    named = {re.sub(r"/(service-wiki|lakehouse)/", "/*/", r) for r in re.findall(r"(/v1/[a-z0-9/_\-]+)", GUIDE)}
    assert named and not named - known
