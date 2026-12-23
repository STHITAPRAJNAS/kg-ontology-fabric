from __future__ import annotations

import json
import math
import os
import threading
from collections.abc import Mapping
from enum import Enum
from typing import Any

from .models import normalize_domain_path


class LLMStage(str, Enum):
    ONTOLOGY = "ONTOLOGY"
    EXTRACTION = "EXTRACTION"
    CLAIM_CHECK = "CLAIM_CHECK"
    CONCEPT_MATCH = "CONCEPT_MATCH"
    CONCEPT_WRITE = "CONCEPT_WRITE"


STAGE_EXECUTION_ORDER: tuple[LLMStage, ...] = (
    LLMStage.ONTOLOGY,
    LLMStage.EXTRACTION,
    LLMStage.CLAIM_CHECK,
    LLMStage.CONCEPT_MATCH,
    LLMStage.CONCEPT_WRITE,
)

DEFAULT_STAGE_SHARES: dict[LLMStage, float] = {
    LLMStage.EXTRACTION: 0.50,
    LLMStage.CLAIM_CHECK: 0.15,
    LLMStage.CONCEPT_WRITE: 0.20,
    LLMStage.ONTOLOGY: 0.10,
    LLMStage.CONCEPT_MATCH: 0.05,
}


def _normalize_stage_shares(
    raw_shares: Mapping[LLMStage | str, float] | None,
) -> dict[LLMStage, float]:
    if not raw_shares:
        return dict(DEFAULT_STAGE_SHARES)
    parsed: dict[LLMStage, float] = {st: 0.0 for st in STAGE_EXECUTION_ORDER}
    for k, v in raw_shares.items():
        stage = k if isinstance(k, LLMStage) else LLMStage(str(k).strip().upper())
        weight = float(v)
        if weight < 0:
            raise ValueError(f"Stage share for {stage.value} must be non-negative, got {weight}.")
        parsed[stage] = weight
    total = sum(parsed.values())
    if total <= 0:
        raise ValueError("Sum of `stage_shares` must be strictly positive.")
    return {st: parsed[st] / total for st in STAGE_EXECUTION_ORDER}


def _allocate_integer_quotas(max_calls: int, shares: Mapping[LLMStage, float]) -> dict[LLMStage, int]:
    """Largest-remainder integer allocation summing to `max_calls` across `STAGE_EXECUTION_ORDER`."""
    if max_calls <= 0:
        return {st: 0 for st in STAGE_EXECUTION_ORDER}
    exact = {st: max_calls * shares[st] for st in STAGE_EXECUTION_ORDER}
    floors = {st: int(math.floor(exact[st])) for st in STAGE_EXECUTION_ORDER}
    remainder = max_calls - sum(floors.values())
    by_frac = sorted(
        STAGE_EXECUTION_ORDER,
        key=lambda st: (-(exact[st] - floors[st]), STAGE_EXECUTION_ORDER.index(st)),
    )
    for st in by_frac[:remainder]:
        floors[st] += 1
    return floors


class LLMBudget:
    """
    Thread-safe, provider-agnostic LLM call budget & stage ledger.

    Enforces:
      - Hard global ceiling `max_calls` (never exceeded under concurrent workers; retries count).
      - Optional per-domain ceiling `max_calls_per_domain`.
      - Protected downstream stage shares (`ONTOLOGY -> EXTRACTION -> CLAIM_CHECK -> CONCEPT_MATCH -> CONCEPT_WRITE`)
        via cumulative prefix caps so unused share from earlier stages automatically rolls forward
        to later stages while later stages' shares cannot be starved by earlier ones.
    """

    def __init__(
        self,
        max_calls: int,
        stage_shares: Mapping[LLMStage | str, float] | None = None,
        max_calls_per_domain: int | None = None,
    ) -> None:
        self.max_calls = max(0, int(max_calls))
        self.stage_shares = _normalize_stage_shares(stage_shares)
        self.max_calls_per_domain = (
            max(0, int(max_calls_per_domain)) if max_calls_per_domain is not None else None
        )
        self._stage_quotas = _allocate_integer_quotas(self.max_calls, self.stage_shares)
        self._prefix_caps: dict[LLMStage, int] = {}
        running = 0
        for st in STAGE_EXECUTION_ORDER:
            running += self._stage_quotas[st]
            self._prefix_caps[st] = running

        self._lock = threading.Lock()
        self._total_used = 0
        self._used_by_stage: dict[LLMStage, int] = {st: 0 for st in STAGE_EXECUTION_ORDER}
        self._denied_by_stage: dict[LLMStage, int] = {st: 0 for st in STAGE_EXECUTION_ORDER}
        self._used_by_domain: dict[str, int] = {}

    @classmethod
    def from_env(
        cls,
        *,
        default_max_calls: int = 500,
    ) -> LLMBudget:
        raw_max = os.getenv("KG_FABRIC_LLM_BUDGET_MAX_CALLS", str(default_max_calls)).strip()
        raw_dom = os.getenv("KG_FABRIC_LLM_BUDGET_MAX_CALLS_PER_DOMAIN", "").strip()
        raw_shares = os.getenv("KG_FABRIC_LLM_STAGE_SHARES", "").strip()
        shares: dict[str, float] | None = None
        if raw_shares:
            loaded = json.loads(raw_shares)
            if not isinstance(loaded, dict):
                raise ValueError("KG_FABRIC_LLM_STAGE_SHARES must be a JSON object.")
            shares = {str(k): float(v) for k, v in loaded.items()}
        return cls(
            max_calls=int(raw_max),
            stage_shares=shares,
            max_calls_per_domain=int(raw_dom) if raw_dom else None,
        )

    @staticmethod
    def _norm_domain(domain: str) -> str:
        raw = (domain or "").strip()
        if not raw or raw.lower() in {"general", "default"}:
            return "general"
        return normalize_domain_path(raw) or "general"

    def reserve(self, stage: LLMStage | str, domain: str = "") -> bool:
        """Atomically reserves 1 LLM call for `(stage, domain)`. Returns `False` when budget is exhausted."""
        st = stage if isinstance(stage, LLMStage) else LLMStage(str(stage).strip().upper())
        dom_key = self._norm_domain(domain)
        stage_idx = STAGE_EXECUTION_ORDER.index(st)
        prefix_stages = STAGE_EXECUTION_ORDER[: stage_idx + 1]
        prefix_cap = self._prefix_caps[st]

        with self._lock:
            if self._total_used >= self.max_calls:
                self._denied_by_stage[st] += 1
                return False
            if (
                self.max_calls_per_domain is not None
                and self._used_by_domain.get(dom_key, 0) >= self.max_calls_per_domain
            ):
                self._denied_by_stage[st] += 1
                return False
            prefix_used = sum(self._used_by_stage[p] for p in prefix_stages)
            if prefix_used >= prefix_cap:
                self._denied_by_stage[st] += 1
                return False

            self._total_used += 1
            self._used_by_stage[st] += 1
            self._used_by_domain[dom_key] = self._used_by_domain.get(dom_key, 0) + 1
            return True

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_calls": self.max_calls,
                "max_calls_per_domain": self.max_calls_per_domain,
                "total_used": self._total_used,
                "remaining": max(0, self.max_calls - self._total_used),
                "allocated_by_stage": {st.value: self._stage_quotas[st] for st in STAGE_EXECUTION_ORDER},
                "used_by_stage": {st.value: self._used_by_stage[st] for st in STAGE_EXECUTION_ORDER},
                "denied_by_stage": {st.value: self._denied_by_stage[st] for st in STAGE_EXECUTION_ORDER},
                "used_by_domain": dict(sorted(self._used_by_domain.items())),
            }
