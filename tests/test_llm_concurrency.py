"""KG_FABRIC_LLM_CONCURRENCY must reach the model server, for facts and for concepts."""
from __future__ import annotations

import asyncio
import threading
import time

import pytest
from test_unfinished_work import T, TITLES, _LLM, _svc, _titles

from enterprise_kg_fabric.vector_clustering import make_room_for_calls


class _SlowLLM(_LLM):
    """Counts how many concept texts are written at the same time."""

    def __init__(self) -> None:
        super().__init__()
        self.lock, self.now, self.most = threading.Lock(), 0, 0

    def generate_text_sync(self, prompt: str, system_prompt: str = "", *, json_format: object = None) -> str | None:
        if "<untrusted_source " not in prompt:
            return super().generate_text_sync(prompt, system_prompt, json_format=json_format)
        with self.lock:
            self.now += 1
            self.most = max(self.most, self.now)
        try:
            time.sleep(0.05)
            return super().generate_text_sync(prompt, system_prompt, json_format=json_format)
        finally:
            with self.lock:
                self.now -= 1


async def _built(parallel: int, down: str = "") -> tuple[_SlowLLM, object]:
    llm = _SlowLLM()
    svc = await _svc(llm)
    svc.concepts.llm_concurrency = parallel
    llm.down = down
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    return llm, svc


@pytest.mark.asyncio
async def test_concepts_are_written_in_parallel_with_the_same_result() -> None:
    one, svc_one = await _built(1)
    four, svc_four = await _built(4)
    assert one.most == 1 and 2 <= four.most <= 4
    assert await _titles(svc_one) == await _titles(svc_four) == sorted(TITLES)


@pytest.mark.asyncio
async def test_one_failed_concept_does_not_hold_back_those_written_beside_it() -> None:
    _, ok = await _built(4)
    lost = (await _titles(ok))[0]
    llm, svc = await _built(4, down=f"for concept '{lost}'")
    assert await _titles(svc) == [t for t in await _titles(ok) if t != lost]
    llm.down = ""
    calls = llm.total_calls
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    assert await _titles(svc) == await _titles(ok), "the next build writes the missing one"
    assert llm.total_calls - calls <= 4, "and only that one"


@pytest.mark.asyncio
async def test_a_small_machine_still_makes_as_many_calls_as_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("os.cpu_count", lambda: 2)
    monkeypatch.setattr("os.process_cpu_count", lambda: 2, raising=False)
    gate = threading.Barrier(24, timeout=5)  # passes only if 24 calls wait at the same time
    make_room_for_calls(24)
    await asyncio.gather(*(asyncio.to_thread(gate.wait) for _ in range(24)))
