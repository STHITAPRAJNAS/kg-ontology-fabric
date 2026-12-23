"""Ollama cuts long prompts and long answers without an error. The app must notice both."""
from __future__ import annotations

from typing import Any

import httpx
import pytest

from enterprise_kg_fabric.llm_extractor import StructuredLLMExtractorAdapter


def _llm(monkeypatch: pytest.MonkeyPatch, reply: dict[str, Any], sent: list[dict]) -> StructuredLLMExtractorAdapter:
    def post(url: str, *, timeout: float, json: dict) -> httpx.Response:
        sent.append(json)
        return httpx.Response(200, json=reply, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    return StructuredLLMExtractorAdapter(provider="ollama", model_name="m", use_live_llm=True)


def _reply(**kw: Any) -> dict[str, Any]:
    return {"message": {"content": '{"a": 1}'}, "prompt_eval_count": 100, "eval_count": 10, "done_reason": "stop", **kw}


def test_window_holds_the_longest_concept_prompt_and_its_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KG_FABRIC_OLLAMA_NUM_CTX", raising=False)
    sent: list[dict] = []
    assert _llm(monkeypatch, _reply(), sent).generate_text_sync("p", "s", json_format={}) == '{"a": 1}'
    opt = sent[0]["options"]
    assert opt["num_ctx"] >= 8192 and opt["num_predict"] >= 3072


@pytest.mark.parametrize("cut", [{"done_reason": "length"}, {"prompt_eval_count": 8190}])
def test_cut_json_is_refused_logged_and_counted(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, cut: dict) -> None:
    monkeypatch.delenv("KG_FABRIC_OLLAMA_NUM_CTX", raising=False)
    llm = _llm(monkeypatch, _reply(**cut), [])
    for _ in range(10):
        assert llm.generate_text_sync("p", "s", json_format={}) is None
    assert llm.llm_usage["truncated"] == 10 and "KG_FABRIC_OLLAMA_NUM_CTX" in caplog.text
    assert llm.circuit_breaker.state != "OPEN", "the model is up; only this request was too long"
