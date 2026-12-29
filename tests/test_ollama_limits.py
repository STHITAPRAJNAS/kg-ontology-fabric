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


@pytest.mark.parametrize("setting, seconds", [(None, 120.0), ("", 120.0), ("900", 900.0)])
def test_the_wait_for_a_local_model_can_be_set(monkeypatch, setting, seconds):
    """A 30b model on one machine can need longer than two minutes for a long answer."""
    if setting is None:
        monkeypatch.delenv("KG_FABRIC_LOCAL_LLM_TIMEOUT_SEC", raising=False)
    else:
        monkeypatch.setenv("KG_FABRIC_LOCAL_LLM_TIMEOUT_SEC", setting)
    waits = []

    def post(url, json=None, timeout=None, **_):
        waits.append(timeout)
        reply = {"message": {"content": "ok"}, "prompt_eval_count": 1, "eval_count": 1}
        return httpx.Response(200, json=reply, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    llm = StructuredLLMExtractorAdapter(provider="ollama", use_live_llm=True)
    llm._ollama_chat([{"role": "user", "content": "x"}], None, 10, 2048)
    assert waits == [seconds]
    assert StructuredLLMExtractorAdapter(provider="ollama", ollama_timeout_sec=5).ollama_timeout_sec == 5.0


@pytest.mark.parametrize("setting", ["0", "-1", "two minutes", "nan", "inf"])
def test_a_wait_that_makes_no_sense_stops_the_start(monkeypatch, setting):
    monkeypatch.setenv("KG_FABRIC_LOCAL_LLM_TIMEOUT_SEC", setting)
    with pytest.raises(ValueError, match="KG_FABRIC_LOCAL_LLM_TIMEOUT_SEC"):
        StructuredLLMExtractorAdapter(provider="ollama")
