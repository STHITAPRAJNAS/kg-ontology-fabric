"""
Claude on Bedrock, with the real SDK against a local HTTP server that answers in Bedrock's shapes.
No AWS account, no network. What only a live call can show is listed in docs/bedrock_production.md.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("anthropic")

from enterprise_kg_fabric import llm_claude  # noqa: E402
from enterprise_kg_fabric.llm_claude import (  # noqa: E402
    ClaudeAnswerError,
    ClaudeBusyError,
    ClaudeCaller,
    ClaudeError,
    ClaudeSetupError,
    check_settings,
)
from enterprise_kg_fabric.llm_extractor import ExtractionUnavailableError, StructuredLLMExtractorAdapter  # noqa: E402
from enterprise_kg_fabric.models import (  # noqa: E402
    EnterpriseCompiledTBox,
    OntologyClassDef,
    OntologyRelationDef,
    UpperOntologyCategory,
    VectorChunkRecord,
)

SECRET = "ledger-db-77"  # stands for document text: it must not reach a log or an error
MODEL = "us.anthropic.claude-sonnet-5-6"
Reply = tuple[int, dict[str, Any]]


def ok(text: str = '{"triples": []}', stop: str = "end_turn", **usage: int) -> Reply:
    content: list[dict[str, Any]] = [{"type": "thinking", "thinking": "", "signature": "c2ln"}]
    if text:
        content.append({"type": "text", "text": text})
    return 200, {
        "id": "msg_bdrk_01", "type": "message", "role": "assistant", "model": "claude-sonnet-5-6",
        "content": content, "stop_reason": stop, "stop_sequence": None,
        "usage": {"input_tokens": 900, "output_tokens": 50, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, **usage},
    }  # fmt: skip


def throttled(message: str = "Too many tokens, please wait before trying again.") -> Reply:
    return 429, {"message": message}


class FakeBedrock:
    def __init__(self) -> None:
        self.replies: list[Reply] = []
        self.answer: Callable[[dict[str, Any]], Reply] = lambda body: ok()
        self.seen: list[tuple[str, dict[str, Any], dict[str, str]]] = []
        self.connections: set[Any] = set()
        fake, lock = self, threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    fake.seen.append((self.path, body, dict(self.headers)))
                    fake.connections.add(self.client_address)
                    status, out = fake.replies.pop(0) if fake.replies else fake.answer(body)
                data = json.dumps(out).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("x-amzn-RequestId", "req-123")
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_: Any) -> None: ...

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def bedrock(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeBedrock]:
    fake = FakeBedrock()
    for name in ("AWS_PROFILE", "AWS_DEFAULT_REGION", "KG_FABRIC_LLM_MODEL", "KG_FABRIC_CLAUDE_EFFORT", "KG_FABRIC_CLAUDE_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLEEXAMPLE00")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "not-a-real-secret")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "not-a-real-token")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_CONFIG_FILE", "no-such-file")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "no-such-file")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "long-lived-key-that-must-not-be-used")
    monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", f"http://127.0.0.1:{fake.server.server_address[1]}")
    monkeypatch.setattr("anthropic._base_client.INITIAL_RETRY_DELAY", 0.001)
    monkeypatch.setattr("anthropic._base_client.MAX_RETRY_DELAY", 0.001)
    from anthropic._cloud_clients.aws._auth import _get_session

    _get_session.cache_clear()
    yield fake
    _get_session.cache_clear()
    fake.server.shutdown()
    fake.server.server_close()


def caller(waits: list[float] | None = None) -> ClaudeCaller:
    c = ClaudeCaller("bedrock", MODEL)
    c._sleep = (waits if waits is not None else []).append  # type: ignore[assignment]
    return c


TBOX = EnterpriseCompiledTBox(
    tenant_id="t",
    classes={n: OntologyClassDef(class_name=n, upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET) for n in ("Service", "Database")},
    relations={"DEPENDS_ON": OntologyRelationDef(predicate="DEPENDS_ON")},
)


def chunk(i: int = 0) -> VectorChunkRecord:
    return VectorChunkRecord(chunk_id=f"c{i}", kb_id="kb", doc_id="d", text=f"payment-router depends on {SECRET}. Line {i}.")


def extractor() -> StructuredLLMExtractorAdapter:
    llm = StructuredLLMExtractorAdapter(provider="bedrock", use_live_llm=True)
    assert llm._claude is not None
    llm._claude._sleep = lambda _: None
    return llm


def test_a_request_has_what_sonnet_5_6_accepts_and_nothing_it_refuses(bedrock: FakeBedrock) -> None:
    llm = extractor()
    assert llm.active_backend == f"aws_bedrock:{MODEL}"
    assert llm.extract_from_chunk(chunk(), TBOX).triples == []
    path, body, headers = bedrock.seen[0]
    assert path == f"/model/{MODEL}/invoke"
    assert not {"temperature", "top_p", "top_k", "tool_choice", "thinking"} & set(body)
    assert body["output_config"]["effort"] == "low" and body["output_config"]["format"]["type"] == "json_schema"
    assert body["max_tokens"] == 8000
    assert "Allowed Classes" in body["system"][0]["text"] and SECRET not in body["system"][0]["text"]
    assert body["messages"][0]["content"].startswith("Text:\n") and SECRET in body["messages"][0]["content"]
    signature = headers["Authorization"]
    assert signature.startswith("AWS4-HMAC-SHA256") and "/us-east-1/bedrock/" in signature, "signed with the AWS chain"


@pytest.mark.parametrize(
    "reply",
    [
        ok('{"triples": [{"subject": "' + SECRET, stop="max_tokens"),
        ok("", stop="max_tokens"),  # thinking used up all of the output
        ok("", stop="refusal"),
        ok("", stop="end_turn"),
        ok('{"triples": []}', stop="schema_enforcement_failed"),
        ok("I found nothing about " + SECRET),
        ok('{"triples": [{"subject": "' + SECRET + '"}]}'),
    ],
    ids=["cut", "only thinking", "refused", "empty", "schema failed", "no json", "fields missing"],
)
def test_an_incomplete_answer_fails_the_passage_and_keeps_the_breaker_closed(
    bedrock: FakeBedrock, reply: Reply, caplog: pytest.LogCaptureFixture
) -> None:
    llm = extractor()
    bedrock.answer = lambda body: reply
    for i in range(6):
        with pytest.raises(ExtractionUnavailableError) as err:
            llm.extract_from_chunk(chunk(i), TBOX)
        assert SECRET not in str(err.value)
    assert llm.circuit_breaker.state == "CLOSED"
    bedrock.answer = lambda body: ok()
    assert llm.extract_from_chunk(chunk(), TBOX).triples == [], "the next build can read it"
    assert SECRET not in caplog.text


def test_a_throttled_call_waits_and_then_succeeds(bedrock: FakeBedrock) -> None:
    waits: list[float] = []
    c = caller(waits)
    bedrock.replies = [throttled()] * 7 + [ok('{"a": 1}')]
    assert c.ask("p", "s", {"type": "object"}) == '{"a": 1}'
    assert len(waits) == 2 and waits[1] > 0, "two rounds of three quick tries each, then an answer"
    assert c.usage["throttled"] == 2 and c.usage["calls"] == 1


def test_long_throttling_defers_passages_without_stopping_the_build(bedrock: FakeBedrock) -> None:
    llm = extractor()
    bedrock.answer = lambda body: throttled()
    for i in range(6):
        with pytest.raises(ExtractionUnavailableError, match="throttled"):
            llm.extract_from_chunk(chunk(i), TBOX)
    assert llm.generate_text_sync("p", "s") is None
    assert llm.circuit_breaker.state == "CLOSED"


def test_an_empty_daily_quota_is_not_asked_again_and_again(bedrock: FakeBedrock) -> None:
    c = caller()
    bedrock.answer = lambda body: throttled("Too many tokens per day, please wait before trying again.")
    for _ in range(5):
        with pytest.raises(ClaudeBusyError, match="daily"):
            c.ask("p")
    assert len(bedrock.seen) == 3, "only the SDK's quick tries of the first call"


def test_access_denied_says_what_to_do_and_opens_the_breaker(bedrock: FakeBedrock, caplog: pytest.LogCaptureFixture) -> None:
    llm = extractor()
    bedrock.answer = lambda body: (403, {"message": f"User is not authorized. Request was: {SECRET}"})
    for i in range(4):
        with pytest.raises(ExtractionUnavailableError, match=r"bedrock:InvokeModel.*") as err:
            llm.extract_from_chunk(chunk(i), TBOX)
        assert "req-123" in str(err.value) and "us-east-1" in str(err.value) and SECRET not in str(err.value)
    assert len(bedrock.seen) == 4, "no retries"
    assert llm.circuit_breaker.state == "OPEN"
    assert SECRET not in caplog.text


@pytest.mark.parametrize(
    ("reply", "kind", "says"),
    [
        ((400, {"message": "The provided model identifier is invalid."}), ClaudeSetupError, "inference profile"),
        ((400, {"message": "Invocation with on-demand throughput isn't supported."}), ClaudeSetupError, "inference profile"),
        ((400, {"message": f"prompt is too long: {SECRET}"}), ClaudeAnswerError, "too long"),
        ((400, {"message": f"unknown {SECRET}"}), ClaudeError, "refused"),
        ((500, {"message": "internal"}), ClaudeError, "HTTP 500"),
        ((503, {"message": "unavailable"}), ClaudeBusyError, "overloaded"),
    ],
)
def test_other_errors_are_told_apart(bedrock: FakeBedrock, reply: Reply, kind: type[ClaudeError], says: str) -> None:
    bedrock.answer = lambda body: reply
    with pytest.raises(kind, match=says) as err:
        caller().ask("p")
    assert type(err.value) is kind and SECRET not in str(err.value)


def test_missing_credentials_are_named(bedrock: FakeBedrock, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name)
    with pytest.raises(ClaudeSetupError, match="credentials"):
        caller().ask("p")
    assert bedrock.seen == []


def test_only_a_repeated_first_part_is_cached_and_usage_is_counted(bedrock: FakeBedrock) -> None:
    c = caller()
    bedrock.replies = [ok("x"), ok("x", cache_creation_input_tokens=800), ok("x", cache_read_input_tokens=800), ok("x")]
    for system in ("same", "same", "same", "other"):
        c.ask("p", system)
    marked = ["cache_control" in body["system"][0] for _, body, _ in bedrock.seen]
    assert marked == [False, True, True, False]
    assert c.usage == {"calls": 4, "input_tokens": 3600, "output_tokens": 200, "cache_write_tokens": 800, "cache_read_tokens": 800}


def test_threads_share_one_client_and_reuse_its_connections(bedrock: FakeBedrock) -> None:
    c = caller()
    with ThreadPoolExecutor(16) as pool:
        assert set(pool.map(lambda i: c.ask(f"p{i}"), range(160))) == {'{"triples": []}'}
    assert len(bedrock.connections) <= 16
    assert c.usage["calls"] == 160


def test_document_text_stays_out_of_the_log_even_at_debug(bedrock: FakeBedrock, caplog: pytest.LogCaptureFixture) -> None:
    logging.getLogger("anthropic").setLevel(logging.NOTSET)
    with caplog.at_level(logging.DEBUG):
        caller().ask(SECRET)
    assert SECRET not in caplog.text


def test_older_models_get_the_api_version_and_fields_they_know(bedrock: FakeBedrock) -> None:
    ClaudeCaller("bedrock", "us.anthropic.claude-sonnet-4-6").ask("p")
    ClaudeCaller("bedrock", "us.anthropic.claude-haiku-4-5-20251001-v1:0").ask("p")
    ClaudeCaller("bedrock", "us.anthropic.claude-sonnet-5").ask("p")
    s46, h45, s5 = (body for _, body, _ in bedrock.seen)
    assert s46["anthropic_version"] == h45["anthropic_version"] == "bedrock-2023-05-31" != s5["anthropic_version"]
    assert s46["output_config"] == s5["output_config"] == {"effort": "low"} and "output_config" not in h45


@pytest.mark.parametrize(
    ("model", "region", "says"),
    [
        (MODEL, None, "AWS_REGION"),
        (MODEL, "eu-west-1", "cannot be called from region eu-west-1"),
        ("gemini-2.5-flash", "us-east-1", "not a Claude model"),
        ("us.amazon.nova-pro-v1:0", "us-east-1", "not a Claude model"),
        ("anthropic.claude-3-5-sonnet-20241022-v2:0", "us-east-1", "structured outputs"),
    ],
)
def test_wrong_settings_are_refused_before_a_document_is_sent(model: str, region: str | None, says: str) -> None:
    with pytest.raises(ClaudeSetupError, match=says):
        check_settings("bedrock", model, region)


@pytest.mark.parametrize(
    ("model", "region"),
    [
        (MODEL, "ca-central-1"),
        ("global.anthropic.claude-sonnet-5-6", "eu-west-1"),
        ("eu.anthropic.claude-sonnet-5-5", "eu-central-1"),
        ("arn:aws:bedrock:us-east-1:111122223333:inference-profile/us.anthropic.claude-sonnet-5-6", "us-east-1"),
        ("arn:aws:bedrock:us-east-1:111122223333:application-inference-profile/abc123", "us-east-1"),
    ],
)
def test_right_settings_pass(model: str, region: str) -> None:
    check_settings("bedrock", model, region)


def test_every_schema_of_the_app_fits_the_rules_of_bedrock() -> None:
    """Objects must be closed, and no numeric or length limits are allowed."""
    from enterprise_kg_fabric import claim_checker, page_kind_resolver

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node.get("additionalProperties") is False, node
            assert not {"minimum", "maximum", "multipleOf", "minLength", "maxLength", "oneOf", "not", "maxItems"} & set(node)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    for schema in (
        StructuredLLMExtractorAdapter._OLLAMA_EXTRACTION_SCHEMA,
        claim_checker.LLMClaimChecker._VERDICT_SCHEMA,
        claim_checker._DIRECTION_SCHEMA,
        page_kind_resolver._SCHEMA,
    ):
        walk(schema)
    assert llm_claude.DEFAULT_BEDROCK_MODEL.startswith("us.")


@pytest.fixture
def smoke() -> Any:
    path = Path(__file__).parents[1] / "examples" / "bedrock_smoke.py"
    spec = importlib.util.spec_from_file_location("bedrock_smoke", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_smoke_script_sends_nothing_unless_asked_and_then_stops_at_its_limit(bedrock: FakeBedrock, smoke: Any) -> None:
    assert smoke.main([]) == 0 and bedrock.seen == []

    from llm_fakes import direction_answers

    fact = {"subject": "ledger-db", "subject_class": "Database", "predicate": "DEPENDS_ON", "object": "ledger-db", "object_class": "Database"}

    def answer(body: dict[str, Any]) -> Reply:
        text = body["messages"][0]["content"]
        read = 900 if "cache_control" in body["system"][0] else 0
        if text.startswith("Text:"):
            quote = text.removeprefix("Text:\n").split(". ")[0]
            return ok(json.dumps({"triples": [{**fact, "subject": quote.split(" ")[1], "object": quote.split(" ")[-1], "evidence_quote": quote}]}), cache_read_input_tokens=read)
        return ok(direction_answers(text) or '{"verdicts": [{"index": 0, "verdict": "supports"}]}', cache_read_input_tokens=read)

    bedrock.answer = answer
    assert smoke.main(["--yes"]) == 0
    assert 3 <= len(bedrock.seen) <= smoke.MAX_REQUESTS
    bedrock.seen.clear()
    smoke.MAX_REQUESTS = 2
    assert smoke.main(["--yes"]) == 1 and len(bedrock.seen) == 2
