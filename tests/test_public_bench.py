"""The scoring rules of examples/competitors/public_bench.py. The first tests are their own Rust tests."""
import argparse
import json
import sys
import threading
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

pytest.importorskip("numpy")
pytest.importorskip("regex")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "competitors"))

import public_bench  # noqa: E402
from open_bench_scoring import (  # noqa: E402
    Counts,
    contains_name,
    normalize,
    paired_bootstrap,
    score_document,
    split_sentences,
    summary,
)


def ent(type_, name, *aliases):
    return {"type": type_, "name": name, "aliases": list(aliases)}


def rel(type_, source, target):
    return {"type": type_, "source": source, "target": target}


GOLD = {
    "entities": [ent("Person", "Mina Park"), ent("Organization", "Lumen Labs", "Lumen")],
    "relations": [{"type": "WORKS_FOR", "source": "Mina Park", "target": "Lumen Labs"}],
}
TEXT = "Mina Park works at Lumen Labs. Seoul is big."
MINA, LUMEN = ent("Person", "Mina Park"), ent("Organization", "Lumen Labs")


def test_their_own_scoring_example():
    ghost = ent("Person", "Ghost Person")
    c = score_document(
        GOLD,
        TEXT,
        {
            "entities": [ent("Person", "mina  park"), ent("Location", "Seoul"), ghost],
            "relations": [rel("WORKS_FOR", MINA, LUMEN), rel("WORKS_FOR", ghost, LUMEN)],
        },
    )
    assert c == Counts(ent_tp=1, ent_fp=2, ent_fn=1, rel_tp=1, rel_fp=1, rel_fn=0, facts=5, unsupported=2)


def test_their_own_normalization_examples():
    assert normalize("  ACME   Corp. ") == "acme corp"
    assert normalize("1,000 units") == "1000 units"
    assert normalize(unicodedata.normalize("NFD", "김철수")) == normalize("김철수")
    assert contains_name(normalize("Annual report by Ann Lee"), "ann")
    assert not contains_name(normalize("Annual report"), "ann")
    assert contains_name(normalize("김철수가 설계했다"), "김철수")
    assert split_sentences("Version 2.5 shipped. Next is 3.0!\nDone") == ["Version 2.5 shipped.", " Next is 3.0!", "Done"]


def test_punctuation_that_splits_words_and_punctuation_that_does_not():
    assert normalize("Saint-Denis (France)") == "saint denis france"
    assert normalize("U.S.") == "us"
    assert normalize("O'Brien, Jr.") == "o brien jr"
    assert normalize("...") == ""


def test_an_entity_needs_the_right_type_and_any_shared_name():
    alias = score_document(GOLD, TEXT, {"entities": [ent("Organization", "The Lab", "Lumen")], "relations": []})
    assert (alias.ent_tp, alias.ent_fp) == (1, 0)
    wrong_type = score_document(GOLD, TEXT, {"entities": [ent("Location", "Lumen Labs")], "relations": []})
    assert (wrong_type.ent_tp, wrong_type.ent_fp, wrong_type.unsupported) == (0, 1, 0)


def test_a_repeated_fact_is_wrong_but_not_unsupported():
    c = score_document(GOLD, "", {"entities": [LUMEN, LUMEN], "relations": [rel("WORKS_FOR", MINA, LUMEN)] * 2})
    assert (c.ent_tp, c.ent_fp, c.rel_tp, c.rel_fp, c.unsupported) == (1, 1, 1, 1, 0)


def test_a_reversed_relation_is_wrong():
    c = score_document(GOLD, TEXT, {"entities": [], "relations": [rel("WORKS_FOR", LUMEN, MINA)]})
    assert (c.rel_tp, c.rel_fp, c.rel_fn, c.unsupported) == (0, 1, 1, 0)


@pytest.mark.parametrize("sentences_between, unsupported", [(1, 0), (2, 1)])
def test_a_wrong_relation_is_supported_only_within_three_sentences(sentences_between, unsupported):
    text = "Mina Park came. " + "It rained. " * sentences_between + "Seoul is big."
    c = score_document(GOLD, text, {"entities": [], "relations": [rel("BORN_IN", MINA, ent("Location", "Seoul"))]})
    assert c.unsupported == unsupported


def test_summary_adds_counts_before_it_divides():
    s = summary([Counts(ent_tp=1, ent_fp=0, ent_fn=0, facts=1), Counts(ent_tp=1, ent_fp=3, ent_fn=5, facts=4, unsupported=1)])
    assert s["entity_precision"] == pytest.approx(2 / 5)
    assert s["entity_recall"] == pytest.approx(2 / 7)
    assert s["entity_f1"] == pytest.approx(4 / 12)
    assert s["unsupported_share"] == pytest.approx(1 / 5)
    assert s["relation_f1"] == 0.0


def test_bootstrap_compares_the_same_documents():
    good, bad = Counts(ent_tp=9, ent_fp=1, ent_fn=1, facts=10), Counts(ent_tp=1, ent_fp=9, ent_fn=9, facts=10)
    same = paired_bootstrap([good, bad] * 10, [good, bad] * 10, rounds=500)
    assert same["entity_f1"]["ours_minus_theirs"] == [0.0, 0.0]
    assert same["entity_f1"]["ours"][0] < same["entity_f1"]["ours"][1]
    assert paired_bootstrap([good] * 5, [bad] * 5, rounds=100)["entity_f1"]["ours_minus_theirs"] == [0.8, 0.8]
    with pytest.raises(ValueError):
        paired_bootstrap([good], [], rounds=10)


def test_their_graph_is_read_as_their_benchmark_reads_it():
    out = public_bench.their_output(
        {
            "entities": [
                {"id": "a", "type": "Person", "properties": {"name": "Mina Park"}, "aliases": ["Mina"]},
                {"id": "b", "type": "Organization", "properties": {}},
            ],
            "relations": [
                {"type": "WORKS_FOR", "source_id": "a", "target_id": "b"},
                {"type": "WORKS_FOR", "source_id": "a", "target_id": "gone"},
            ],
        }
    )
    assert out["entities"] == [ent("Person", "Mina Park", "Mina"), ent("Organization", "b")]
    assert out["relations"] == [rel("WORKS_FOR", ent("Person", "Mina Park", "Mina"), ent("Organization", "b"))]


def _data(tmp_path, name):
    (tmp_path / "dev" / "files").mkdir(parents=True)
    docs = []
    for i in range(3):
        doc = {"id": f"dev_redocred_{i:03d}", "category": "redocred", "file": f"files/{i}.txt", **GOLD}
        (tmp_path / "dev" / doc["file"]).write_bytes(TEXT.encode() + b"\r\n")
        docs.append(doc)
    schema = {"entity_types": [], "relation_types": []}
    (tmp_path / "schema.json").write_text(json.dumps(schema))
    (tmp_path / "manifest.json").write_text(json.dumps({"dataset_name": name, "version": "1", "schema": "schema.json", "splits": {"dev": "dev/gold.json"}}))
    (tmp_path / "dev" / "gold.json").write_text(json.dumps({"docs": docs}))
    return tmp_path


def _run(monkeypatch, data, out, *more, answer=None, config="a"):
    seen = []

    def runner(schema, args):
        def run(doc):
            assert set(doc) == {"id", "text"}, "the labels must not reach a system"
            assert "\r" not in doc["text"]
            seen.append(doc["id"])
            return (answer or (lambda i: {"entities": [MINA], "relations": [], "error": None, "calls": 1}))(doc["id"])

        return run

    monkeypatch.setattr(public_bench, "our_runner", runner)
    monkeypatch.setattr(public_bench, "their_runner", runner)
    monkeypatch.setattr(public_bench, "settings", lambda system, dataset, args: {"config": config, "changed_files": [], "model": args.model})
    monkeypatch.setattr(sys, "argv", ["x", more[0], "--data", str(data), "--out", str(out), *more[1:]])
    return public_bench.main(), seen


def test_a_stopped_run_goes_on_and_scores(tmp_path, monkeypatch):
    data, out = _data(tmp_path / "d", "ontology-open"), tmp_path / "out"
    code, seen = _run(monkeypatch, data, out, "ours", "--limit", "2")
    assert (code, len(seen)) == (0, 2)
    with (out / "ours.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"doc_id": "dev_redocred_002", "enti')  # the crash
    assert _run(monkeypatch, data, out, "ours") == (0, ["dev_redocred_002"])
    assert _run(monkeypatch, data, out, "ours") == (0, [])
    assert _run(monkeypatch, data, out, "ours", config="b") == (2, [])

    failed = {"entities": [], "relations": [], "error": "down", "calls": None}
    _run(monkeypatch, data, out, "theirs", answer=lambda i: failed)
    assert _run(monkeypatch, data, out, "theirs") == (0, [])
    assert len(_run(monkeypatch, data, out, "theirs", "--retry-errors", answer=lambda i: failed)[1]) == 3

    replay = {"strategy": "v", "docs": [
        {"id": f"dev_redocred_{i:03d}", "error": None, "cassette_misses": 0, "ai_calls": 1, "tokens_in": 1, "tokens_out": 1,
         "output": {"doc_id": "x", "entities": [MINA, LUMEN], "relations": []}} for i in range(3)
    ]}
    (tmp_path / "worker.json").write_text(json.dumps(replay))
    assert _run(monkeypatch, data, out, "hosted", "--worker", str(tmp_path / "worker.json"))[0] == 0

    assert _run(monkeypatch, data, out, "score")[0] == 0
    main = json.loads((out / "report.json").read_text(encoding="utf-8"))["groups"]["MAIN: Re-DocRED, English"]
    assert main["ours"]["entity_f1"] == pytest.approx(2 / 3)
    assert main["theirs_hosted"]["entity_f1"] == 1.0
    assert (main["theirs"]["entity_f1"], main["theirs"]["failed_documents"]) == (0.0, 3)


def test_the_held_out_set_needs_a_clear_yes(tmp_path, monkeypatch):
    data = _data(tmp_path / "d", "ontology-open-holdout")
    assert _run(monkeypatch, data, tmp_path / "out", "ours") == (2, [])
    assert len(_run(monkeypatch, data, tmp_path / "out", "ours", "--final-run")[1]) == 3


def test_the_gpu_lock_is_given_back(tmp_path):
    turn = public_bench.GpuTurn(tmp_path / "gpu.lock", minutes=0, pause=0)
    turn.take()
    assert (tmp_path / "gpu.lock").is_dir()
    turn.take()  # its time is over: gives it back and takes it again
    turn.give_back()
    assert not (tmp_path / "gpu.lock").exists()


@pytest.mark.parametrize("status, found, partial", [(0, 1, False), (3, 1, True), (1, 0, None)])
def test_their_partial_answer_counts_and_their_failure_is_kept(tmp_path, monkeypatch, status, found, partial):
    """Their status 3 means that a part could not be read. Dropping the rest would be unfair to them."""
    graph = {"entities": [{"id": "a", "type": "Person", "properties": {"name": "Mina Park"}}], "relations": [], "meta": {"ai_calls": 2}}

    class Done:
        returncode, stdout, stderr = status, json.dumps(graph), "a warning"

    monkeypatch.setattr(public_bench.subprocess, "run", lambda *a, **k: Done)
    args = argparse.Namespace(
        out=tmp_path, model="m", ollama_url="http://127.0.0.1:1", call_timeout=5, doc_timeout=5, oa_kind="ollama", oa_think="false", oa_image="x",
        provider="ollama", relay_url="",
    )
    row = public_bench.their_runner({}, args)({"id": "d", "text": "Mina Park\n"})
    assert (len(row["entities"]), row.get("partial")) == (found, partial)
    assert (row["error"] is None) == (status != 1)
    config = (tmp_path / "theirs_work" / "config.toml").read_text(encoding="utf-8")
    assert "host.docker.internal:1\"" in config and "think = false" in config


def test_two_models_are_not_compared(tmp_path, monkeypatch):
    data, out = _data(tmp_path / "d", "ontology-open"), tmp_path / "out"
    _run(monkeypatch, data, out, "ours")
    _run(monkeypatch, data, out, "theirs", "--model", "another")
    assert _run(monkeypatch, data, out, "score")[0] == 2


@pytest.fixture
def hosted_model():
    """Stands in for a gateway in front of a hosted model."""
    seen = []

    class Model(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.headers["Authorization"], json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            out = json.dumps({"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 70, "completion_tokens": 30}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1", seen
    server.shutdown()


def test_a_hosted_run_is_counted_and_stops_at_its_budget(tmp_path, monkeypatch, hosted_model):
    url, seen = hosted_model
    data, out = _data(tmp_path / "d", "ontology-open"), tmp_path / "out"
    monkeypatch.setenv("BENCH_KEY", "secret")
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")

    def answer(_):
        body = {"model": "x", "temperature": 0, "max_tokens": 2048, "messages": []}
        r = httpx.post(public_bench.os.environ["OPENAI_BASE_URL"] + "/chat/completions", json=body)
        assert r.status_code == 200
        return {"entities": [], "relations": [], "error": None, "calls": 0}

    more = ["ours", "--provider", "gateway", "--model", "sonnet", "--llm-url", url, "--key-env", "BENCH_KEY", "--token-budget", "150"]
    assert _run(monkeypatch, data, out, *more, answer=answer) == (3, ["dev_redocred_000", "dev_redocred_001"])
    assert seen == [("Bearer secret", {"model": "sonnet", "max_tokens": 8000, "messages": []})] * 2
    row = public_bench.read_lines(out / "ours.jsonl")["dev_redocred_000"]
    assert (row["calls"], row["tokens_in"], row["tokens_out"]) == (1, 70, 30)
    assert _run(monkeypatch, data, out, *more, answer=answer) == (3, [])
    assert "secret" not in "".join(p.read_text(encoding="utf-8") for p in out.iterdir())


def test_a_hosted_run_needs_a_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "ours", "--data", str(tmp_path), "--provider", "gateway", "--llm-url", "u", "--key-env", "K"])
    with pytest.raises(SystemExit):
        public_bench.main()
