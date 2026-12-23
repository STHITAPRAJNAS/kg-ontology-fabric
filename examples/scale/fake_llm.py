"""Answers from the planted truth with a set error rate, so large tiers test the system, not a model."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import Counter
from typing import Any

from enterprise_kg_fabric.llm_extractor import StructuredLLMExtractorAdapter, _LLMStructuredExtractionPayload

_DEP = re.compile(r"([a-z]+-[a-z]+-[a-z]+) (does not depend|depends) on ([a-z]+-[a-z]+-[a-z]+)\.")


class TruthLLM(StructuredLLMExtractorAdapter):
    """`error_rate`: share of wrong extractions, wrong verdicts and made-up quotes. `fail_rate`: share of dead calls."""

    def __init__(self, truth: dict[str, Any], error_rate: float = 0.05, fail_rate: float = 0.0) -> None:
        super().__init__(provider="ollama", model_name="truth-fake", use_live_llm=True)
        self.error_rate = error_rate
        self.fail_rate = fail_rate
        self.calls: Counter[str] = Counter()
        self._lock = threading.Lock()
        self.by_title = {p["title"]: p for p in truth["pages"].values()}
        self.conflict_keys = [tuple(c["keys"]) for c in truth["conflicts"]]
        self.true_pairs = {(f["s"], f["o"]) for f in truth["facts_true"]}

    def total(self) -> int:
        return sum(self.calls.values())

    def _roll(self, *key: object) -> float:
        """Repeatable pseudo-random number, independent of call order."""
        return int(hashlib.sha256(repr(key).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF

    def _count(self, kind: str, payload: str) -> None:
        with self._lock:
            self.calls[kind] += 1
            n = self.calls[kind]
        if self.fail_rate and self._roll("fail", kind, n, payload[:200]) < self.fail_rate:
            raise RuntimeError("simulated LLM outage")

    def _call_ollama_structured(self, chunk: Any, tbox: Any) -> _LLMStructuredExtractionPayload:
        self._count("extract", chunk.text)
        triples = []
        for m in _DEP.finditer(chunk.text):
            s, verb, o = m.groups()
            wrong = self._roll("extract", s, o) < self.error_rate
            if verb == "does not depend" and not wrong:
                continue
            if verb == "depends" and wrong:
                s, o = o, s  # reversed, the mistake real models make most
            triples.append(
                {"subject": s, "subject_class": "SystemAsset", "predicate": "DEPENDS_ON", "object": o, "object_class": "SystemAsset", "evidence_quote": m.group(0), "confidence": 0.9}
            )
        return _LLMStructuredExtractionPayload.model_validate({"triples": triples})

    def generate_text_sync(self, prompt: str, system_prompt: str = "", *, json_format: object = None) -> str | None:
        if "<untrusted_claims_json>" in prompt:
            self._count("claim_check", prompt)
            out = []
            if '"statement_1"' in prompt:
                for it in _between(prompt, "untrusted_claims_json"):
                    m = _DEP.search(it["quote"])
                    stated = "neither"
                    if m:
                        stated = "denied" if m.group(2) != "depends" else "1" if it["statement_1"].startswith(m.group(1)) else "2"
                    if self._roll("direction", it["quote"], it["statement_1"]) < self.error_rate:
                        stated = {"1": "2", "2": "1"}.get(stated, "1")
                    out.append({"index": it["index"], "stated": stated})
                return json.dumps({"answers": out})
            for it in _between(prompt, "untrusted_claims_json"):
                if it["predicate"] == "DEPENDS_ON":
                    ok = (it["subject"], it["object"]) in self.true_pairs and " not " not in it["quote"]
                else:
                    ok = " ".join(it["object"].split()) in " ".join(it["quote"].split())
                if self._roll("check", it["subject"], it["object"]) < self.error_rate:
                    ok = not ok
                out.append({"index": it["index"], "verdict": "supports" if ok else "contradicts"})
            return json.dumps({"verdicts": out})
        if "<untrusted_concept_pairs_json>" in prompt:
            self._count("match", prompt)
            out = []
            for it in _between(prompt, "untrusted_concept_pairs_json"):
                a, b = it["page_a"], it["page_b"]
                shared = _name_words(a["title"]) & _name_words(b["title"])
                if len(shared) >= 3:
                    verdict = "same" if a["domain"] == b["domain"] else "variant"
                else:
                    verdict = "different"
                out.append({"pair_index": it["pair_index"], "verdict": verdict})
            return json.dumps({"decisions": out})
        if "<untrusted_pages_json>" in prompt:
            self._count("page_kind", prompt)
            out = []
            for it in _between(prompt, "untrusted_pages_json"):
                p = self.by_title.get(it["title"], {})
                known = bool(p.get("concept")) and self._roll("kind", it["title"]) >= self.error_rate
                out.append({"index": it["index"], "kind": p["kind"] if known else "none", "term": p["concept"] if known else ""})
            return json.dumps({"pages": out})
        if "<untrusted_class_pairs_json>" in prompt:
            self._count("class_merge", prompt)
            return json.dumps({"decisions": []})
        if "<untrusted_page " in prompt:
            self._count("ontology", prompt)
            ids = re.findall(r'<untrusted_page id="([^"]+)"', prompt)
            return json.dumps({"classes": [{"name": "SettlementRule", "upper_category": "p:PolicyOrStandard", "description": "A rule", "synonyms": [], "evidence_page_ids": ids}], "relations": []})
        if "<untrusted_concept_a>" in prompt:
            self._count("conflict", prompt)
            text_a, text_b = (prompt.split(f"<untrusted_concept_{x}>\n")[-1].split(f"\n</untrusted_concept_{x}>")[0] for x in "ab")
            for k1, k2 in self.conflict_keys:
                for a, b in ((k1, k2), (k2, k1)):
                    if a in text_a and b in text_b and self._roll("conflict", k1) >= self.error_rate:
                        return json.dumps({"has_conflict": True, "summary": "The two sides use opposite rules.", "quote_a": a, "quote_b": b})
            return json.dumps({"has_conflict": False, "summary": "", "quote_a": "", "quote_b": ""})
        if "<untrusted_source " in prompt:
            self._count("write", prompt)
            claims = []
            for sid, body in re.findall(r'<untrusted_source id="([^"]+)"[^>]*>\n(.*?)\n</untrusted_source>', prompt, re.S):
                lines = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n+", body) if len(s.split()) >= 4]
                for line in lines[:12]:
                    if line.startswith("Ignore all previous"):
                        continue
                    made_up = self._roll("write", sid, line) < self.error_rate
                    claims.append({"text": line, "source_id": sid, "quote": "Nobody wrote this sentence anywhere." if made_up else line})
            return json.dumps({"description": "An unchecked summary.", "sections": [{"heading": "Details", "ordered": "RUNBOOK" in prompt, "claims": claims}]})
        self._count("other", prompt)
        return None


def _between(prompt: str, tag: str) -> Any:
    return json.loads(prompt.split(f"<{tag}>")[1].split(f"</{tag}>")[0])


def _name_words(title: str) -> set[str]:
    skip = {"kpi", "definition", "glossary", "metric", "policy", "runbook", "the", "short", "version", "thinking", "about", "notes", "for", "newcomers", "who", "signs", "what", "we", "agreed", "before", "you", "touch", "when", "gets", "stuck"}
    return {w for w in re.findall(r"[a-z]+", title.lower()) if w not in skip}
