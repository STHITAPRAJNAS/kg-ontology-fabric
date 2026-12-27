"""
Optional extractor: the open source tool ontology-anything (Apache-2.0,
https://github.com/gogoymh/ontology-anything), run by the operator as a private HTTP service.

It only takes the place of the LLM call that reads a passage. What it finds goes through the same
checks as facts from the built-in extractor. Guide:
docs/usage_and_eks_deployment_guide.md, section 5D.
"""
from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import socket
import uuid
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field, ValidationError

from .llm_budget import LLMBudget, LLMStage
from .llm_extractor import AsyncCircuitBreaker, _LLMStructuredExtractionPayload, _LLMStructuredTriple
from .models import EnterpriseCompiledTBox, OntologyStatus, VectorChunkRecord
from .pii_redaction import PresidioPIIRedactor
from .provenance_verifier import strip_contextual_prefix

logger = logging.getLogger(__name__)

NAME = "ontology_anything"
URL_VARIABLE = "KG_FABRIC_ONTOLOGY_ANYTHING_URL"
# As many classes and relations as the built-in extractor puts in one prompt
MAX_TYPES = 36


class OntologyAnythingError(RuntimeError):
    """No complete answer. The message never holds text from the service, which may quote a document."""


class ServiceTriple(_LLMStructuredTriple):
    held_reason: str = ""  # set when the service itself did not trust the fact


class ServicePayload(_LLMStructuredExtractionPayload):
    names: dict[str, str] = Field(default_factory=dict)  # everything it found, also what is in no fact


# The parts of its `property_graph` answer that are used here (contract 1.x, docs/output-formats.md there)
class _Quote(BaseModel):
    evidence: str | None = None


class _Entity(BaseModel):
    id: str
    type: str
    properties: dict[str, Any] = Field(default_factory=dict)


class _Relation(BaseModel):
    type: str
    source_id: str
    target_id: str
    provenance: list[_Quote] = Field(default_factory=list)
    confidence: float | None = None
    status: str | None = None  # "superseded" or "retracted" when the text takes the fact back


class _Held(BaseModel):
    kind: str
    type: str
    reason: str
    provenance: _Quote | None = None
    confidence: float | None = None
    source_name: str | None = None
    source_type: str | None = None
    target_name: str | None = None
    target_type: str | None = None


class _Meta(BaseModel):
    contract: Literal["ontology-anything-property-graph"]
    contract_version: str = Field(pattern=r"^1\.")
    provider: str
    partial: bool = False
    ai_calls: int | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    source_tags: dict[str, str] = Field(default_factory=dict)


class _Answer(BaseModel):
    meta: _Meta
    entities: list[_Entity]
    relations: list[_Relation]
    held: list[_Held] = Field(default_factory=list)


def _closest(items: dict[str, Any], text: str, limit: int) -> list[str]:
    """Names of the `limit` definitions that share the most words with the passage."""
    words = set(re.findall(r"[a-z0-9]{3,}", text.lower()))

    def shared(name: str) -> int:
        about = " ".join([name.replace("_", " "), *items[name].synonyms, items[name].description])
        return len(words & set(re.findall(r"[a-z0-9]{3,}", about.lower())))

    return sorted(sorted(items), key=shared, reverse=True)[:limit]


def ontology_schema(tbox: EnterpriseCompiledTBox, text: str) -> dict[str, Any]:
    """The approved ontology in the service's schema format, cut to what is closest to the passage."""
    classes = {n: c for n, c in tbox.classes.items() if c.status == OntologyStatus.APPROVED}
    relations = {n: r for n, r in tbox.relations.items() if r.status == OntologyStatus.APPROVED}
    chosen_relations = sorted(_closest(relations, text, MAX_TYPES))
    ends = {c for n in chosen_relations for c in (*relations[n].domain_classes, *relations[n].range_classes)}
    chosen_classes = sorted((ends & classes.keys()) | set(_closest(classes, text, MAX_TYPES)))

    entity_types = []
    for name in chosen_classes:
        c = classes[name]
        entry: dict[str, Any] = {
            "name": name,
            "description": c.description,
            "synonyms": c.synonyms,
            "properties": {"name": {"type": "string", "required": True}},
            "keys": ["name"],
        }
        # The service refuses a schema with an unknown parent or a circle of parents
        if c.parent_class in chosen_classes and not tbox.is_a(c.parent_class, {name}):
            entry["subclass_of"] = c.parent_class
        entity_types.append(entry)

    relation_types = []
    for name in chosen_relations:
        r = relations[name]
        description = r.description
        # A relation has one class at each end there. "*" is any class; the description says which ones.
        end = {"source": "*", "target": "*"}
        for side, allowed in (("source", r.domain_classes), ("target", r.range_classes)):
            if len(allowed) == 1 and allowed[0] in chosen_classes:
                end[side] = allowed[0]
            elif allowed:
                description = f"{description} The {side} is one of: {', '.join(allowed)}.".strip()
        relation_types.append({"name": name, "description": description, **end})
    return {"entity_types": entity_types, "relation_types": relation_types}


class OntologyAnythingClient:
    """Reads one passage per request with `POST /v1/ontology/extract`."""

    name = NAME

    def __init__(self, base_url: str, timeout_sec: float = 300.0) -> None:
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"{URL_VARIABLE} must look like http://ontology-anything:8080")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError(f"{URL_VARIABLE} must not hold a user, a password or a query")
        self.masker = PresidioPIIRedactor()  # its model gets no personal data or secrets either
        self._host = parts.hostname
        self._port = parts.port or (443 if parts.scheme == "https" else 80)
        self.circuit_breaker = AsyncCircuitBreaker(failure_threshold=4, recovery_timeout_sec=30.0)
        # Proxy settings of the environment are ignored and redirects are not followed, so that the
        # text of documents goes to this address and nowhere else.
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=httpx.Timeout(timeout_sec, connect=10.0),
            trust_env=False,
            follow_redirects=False,
        )

    @classmethod
    def from_env(cls, use_live_llm: bool) -> OntologyAnythingClient | None:
        """None unless `KG_FABRIC_EXTRACTOR=ontology_anything`."""
        choice = os.getenv("KG_FABRIC_EXTRACTOR", "").strip().lower() or "builtin"
        if choice == "builtin":
            return None
        if choice != NAME:
            raise ValueError(f"KG_FABRIC_EXTRACTOR must be 'builtin' or '{NAME}', not '{choice}'")
        url = os.getenv(URL_VARIABLE, "").strip()
        if not url:
            raise ValueError(f"KG_FABRIC_EXTRACTOR={NAME} needs {URL_VARIABLE}, for example http://ontology-anything:8080")
        if not use_live_llm:
            raise ValueError(
                f"KG_FABRIC_EXTRACTOR={NAME} needs KG_FABRIC_USE_LIVE_LLM=true: "
                "the app checks every fact with its own LLM before it accepts it"
            )
        return cls(url, float(os.getenv("KG_FABRIC_ONTOLOGY_ANYTHING_TIMEOUT_SEC", "").strip() or 300))

    def extract(
        self,
        chunk: VectorChunkRecord,
        tbox: EnterpriseCompiledTBox,
        budget: LLMBudget | None = None,
        usage: dict[str, int] | None = None,
    ) -> _LLMStructuredExtractionPayload:
        """The facts of one passage, not checked yet. Raises when there is no complete answer."""
        text, _ = strip_contextual_prefix(chunk.text)
        if not text.strip():
            return _LLMStructuredExtractionPayload()
        schema = ontology_schema(tbox, text)
        if not schema["entity_types"] or not schema["relation_types"]:
            raise OntologyAnythingError("the ontology has no approved classes and relations to extract with")
        answer = self._ask(text, chunk.section_path, schema)
        self._count(answer.meta, chunk, budget, usage)
        if answer.meta.partial:
            raise OntologyAnythingError("ontology-anything could not read all of the passage")
        if answer.meta.provider == "offline":
            raise OntologyAnythingError("ontology-anything runs without a model (provider 'offline')")
        names = {str(e.properties.get("name") or ""): e.type for e in answer.entities}
        return ServicePayload(triples=self._triples(answer), names=names)

    def _ask(self, text: str, title: str, schema: dict[str, Any]) -> _Answer:
        # The service keeps every answer, also an incomplete one, and repeats it for an equal request.
        # The tag makes each request new, so that a retry is a real retry. It comes back in the answer.
        request_id = uuid.uuid4().hex
        types = [*schema["entity_types"], *schema["relation_types"]]
        (text, title, *about), restore = self.masker.hide(text, title, *(t["description"] for t in types))
        for t, description in zip(types, about):
            t["description"] = description
        options = {
            "schema_mode": "strict",
            "output_format": "property_graph",
            "verifier": "exact",
            "ontology_schema": schema,
            "source_tags": {"request": request_id},
            **({"source_title": title} if title else {}),
        }
        self._refuse_public_address()
        try:
            response = self._http.post(
                "/v1/ontology/extract",
                files={"file": ("passage.txt", text.encode("utf-8"), "text/plain; charset=utf-8")},
                data={"options": json.dumps(options, ensure_ascii=False)},
            )
        except httpx.TimeoutException:
            raise OntologyAnythingError("ontology-anything did not answer in time") from None
        except httpx.HTTPError as exc:
            raise OntologyAnythingError(f"ontology-anything cannot be reached ({type(exc).__name__})") from None
        if response.status_code != 200:
            code = re.search(r'"code"\s*:\s*"([A-Z_]{1,40})"', response.text)
            raise OntologyAnythingError(
                f"ontology-anything answered HTTP {response.status_code}"
                f"{f' ({code.group(1)})' if code else ''}. Its log has the details"
            )
        try:
            answer = _Answer.model_validate_json(restore(response.text))
        except ValidationError:
            raise OntologyAnythingError("the answer of ontology-anything is cut off or has an unknown format") from None
        if answer.meta.source_tags.get("request") != request_id:
            raise OntologyAnythingError("ontology-anything answered a different request")
        return answer

    def _refuse_public_address(self) -> None:
        try:
            found = socket.getaddrinfo(self._host, self._port, type=socket.SOCK_STREAM)
        except OSError:
            raise OntologyAnythingError(f"the host name in {URL_VARIABLE} is not known") from None
        for *_, address in found:
            ip = ipaddress.ip_address(str(address[0]).split("%")[0])
            if (getattr(ip, "ipv4_mapped", None) or ip).is_global:
                raise OntologyAnythingError(f"{URL_VARIABLE} is a public address. Documents are only sent to a private one")

    @staticmethod
    def _count(
        meta: _Meta, chunk: VectorChunkRecord, budget: LLMBudget | None, usage: dict[str, int] | None
    ) -> None:
        """One call was reserved before the request. The others are known only now, after they were made."""
        calls = meta.ai_calls or 0
        if usage is not None:
            usage["calls"] += calls
            usage["input_tokens"] += meta.tokens_in or 0
            usage["output_tokens"] += meta.tokens_out or 0
        if budget is not None:
            for left in range(calls - 1, 0, -1):
                if not budget.reserve(LLMStage.EXTRACTION, chunk.domain_tag):
                    logger.warning("ontology-anything made %d LLM calls more than the budget allows", left)
                    break

    @staticmethod
    def _triples(answer: _Answer) -> list[_LLMStructuredTriple]:
        entities = {e.id: e for e in answer.entities}
        out: list[_LLMStructuredTriple] = []

        def add(s_name: Any, s_type: str, relation: str, o_name: Any, o_type: str, quote: str, confidence: float | None, reason: str) -> None:
            out.append(
                ServiceTriple(
                    subject=str(s_name or ""), subject_class=s_type, predicate=relation, object=str(o_name or ""), object_class=o_type,
                    evidence_quote=quote, confidence=min(1.0, max(0.0, 0.9 if confidence is None else confidence)),
                    held_reason=f"ONTOLOGY_ANYTHING:{reason.upper()}" if reason else "",
                )
            )  # fmt: skip

        for r in answer.relations:
            s, o = entities.get(r.source_id), entities.get(r.target_id)
            if s is None or o is None:
                raise OntologyAnythingError("the answer of ontology-anything names an entity that it does not list")
            quote = next((p.evidence for p in r.provenance if p.evidence), "")
            add(s.properties.get("name"), s.type, r.type, o.properties.get("name"), o.type, quote, r.confidence, r.status or "")
        for h in answer.held:
            # Held entities and property values have no place in our held list, which is about relations
            if h.kind == "relation" and h.source_name and h.target_name:
                quote = (h.provenance.evidence if h.provenance else "") or ""
                add(h.source_name, h.source_type or "Entity", h.type, h.target_name, h.target_type or "Entity", quote, h.confidence, h.reason)
        return out
