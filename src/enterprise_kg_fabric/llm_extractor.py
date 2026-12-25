from __future__ import annotations

from dataclasses import replace
from functools import partial
import logging
import os
import re
from typing import Any

from pydantic import BaseModel, Field

from .claim_checker import (
    ChainedClaimChecker,
    Claim,
    ClaimChecker,
    ClaimVerdict,
    LLMClaimChecker,
    RuleClaimChecker,
)
from .llama_index_bridge import LlamaIndexSchemaAndDynamicExtractor
from .llm_budget import LLMBudget, LLMStage
from .models import (
    ChunkExtractionResult,
    EnterpriseCompiledTBox,
    ExtractedEntityMention,
    ExtractedRelationTriple,
    HeldFactRecord,
    VectorChunkRecord,
)
from .provenance_verifier import (
    QuoteProvenanceVerifier,
    build_source_locator_from_chunk_span,
    strip_contextual_prefix,
)

logger = logging.getLogger(__name__)

# Reuse AsyncCircuitBreaker from the user's published `agentic-composite-memory` SDK when installed
try:
    from agentic_memory_sdk.governance import AsyncCircuitBreaker
except ImportError:
    import time

    class AsyncCircuitBreaker:  # type: ignore[no-redef]
        def __init__(self, failure_threshold: int = 5, recovery_timeout_sec: float = 30.0):
            self.failure_threshold = failure_threshold
            self.recovery_timeout_sec = recovery_timeout_sec
            self.failures = 0
            self.opened_at: float | None = None

        @property
        def state(self) -> str:
            if self.opened_at is None:
                return "CLOSED"
            if (time.monotonic() - self.opened_at) >= self.recovery_timeout_sec:
                return "HALF_OPEN"
            return "OPEN"

        def record_success(self) -> None:
            self.failures = 0
            self.opened_at = None

        def record_failure(self) -> None:
            self.failures += 1
            if self.failures >= self.failure_threshold:
                self.opened_at = time.monotonic()


_PLACEHOLDER_NAMES = frozenset(
    "unknown none null n/a na unspecified undefined other various it they this that".split()
)
_PLACEHOLDER_PHRASES = ("not mentioned", "not explicitly", "not specified", "not stated", "not provided", "not applicable")


class ExtractionUnavailableError(RuntimeError):
    """Raised when `use_live_llm=True` and the configured live LLM provider fails or its circuit breaker is open."""


class ExtractionBudgetExhaustedError(RuntimeError):
    """Raised when `LLMBudget` has no remaining extraction slots; leaves the chunk unwatermarked/deferred."""


def _is_grounded_entity_name(name: str, text_lower: str) -> bool:
    """
    Smaller models fill required fields with placeholders ("not explicitly mentioned") or invent
    endpoints. A usable name is short, is not a placeholder, and shares a word with the passage.
    """
    n = name.strip().lower()
    if not n or len(n) > 120 or n in _PLACEHOLDER_NAMES or any(p in n for p in _PLACEHOLDER_PHRASES):
        return False
    return any(w in text_lower for w in re.findall(r"[a-z0-9]{3,}", n)) or n in text_lower


class _LLMStructuredTriple(BaseModel):
    subject: str
    subject_class: str
    predicate: str
    object: str
    object_class: str
    evidence_quote: str = ""
    confidence: float = 0.90
    qualifiers: dict[str, Any] = Field(default_factory=dict)


class _LLMStructuredExtractionPayload(BaseModel):
    triples: list[_LLMStructuredTriple] = Field(default_factory=list)


def _classes_when_turned(
    tbox: EnterpriseCompiledTBox, predicate: str, subject_class: str, object_class: str
) -> tuple[str, str] | None:
    """
    Classes of (new subject, new object) after swapping the ends of a fact, or `None` if the relation
    does not allow it. A model that swapped the names may still have put the classes in the right place.
    """
    rel = tbox.relations.get(predicate)

    def fits(first: str, second: str) -> bool:
        return rel is None or (
            (not rel.domain_classes or tbox.is_a(first, rel.domain_classes))
            and (not rel.range_classes or tbox.is_a(second, rel.range_classes))
        )

    if fits(object_class, subject_class):
        return object_class, subject_class
    return (subject_class, object_class) if fits(subject_class, object_class) else None


class StructuredLLMExtractorAdapter:
    """
    Reuses best-in-class Structured-Output LLM SDKs (`google-genai`, `boto3` Bedrock Converse,
    `openai`) with constrained Pydantic JSON schemas + `AsyncCircuitBreaker` protection,
    and automatically enriches extracted triples with N-ary reified claim qualifiers
    (`condition`, `approved_by`, `negated`).

    Falls back gracefully to `LlamaIndexSchemaAndDynamicExtractor` when no live LLM API key
    is configured or if the circuit breaker opens.
    """

    _COND_QUALIFIER_RE = re.compile(
        r"\b(?:only\s+if|when|if|provided\s+that)\s+([^,.;\n]{4,70})", re.I
    )
    _APPROVER_QUALIFIER_RE = re.compile(
        r"\b(?:approved\s+by|authorized\s+by|signed\s+off\s+by)\s+([A-Za-z0-9_\-\s]{3,40})",
        re.I,
    )

    def __init__(
        self,
        provider: str = "auto",  # "gemini" | "openai" | "anthropic" | "bedrock" | "ollama" | "offline" | "auto"
        model_name: str | None = None,
        use_live_llm: bool = False,
        fallback_extractor: LlamaIndexSchemaAndDynamicExtractor | None = None,
        ollama_base_url: str | None = None,
        ollama_timeout_sec: float = 120.0,
        default_verifier_mode: str | None = None,
        claim_checker: ClaimChecker | None = None,
        extraction_service: Any | None = None,
    ):
        self.provider = provider
        self.claim_checker = claim_checker
        # Reads passages in place of the LLM call (see ontology_anything.py). All checks stay here.
        self.extraction_service = extraction_service
        self.default_verifier_mode = (
            default_verifier_mode or os.environ.get("KG_FABRIC_VERIFIER_MODE", "exact")
        ).strip().lower() or "exact"
        if provider == "anthropic":
            default_model = "claude-haiku-5-5"
        elif provider == "ollama":
            default_model = "qwen3:8b"
        else:
            default_model = "gemini-2.5-flash"
        self.model_name = model_name or os.environ.get("KG_FABRIC_LLM_MODEL", default_model)
        self.api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        self.openai_key = os.environ.get("OPENAI_API_KEY")
        self.openai_base_url = (os.environ.get("OPENAI_BASE_URL") or "").strip() or None
        self.ollama_base_url = (
            ollama_base_url
            or os.environ.get("KG_FABRIC_OLLAMA_URL")
            or os.environ.get("OLLAMA_BASE_URL")
            or os.environ.get("OLLAMA_HOST")
            or "http://127.0.0.1:11434"
        ).rstrip("/")
        if not self.ollama_base_url.startswith(("http://", "https://")):
            self.ollama_base_url = f"http://{self.ollama_base_url}"
        self.ollama_timeout_sec = float(ollama_timeout_sec)
        # Anthropic is used only when asked for by name, so an ANTHROPIC_API_KEY that happens to be
        # in the environment never silently changes which model an "auto" deployment calls.
        self.anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
        self._anthropic: Any = None
        self.llm_usage: dict[str, int] = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        self.use_live_llm = use_live_llm
        self.fallback = fallback_extractor or LlamaIndexSchemaAndDynamicExtractor()
        self.circuit_breaker = AsyncCircuitBreaker(failure_threshold=4, recovery_timeout_sec=30.0)

    @property
    def active_backend(self) -> str:
        if not self.use_live_llm:
            return "deterministic_llamaindex_extractor"
        if self.provider == "ollama":
            return f"ollama:{self.model_name}"
        if self.provider in ("gemini", "auto") and self.api_key:
            return f"google_genai:{self.model_name}"
        if self.provider in ("openai", "auto") and (self.openai_key or self.openai_base_url):
            return f"openai:{self.model_name}"
        if self.provider == "anthropic" and self.anthropic_key:
            return f"anthropic:{self.model_name}"
        if self.provider == "bedrock":
            return f"aws_bedrock:{self.model_name}"
        return "deterministic_llamaindex_extractor"

    @property
    def extraction_backend(self) -> str:
        """What reads the passages: the optional service, or the LLM that also does everything else."""
        if self.use_live_llm and self.extraction_service is not None:
            return str(self.extraction_service.name)
        return self.active_backend

    @classmethod
    def extract_nary_qualifiers(cls, text: str) -> dict[str, Any]:
        """Extracts Zep/Graphiti / HyperGraphRAG style N-ary qualifiers from claim prose."""
        qualifiers: dict[str, Any] = {}
        m_cond = cls._COND_QUALIFIER_RE.search(text)
        if m_cond:
            qualifiers["condition"] = m_cond.group(1).strip()
        m_app = cls._APPROVER_QUALIFIER_RE.search(text)
        if m_app:
            qualifiers["approved_by"] = m_app.group(1).strip().rstrip(".,;:")
        if re.search(r"\b(?:must\s+not|cannot|never|prohibited\s+from|exempt\s+from)\b", text, re.I):
            qualifiers["negated_or_prohibited"] = True
        return qualifiers

    @staticmethod
    def _ontology_brief(
        tbox: EnterpriseCompiledTBox,
        chunk: VectorChunkRecord | None = None,
        max_classes: int = 36,
        max_relations: int = 36,
    ) -> str:
        """
        Classes and predicates with their meaning and the classes each predicate joins.
        When an enterprise TBox exceeds `max_classes`/`max_relations` (e.g. hundreds of warehouse
        tables), scopes the brief to concepts matching the chunk's `domain_tag`, lexical tokens,
        and core domain-agnostic classes so prompts stay bounded and focused.
        """
        from .models import OntologyStatus, domain_matches_filter

        active_classes = [
            (name, c)
            for name, c in sorted(tbox.classes.items())
            if c.status != OntologyStatus.DEPRECATED
        ]
        if len(active_classes) > max_classes and chunk is not None:
            text_low = chunk.text.lower()
            dom_tag = (chunk.domain_tag or "").strip()
            chunk_words = set(re.findall(r"[a-z0-9]{3,}", text_low))

            def _cls_rank(item: tuple[str, Any]) -> tuple[int, int, int, float, str]:
                cname, cdef = item
                dom_hit = int(
                    bool(
                        dom_tag
                        and dom_tag != "general"
                        and cdef.domain_path
                        and (
                            domain_matches_filter(cdef.domain_path, [dom_tag])
                            or domain_matches_filter(dom_tag, [cdef.domain_path])
                        )
                    )
                )
                cls_tokens = set(
                    re.findall(
                        r"[a-z0-9]{3,}",
                        " ".join([cname, *cdef.synonyms, cdef.description[:120]]).lower(),
                    )
                )
                lex_hits = len(cls_tokens & chunk_words)
                is_core_general = int(not cdef.domain_path)
                return (-dom_hit, -lex_hits, -is_core_general, -float(cdef.confidence), cname)

            active_classes = sorted(active_classes, key=_cls_rank)[:max_classes]
            active_classes.sort(key=lambda kv: kv[0])

        selected_cls_names = {name for name, _ in active_classes}
        active_rels = [
            (name, r)
            for name, r in sorted(tbox.relations.items())
            if r.status != OntologyStatus.DEPRECATED
        ]
        if len(active_rels) > max_relations:
            text_low = chunk.text.lower() if chunk is not None else ""
            chunk_words = set(re.findall(r"[a-z0-9]{3,}", text_low))

            def _rel_rank(item: tuple[str, Any]) -> tuple[int, int, int, float, str]:
                rname, rdef = item
                ends = set(rdef.domain_classes) | set(rdef.range_classes)
                endpoint_overlap = sum(1 for c in selected_cls_names if tbox.is_a(c, ends))
                rel_tokens = set(
                    re.findall(r"[a-z0-9]{3,}", f"{rname} {rdef.description[:100]}".lower())
                )
                lex_hits = len(rel_tokens & chunk_words)
                is_core_general = int(not rdef.domain_path)
                return (
                    -endpoint_overlap,
                    -lex_hits,
                    -is_core_general,
                    -float(rdef.confidence),
                    rname,
                )

            active_rels = sorted(active_rels, key=_rel_rank)[:max_relations]
            active_rels.sort(key=lambda kv: kv[0])

        classes = [
            f"- {name}" + (f" (a kind of {c.parent_class})" if c.parent_class else "") + (f": {c.description[:160]}" if c.description else "")
            for name, c in active_classes
        ]
        preds = [
            f"- {name} ({' | '.join(r.domain_classes) or 'any'} -> {' | '.join(r.range_classes) or 'any'})"
            + (f": {r.description[:160]}" if r.description else "")
            for name, r in active_rels
        ]
        return (
            "Allowed Classes:\n" + "\n".join(classes)
            + "\nAllowed Predicates (subject class -> object class):\n" + "\n".join(preds)
            + "\nExtract every fact the text states for these predicates, between every pair of "
            "names it holds for. Write names exactly as they appear in the text, with every word that "
            "belongs to the name ('Policy A-1', not 'A-1') and nothing else: no 'the', no 'every "
            "Friday', no 'the front page of'."
        )

    def _build_extraction_prompt(
        self, chunk: VectorChunkRecord, tbox: EnterpriseCompiledTBox
    ) -> str:
        return (
            "Extract factual knowledge graph triples with optional N-ary qualifiers "
            "(condition, approved_by) strictly using these ontology classes and predicates.\n"
            "For every triple, set `evidence_quote` to the exact verbatim sentence or clause copied "
            "character-for-character from the text that proves the relation.\n"
            "Mind the direction: '<subject> <predicate> <object>' must read as a true sentence. In passive "
            "sentences the doer comes last: 'A is used by B' means that B uses A.\n"
            'Return ONLY valid JSON matching: {"triples": [{"subject": str, "subject_class": str, '
            '"predicate": str, "object": str, "object_class": str, "evidence_quote": str, '
            '"confidence": float, "qualifiers": {}}]}.\n'
            f"{self._ontology_brief(tbox, chunk=chunk)}\n\n"
            f"Text:\n{chunk.text}"
        )

    def _call_gemini_structured(
        self, chunk: VectorChunkRecord, tbox: EnterpriseCompiledTBox
    ) -> _LLMStructuredExtractionPayload:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        resp = client.models.generate_content(
            model=self.model_name,
            contents=self._build_extraction_prompt(chunk, tbox),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_LLMStructuredExtractionPayload,
                temperature=0.0,
            ),
        )
        return _LLMStructuredExtractionPayload.model_validate_json(resp.text or "{}")

    def _call_openai_structured(
        self, chunk: VectorChunkRecord, tbox: EnterpriseCompiledTBox
    ) -> _LLMStructuredExtractionPayload:
        from openai import OpenAI

        client = OpenAI(api_key=self.openai_key or "local", base_url=self.openai_base_url)
        resp = client.chat.completions.create(
            model=self.model_name,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "You are a strict Knowledge Graph triple extractor."},
                {"role": "user", "content": self._build_extraction_prompt(chunk, tbox)},
            ],
        )
        raw = resp.choices[0].message.content or "{}"
        raw = re.sub(r"<think>.*?</think>\s*", "", raw, flags=re.S).strip()
        return _LLMStructuredExtractionPayload.model_validate_json(raw)

    _OLLAMA_EXTRACTION_SCHEMA: dict[str, Any] = {
        "type": "object",
        "properties": {
            "triples": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "subject": {"type": "string"},
                        "subject_class": {"type": "string"},
                        "predicate": {"type": "string"},
                        "object": {"type": "string"},
                        "object_class": {"type": "string"},
                        "evidence_quote": {"type": "string"},
                        "confidence": {"type": "number"},
                    },
                    "required": [
                        "subject",
                        "subject_class",
                        "predicate",
                        "object",
                        "object_class",
                        "evidence_quote",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["triples"],
        "additionalProperties": False,
    }

    def _ollama_chat(
        self, messages: list[dict[str, str]], json_format: dict[str, Any] | str | None
    ) -> tuple[dict[str, Any], bool]:
        """
        One chat call. The second value is True when the prompt or the answer did not fit: Ollama
        drops the start of a long prompt and stops a long answer without reporting an error.
        """
        import httpx

        num_ctx = max(2048, int(os.environ.get("KG_FABRIC_OLLAMA_NUM_CTX", "8192")))
        body: dict[str, Any] = {
            "model": self.model_name,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.0,
                "num_ctx": num_ctx,
                "num_predict": max(1024, num_ctx * 3 // 8),
                "repeat_penalty": 1.05,
            },
            "messages": messages,
        }
        if json_format is not None:
            body["format"] = json_format
        resp = httpx.post(f"{self.ollama_base_url}/api/chat", timeout=self.ollama_timeout_sec, json=body)
        resp.raise_for_status()
        data = resp.json()
        used_in, used_out = int(data.get("prompt_eval_count") or 0), int(data.get("eval_count") or 0)
        self.llm_usage["calls"] += 1
        self.llm_usage["input_tokens"] += used_in
        self.llm_usage["output_tokens"] += used_out
        cut = data.get("done_reason") == "length" or used_in + used_out >= num_ctx
        if cut:
            self.llm_usage["truncated"] = self.llm_usage.get("truncated", 0) + 1
            logger.warning(
                "Ollama cut a request (%d tokens in, %d out, window %d). Raise KG_FABRIC_OLLAMA_NUM_CTX.",
                used_in, used_out, num_ctx,
            )
        return data, cut

    def _call_ollama_structured(
        self, chunk: VectorChunkRecord, tbox: EnterpriseCompiledTBox
    ) -> _LLMStructuredExtractionPayload:
        data, cut = self._ollama_chat(
            [
                {"role": "system", "content": "You are a strict Knowledge Graph triple extractor."},
                {"role": "user", "content": self._build_extraction_prompt(chunk, tbox)},
            ],
            self._OLLAMA_EXTRACTION_SCHEMA,
        )
        if cut:
            raise ValueError("Ollama cut the extraction request or its answer")
        raw = str((data.get("message") or {}).get("content") or "{}").strip()
        raw = re.sub(r"<think>.*?</think>\s*", "", raw, flags=re.S).strip()
        return _LLMStructuredExtractionPayload.model_validate_json(raw)

    def _anthropic_client(self) -> Any:
        if self._anthropic is None:
            import anthropic

            # A key that is not scoped to one workspace must name the workspace on every request.
            workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID", "").strip()
            self._anthropic = anthropic.Anthropic(
                default_headers={"anthropic-workspace-id": workspace} if workspace else None
            )
        return self._anthropic

    def _record_anthropic_usage(self, response: Any) -> None:
        self.llm_usage["calls"] += 1
        self.llm_usage["input_tokens"] += int(response.usage.input_tokens or 0)
        self.llm_usage["output_tokens"] += int(response.usage.output_tokens or 0)

    def _call_anthropic_structured(
        self, chunk: VectorChunkRecord, tbox: EnterpriseCompiledTBox
    ) -> _LLMStructuredExtractionPayload:
        # The ontology (stable across chunks) goes in the system prompt, the chunk in the user turn.
        response = self._anthropic_client().messages.parse(
            model=self.model_name,
            max_tokens=4096,
            system=(
                "Extract factual knowledge graph triples with optional N-ary qualifiers "
                "(condition, approved_by) strictly using these ontology classes and predicates. "
                "Return no triples when the text states no such fact.\n"
                f"{self._ontology_brief(tbox)}"
            ),
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": f"Text:\n{chunk.text}"}],
            output_format=_LLMStructuredExtractionPayload,
        )
        self._record_anthropic_usage(response)
        if response.stop_reason in ("refusal", "max_tokens") or response.parsed_output is None:
            raise RuntimeError(f"Anthropic extraction did not complete (stop_reason={response.stop_reason}).")
        return response.parsed_output

    def _call_bedrock_structured(
        self, chunk: VectorChunkRecord, tbox: EnterpriseCompiledTBox
    ) -> _LLMStructuredExtractionPayload:
        import boto3

        client = boto3.client(
            "bedrock-runtime",
            region_name=os.environ.get("AWS_REGION", "us-east-1"),
        )
        resp = client.converse(
            modelId=self.model_name,
            inferenceConfig={"temperature": 0.0, "maxTokens": 2048},
            messages=[
                {
                    "role": "user",
                    "content": [{"text": self._build_extraction_prompt(chunk, tbox)}],
                }
            ],
        )
        content_blocks = resp.get("output", {}).get("message", {}).get("content", [])
        text = "".join(b.get("text", "") for b in content_blocks if isinstance(b, dict)).strip()
        m = re.search(r"\{.*\}", text, re.S)
        return _LLMStructuredExtractionPayload.model_validate_json(m.group(0) if m else "{}")

    def extract_from_chunk(
        self,
        chunk: VectorChunkRecord,
        tbox: EnterpriseCompiledTBox,
        allow_dynamic_emergent: bool = True,
        verifier_mode: str | None = None,
        budget: LLMBudget | None = None,
    ) -> ChunkExtractionResult:
        eff_verifier = (verifier_mode or self.default_verifier_mode or "exact").strip().lower()
        verifier = QuoteProvenanceVerifier(mode=eff_verifier)
        nary_qualifiers = self.extract_nary_qualifiers(chunk.text)
        base_result: ChunkExtractionResult | None = None

        # Zero-model fast path: files parsed deterministically (Code AST, CSV tables, structured specs)
        # require zero AI model calls!
        if chunk.metadata.get("zero_model_parsed") is True:
            det_only = self.fallback.extract_from_chunk(
                chunk, tbox=tbox, allow_dynamic_emergent=allow_dynamic_emergent
            )
            det_only.acl_groups = list(chunk.acl_groups)
            return det_only

        live_caller = None
        breaker = self.circuit_breaker
        if self.use_live_llm and self.extraction_service is not None:
            live_caller = partial(self.extraction_service.extract, budget=budget, usage=self.llm_usage)
            breaker = self.extraction_service.circuit_breaker
        elif self.use_live_llm:
            if self.provider == "ollama":
                live_caller = self._call_ollama_structured
            elif self.provider in ("gemini", "auto") and self.api_key:
                live_caller = self._call_gemini_structured
            elif self.provider in ("openai", "auto") and (self.openai_key or self.openai_base_url):
                live_caller = self._call_openai_structured
            elif self.provider == "anthropic" and self.anthropic_key:
                live_caller = self._call_anthropic_structured
            elif self.provider == "bedrock":
                live_caller = self._call_bedrock_structured

            if live_caller is None and self.provider != "auto":
                raise ExtractionUnavailableError(
                    f"Live LLM provider '{self.provider}' is unavailable or missing credentials."
                )
        if live_caller is not None and breaker.state == "OPEN":
            raise ExtractionUnavailableError(
                f"Live LLM circuit breaker is OPEN for '{self.extraction_backend}'."
            )

        if live_caller is not None:
            if budget is not None and not budget.reserve(LLMStage.EXTRACTION, chunk.domain_tag):
                raise ExtractionBudgetExhaustedError(
                    f"LLM extraction budget exhausted before chunk '{chunk.chunk_id}'."
                )
            try:
                payload = live_caller(chunk, tbox)
                breaker.record_success()
            except Exception as exc:
                breaker.record_failure()
                raise ExtractionUnavailableError(
                    f"Live LLM extraction failed for chunk '{chunk.chunk_id}' ({self.extraction_backend}): {exc}"
                ) from exc

            entities: list[ExtractedEntityMention] = []
            triples: list[ExtractedRelationTriple] = []
            held_triples: list[HeldFactRecord] = []
            quote_grounded_candidates: list[tuple[Any, str, str, str, Any]] = []
            for t in payload.triples:
                s_cls = tbox.resolve_class(t.subject_class)
                o_cls = tbox.resolve_class(t.object_class)
                pred = tbox.resolve_predicate(t.predicate)
                v_out = verifier.verify_triple(
                    chunk=chunk,
                    subject_name=t.subject,
                    subject_class=s_cls,
                    predicate=pred,
                    object_name=t.object,
                    object_class=o_cls,
                    evidence_quote=t.evidence_quote,
                    tbox=tbox,
                    allow_dynamic_emergent=allow_dynamic_emergent,
                    is_deterministic=False,
                )
                if held_reason := getattr(t, "held_reason", ""):  # the extraction service did not trust it
                    v_out = replace(v_out, verified=False, hold_reason=held_reason)
                if not v_out.verified:
                    held_triples.append(
                        verifier.build_held_record(
                            chunk=chunk,
                            subject_name=t.subject,
                            subject_class=s_cls,
                            predicate=pred,
                            object_name=t.object,
                            object_class=o_cls,
                            evidence_quote=t.evidence_quote,
                            confidence=t.confidence,
                            verifier_mode=eff_verifier,
                            outcome=v_out,
                        )
                    )
                    continue
                quote_grounded_candidates.append((t, s_cls, pred, o_cls, v_out))

            if quote_grounded_candidates:
                check_refused = check_failed = False

                def _budgeted_claim_gen(
                    prompt: str,
                    system_prompt: str = "",
                    *,
                    json_format: dict[str, Any] | str | None = None,
                ) -> str | None:
                    nonlocal check_refused, check_failed
                    if budget is not None and not budget.reserve(LLMStage.CLAIM_CHECK, chunk.domain_tag):
                        check_refused = True
                        return None
                    import inspect as _insp

                    takes_format = "json_format" in _insp.signature(self.generate_text_sync).parameters
                    try:
                        raw = (
                            self.generate_text_sync(prompt, system_prompt, json_format=json_format)
                            if json_format is not None and takes_format
                            else self.generate_text_sync(prompt, system_prompt)
                        )
                    except Exception:
                        check_failed = True
                        raise
                    check_failed = check_failed or not raw
                    return raw

                eff_checker: ClaimChecker = self.claim_checker or ChainedClaimChecker(
                    rule_checker=RuleClaimChecker(),
                    llm_checker=LLMClaimChecker(_budgeted_claim_gen),
                )
                def _check(candidates: list[Any]) -> list[ClaimVerdict]:
                    found = eff_checker.check_batch(
                        [
                            Claim(
                                subject=t.subject,
                                predicate=pred,
                                predicate_description=(
                                    tbox.relations[pred].description if pred in tbox.relations else pred
                                ),
                                object=t.object,
                                quote=v_out.matched_quote or t.evidence_quote,
                            )
                            for (t, _s_cls, pred, _o_cls, v_out) in candidates
                        ]
                    )
                    if len(found) != len(candidates):
                        return [ClaimVerdict.UNCLEAR] * len(candidates)
                    return found

                verdicts = _check(quote_grounded_candidates)
                # Models often swap the two ends of a fact. A refused fact is checked the other way
                # round, and it replaces the first one only if it passes every question itself.
                turned: list[tuple[int, Any]] = []
                for i, verdict in enumerate(verdicts):
                    t, s_cls, pred, o_cls, v_out = quote_grounded_candidates[i]
                    ends = _classes_when_turned(tbox, pred, s_cls, o_cls)
                    if verdict == ClaimVerdict.CONTRADICTS and ends is not None:
                        flipped = t.model_copy(update={"subject": t.object, "object": t.subject})
                        turned.append((i, (flipped, ends[0], pred, ends[1], v_out)))
                if turned and not (check_refused or check_failed):
                    for (i, candidate), verdict in zip(turned, _check([c for _, c in turned])):
                        if verdict == ClaimVerdict.SUPPORTS:
                            quote_grounded_candidates[i] = candidate
                            verdicts[i] = verdict
                # A fact nobody checked is not an unclear fact. Leave the chunk for the next build.
                if check_refused:
                    raise ExtractionBudgetExhaustedError(
                        f"LLM budget ran out while checking claims of chunk '{chunk.chunk_id}'."
                    )
                if check_failed:
                    raise ExtractionUnavailableError(
                        f"No answer while checking claims of chunk '{chunk.chunk_id}'."
                    )
                for (t, s_cls, pred, o_cls, v_out), verdict in zip(
                    quote_grounded_candidates, verdicts
                ):
                    if verdict != ClaimVerdict.SUPPORTS:
                        reason = (
                            "CLAIM_CONTRADICTED"
                            if verdict == ClaimVerdict.CONTRADICTS
                            else "CLAIM_UNCLEAR"
                        )
                        held_triples.append(
                            verifier.build_held_record(
                                chunk=chunk,
                                subject_name=t.subject,
                                subject_class=s_cls,
                                predicate=pred,
                                object_name=t.object,
                                object_class=o_cls,
                                evidence_quote=t.evidence_quote,
                                confidence=t.confidence,
                                verifier_mode=eff_verifier,
                                outcome=replace(v_out, verified=False, hold_reason=reason),
                            )
                        )
                        continue
                    entities.append(
                        ExtractedEntityMention(
                            surface_name=t.subject,
                            proposed_class=s_cls,
                            confidence=t.confidence,
                            is_novel_class=(s_cls not in tbox.classes),
                            source_locator=v_out.locator,
                        )
                    )
                    entities.append(
                        ExtractedEntityMention(
                            surface_name=t.object,
                            proposed_class=o_cls,
                            confidence=t.confidence,
                            is_novel_class=(o_cls not in tbox.classes),
                            source_locator=v_out.locator,
                        )
                    )
                    merged_q = {**nary_qualifiers, **t.qualifiers}
                    if v_out.locator is not None:
                        merged_q["source_locator"] = v_out.locator.model_dump(exclude_none=True)
                    triples.append(
                        ExtractedRelationTriple(
                            subject_name=t.subject,
                            subject_class=s_cls,
                            predicate=pred,
                            object_name=t.object,
                            object_class=o_cls,
                            evidence_snippet=(v_out.matched_quote or chunk.text)[:300],
                            confidence=t.confidence,
                            qualifiers=merged_q,
                            is_novel_predicate=(pred not in tbox.relations),
                            source_locator=v_out.locator,
                        )
                    )
            base_result = ChunkExtractionResult(
                chunk_id=chunk.chunk_id,
                kb_id=chunk.kb_id,
                acl_groups=list(chunk.acl_groups),
                entities=entities,
                triples=triples,
                held_triples=held_triples,
            )
            if chunk.metadata.get("structured_entities") or chunk.metadata.get("structured_triples"):
                det = self.fallback.extract_from_chunk(
                    chunk.model_copy(update={"text": ""}),
                    tbox=tbox,
                    allow_dynamic_emergent=allow_dynamic_emergent,
                )
                base_result.entities = [*det.entities, *base_result.entities]
                base_result.triples = [*det.triples, *base_result.triples]

        if base_result is None:
            base_result = self.fallback.extract_from_chunk(
                chunk, tbox=tbox, allow_dynamic_emergent=allow_dynamic_emergent
            )
            base_result.acl_groups = list(chunk.acl_groups)
            body_text, _ = strip_contextual_prefix(chunk.text)
            for tr in base_result.triples:
                if tr.source_locator is None and body_text:
                    idx = body_text.find(tr.evidence_snippet[:80]) if tr.evidence_snippet else -1
                    s0 = max(0, idx)
                    s1 = min(len(body_text), s0 + max(len(tr.evidence_snippet), 1))
                    tr.source_locator = build_source_locator_from_chunk_span(chunk, body_text, s0, s1)
                if tr.source_locator is not None:
                    tr.qualifiers = {
                        **nary_qualifiers,
                        "source_locator": tr.source_locator.model_dump(exclude_none=True),
                        **tr.qualifiers,
                    }
                elif nary_qualifiers:
                    tr.qualifiers = {**nary_qualifiers, **tr.qualifiers}

        return base_result

    def generate_text_sync(
        self,
        prompt: str,
        system_prompt: str = "",
        *,
        json_format: dict[str, Any] | str | None = None,
    ) -> str | None:
        """
        Shared live LLM text-generation primitive (Ollama / Gemini / OpenAI / Anthropic / Bedrock)
        used for optional grounded answer synthesis, LLM-assisted ontology induction, steward
        comment revision, and LLM text-to-OpenCypher. When `json_format` is set (`"json"` or a
        JSON Schema dict), grammar-constrained JSON output is enabled on providers that support it.
        """
        if not self.use_live_llm or self.circuit_breaker.state == "OPEN":
            return None
        try:
            if self.provider == "ollama":
                msgs: list[dict[str, str]] = []
                if system_prompt:
                    msgs.append({"role": "system", "content": system_prompt})
                msgs.append({"role": "user", "content": prompt})
                data, cut = self._ollama_chat(msgs, json_format)
                self.circuit_breaker.record_success()
                if cut and json_format is not None:
                    return None  # half a JSON document is not an answer
                content = str((data.get("message") or {}).get("content") or "").strip()
                content = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.S).strip()
                return content or None
            if self.provider in ("gemini", "auto") and self.api_key:
                from google import genai

                client = genai.Client(api_key=self.api_key)
                full_prompt = f"{system_prompt}\n\n{prompt}".strip() if system_prompt else prompt
                g_cfg: dict[str, Any] = {"temperature": 0.0}
                if json_format is not None:
                    g_cfg["response_mime_type"] = "application/json"
                resp = client.models.generate_content(
                    model=self.model_name,
                    contents=full_prompt,
                    config=g_cfg,
                )
                self.circuit_breaker.record_success()
                return (getattr(resp, "text", None) or "").strip() or None
            if self.provider in ("openai", "auto") and (self.openai_key or self.openai_base_url):
                from openai import OpenAI

                client = OpenAI(api_key=self.openai_key or "local", base_url=self.openai_base_url)
                msgs = []
                if system_prompt:
                    msgs.append({"role": "system", "content": system_prompt})
                msgs.append({"role": "user", "content": prompt})
                oa_kwargs: dict[str, Any] = {}
                if json_format is not None:
                    oa_kwargs["response_format"] = {"type": "json_object"}
                resp = client.chat.completions.create(
                    model=self.model_name,
                    temperature=0.0,
                    messages=msgs,
                    **oa_kwargs,
                )
                self.circuit_breaker.record_success()
                out = (resp.choices[0].message.content or "").strip()
                out = re.sub(r"<think>.*?</think>\s*", "", out, flags=re.S).strip()
                return out or None
            if self.provider == "anthropic" and self.anthropic_key:
                kwargs: dict[str, Any] = {"system": system_prompt} if system_prompt else {}
                response = self._anthropic_client().messages.create(
                    model=self.model_name,
                    max_tokens=8000,
                    messages=[{"role": "user", "content": prompt}],
                    **kwargs,
                )
                self._record_anthropic_usage(response)
                self.circuit_breaker.record_success()
                if response.stop_reason == "refusal":
                    return None
                return "".join(b.text for b in response.content if b.type == "text").strip() or None
            if self.provider == "bedrock":
                import boto3

                client = boto3.client(
                    "bedrock-runtime",
                    region_name=os.environ.get("AWS_REGION", "us-east-1"),
                )
                full_prompt = f"{system_prompt}\n\n{prompt}".strip() if system_prompt else prompt
                resp = client.converse(
                    modelId=self.model_name,
                    inferenceConfig={"temperature": 0.0, "maxTokens": 1024},
                    messages=[{"role": "user", "content": [{"text": full_prompt}]}],
                )
                blocks = resp.get("output", {}).get("message", {}).get("content", [])
                self.circuit_breaker.record_success()
                return "".join(b.get("text", "") for b in blocks if isinstance(b, dict)).strip() or None
        except Exception:
            self.circuit_breaker.record_failure()
        return None

    async def generate_text_async(
        self,
        prompt: str,
        system_prompt: str = "",
        *,
        json_format: dict[str, Any] | str | None = None,
    ) -> str | None:
        """Non-blocking wrapper around `generate_text_sync` so FastAPI/Uvicorn never stalls."""
        import asyncio
        import inspect

        if not self.use_live_llm:
            return None
        if (
            json_format is not None
            and "json_format" in inspect.signature(self.generate_text_sync).parameters
        ):
            return await asyncio.to_thread(
                lambda: self.generate_text_sync(prompt, system_prompt, json_format=json_format)
            )
        return await asyncio.to_thread(self.generate_text_sync, prompt, system_prompt)

    def _call_extract_sync(
        self,
        chunk: VectorChunkRecord,
        tbox: EnterpriseCompiledTBox,
        allow_dynamic_emergent: bool = True,
        verifier_mode: str | None = None,
        budget: LLMBudget | None = None,
    ) -> ChunkExtractionResult:
        import inspect

        params = inspect.signature(self.extract_from_chunk).parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        call_kwargs: dict[str, Any] = {
            "tbox": tbox,
            "allow_dynamic_emergent": allow_dynamic_emergent,
        }
        if "verifier_mode" in params or has_varkw:
            call_kwargs["verifier_mode"] = verifier_mode
        if budget is not None and ("budget" in params or has_varkw):
            call_kwargs["budget"] = budget
        return self.extract_from_chunk(chunk, **call_kwargs)

    async def extract_from_chunk_async(
        self,
        chunk: VectorChunkRecord,
        tbox: EnterpriseCompiledTBox,
        allow_dynamic_emergent: bool = True,
        verifier_mode: str | None = None,
        budget: LLMBudget | None = None,
    ) -> ChunkExtractionResult:
        import asyncio

        if self.use_live_llm and chunk.metadata.get("zero_model_parsed") is not True:
            return await asyncio.to_thread(
                self._call_extract_sync,
                chunk,
                tbox,
                allow_dynamic_emergent,
                verifier_mode,
                budget,
            )
        return self._call_extract_sync(
            chunk,
            tbox=tbox,
            allow_dynamic_emergent=allow_dynamic_emergent,
            verifier_mode=verifier_mode,
            budget=budget,
        )

    async def extract_batch_async(
        self,
        chunks: list[VectorChunkRecord],
        tbox: EnterpriseCompiledTBox,
        max_concurrency: int = 8,
        allow_dynamic_emergent: bool = True,
        verifier_mode: str | None = None,
        budget: LLMBudget | None = None,
    ) -> list[tuple[VectorChunkRecord, ChunkExtractionResult | Exception]]:
        """
        Bounded-concurrency non-blocking chunk extraction (`asyncio.Semaphore` + `asyncio.to_thread`).
        Returns per-chunk `(chunk, result_or_exception)` preserving input order so DLQ fault isolation
        remains exact even when concurrent live LLM calls fail individually.
        """
        import asyncio

        if not chunks:
            return []
        if not self.use_live_llm:
            results: list[tuple[VectorChunkRecord, ChunkExtractionResult | Exception]] = []
            for chk in chunks:
                try:
                    res = self._call_extract_sync(
                        chk,
                        tbox=tbox,
                        allow_dynamic_emergent=allow_dynamic_emergent,
                        verifier_mode=verifier_mode,
                        budget=budget,
                    )
                    results.append((chk, res))
                except Exception as exc:
                    results.append((chk, exc))
            return results

        sem = asyncio.Semaphore(max(1, max_concurrency))

        async def _run_one(
            chk: VectorChunkRecord,
        ) -> tuple[VectorChunkRecord, ChunkExtractionResult | Exception]:
            async with sem:
                try:
                    res = await self.extract_from_chunk_async(
                        chk,
                        tbox=tbox,
                        allow_dynamic_emergent=allow_dynamic_emergent,
                        verifier_mode=verifier_mode,
                        budget=budget,
                    )
                    return chk, res
                except Exception as exc:
                    return chk, exc

        return list(await asyncio.gather(*[_run_one(c) for c in chunks]))
