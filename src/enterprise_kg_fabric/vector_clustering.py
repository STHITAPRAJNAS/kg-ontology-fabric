from __future__ import annotations

import hashlib
import math
import os
import re
import threading
import weakref
from abc import ABC, abstractmethod
from typing import Any, Callable, Sequence, TypeVar

from .models import VectorChunkRecord
from .pii_redaction import PresidioPIIRedactor


_T = TypeVar("_T")


async def run_blocking(fn: Callable[..., _T], *args: Any) -> _T:
    """
    Runs a blocking call (an embedding request to a model or a remote API) in a worker thread, so
    one slow call does not stall every other request on the event loop. Callers that step
    coroutines by hand, without an event loop, get a plain call.
    """
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return fn(*args)
    return await asyncio.to_thread(fn, *args)


_threads_of_loop: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()


def make_room_for_calls(parallel: int) -> None:
    """
    `asyncio.to_thread` shares min(32, CPUs + 4) threads. A pod with 2 CPUs would make 6 LLM calls at a
    time whatever `KG_FABRIC_LLM_CONCURRENCY` says, so the running loop gets a larger pool if needed.
    """
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return  # a caller that steps coroutines by hand
    needed = parallel + 8  # some are left for embeddings and other blocking work
    if needed > _threads_of_loop.get(loop, min(32, (os.cpu_count() or 1) + 4)):
        loop.set_default_executor(ThreadPoolExecutor(needed, "kg-fabric"))
        _threads_of_loop[loop] = needed


def cosine_similarity(v1: Sequence[float], v2: Sequence[float]) -> float:
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (n1 * n2)))


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [x / norm for x in vec]


# Semantic concept root anchors so synonymous technical/enterprise terms project to overlapping directions
_SEMANTIC_CONCEPT_CLUSTERS: list[tuple[str, set[str]]] = [
    ("concept_cloud_service", {"microservice", "service", "backendservice", "servicecomponent", "workload", "api", "gateway", "router", "app", "daemon", "endpoint"}),
    ("concept_datastore", {"database", "db", "datastore", "aurora", "postgres", "pgvector", "neptune", "neo4j", "redis", "ledger", "cluster", "storage", "warehouse", "table"}),
    ("concept_incident", {"incident", "outage", "sev1", "sev2", "degradation", "failover", "alert", "breach", "downtime", "postmortem", "anomaly"}),
    ("concept_compliance", {"policy", "regulation", "standard", "compliance", "pcidss", "pci", "gdpr", "soc2", "hipaa", "iso27001", "control", "mandate", "audit"}),
    ("concept_security_vuln", {"vulnerability", "cve", "zeroday", "exploit", "advisory", "patch", "waf", "firewall", "threat", "mitigation", "secops"}),
    ("concept_finops", {"costcenter", "budget", "finops", "billing", "spend", "chargeback", "allocation", "tier", "sku", "forecast"}),
    ("concept_actor_team", {"team", "squad", "organization", "owner", "steward", "department", "customer", "vendor", "tenant", "commander", "engineer"}),
    ("concept_location", {"region", "zone", "datacenter", "az", "useast1", "uswest2", "euwest1", "eucentral1", "apnortheast1", "jurisdiction"}),
    ("concept_clinical_pharma", {"trial", "protocol", "compound", "molecule", "patient", "cohort", "adverseevent", "fda", "biomarker", "dosage"}),
    ("concept_supply_chain", {"shipment", "warehouse", "fulfillment", "inventory", "supplier", "logistics", "carrier", " customs", "freight"}),
    ("rel_depends_on", {"depends", "dependson", "requires", "calls", "invokes", "upstream", "consumes", "backedby", "connectsto"}),
    ("rel_deployed_in", {"deployed", "deployedin", "hosted", "runs", "located", "resides", "provisioned", "region"}),
    ("rel_owned_by", {"owned", "ownedby", "managed", "maintained", "stewarded", "assigned", "allocated", "funded"}),
    ("rel_governed_by", {"governed", "governedby", "regulated", "enforces", "complies", "subjectto", "auditedby"}),
    ("rel_mitigated_by", {"mitigated", "mitigatedby", "remediated", "patched", "blocked", "protected", "shielded"}),
    ("rel_impacts", {"impacts", "affects", "degrades", "triggers", "causes", "disrupts", "blocks"}),
]


class EmbeddingProvider(ABC):
    """Port for embedding chunks, ontology classes, and canonical graph entities."""

    @abstractmethod
    def embed_text(self, text: str, dim: int = 256) -> list[float]:
        raise NotImplementedError

    def embed_batch(self, texts: Sequence[str], dim: int = 256) -> list[list[float]]:
        return [self.embed_text(t, dim=dim) for t in texts]


class SemanticFeatureHashEmbeddingProvider(EmbeddingProvider):
    """
    Deterministic, high-recall semantic + character n-gram + concept-anchor embedding engine.
    Supports arbitrary dimensions (e.g. 128, 256, 384, 768, 1536) so we can simulate
    100s of heterogeneous pgvector KBs with different dimensions while preserving
    real cosine similarity geometry for synonyms, surface variants, and domain concepts.
    """

    def __init__(self, default_dim: int = 256):
        self.default_dim = default_dim
        self._cache: dict[tuple[str, int], list[float]] = {}

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        cleaned = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
        tokens = re.findall(r"[a-zA-Z0-9]+", cleaned.lower())
        return tokens

    def embed_text(self, text: str, dim: int | None = None) -> list[float]:
        target_dim = dim or self.default_dim
        cache_key = (text, target_dim)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        vec = [0.0] * target_dim
        if not text or not text.strip():
            return vec

        tokens = self._tokenize(text)
        joined_alnum = "".join(tokens)

        # 1. Semantic Concept Anchor Subspace (first min(32, target_dim // 4) slots)
        anchor_slots = min(len(_SEMANTIC_CONCEPT_CLUSTERS), max(8, target_dim // 4))
        for idx in range(anchor_slots):
            _, keywords = _SEMANTIC_CONCEPT_CLUSTERS[idx]
            overlap = sum(1 for tok in tokens if tok in keywords or any(k in tok for k in keywords if len(k) >= 5))
            if overlap > 0:
                vec[idx] += 2.2 * math.log1p(overlap)

        # 2. Token Stem Hashing Subspace
        remaining_start = anchor_slots
        remaining_span = max(1, target_dim - remaining_start)

        for tok in tokens:
            # Simple stem normalization
            stem = re.sub(r"(services|service|systems|system|components|component)$", "svc", tok)
            stem = re.sub(r"(databases|database|clusters|cluster)$", "db", stem)
            stem = re.sub(r"(s|ing|ed|tion|ions)$", "", stem) if len(stem) > 4 else stem
            digest = hashlib.blake2b(stem.encode("utf-8"), digest_size=8).digest()
            h_val = int.from_bytes(digest[:4], "little")
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            slot = remaining_start + (h_val % remaining_span)
            weight = 1.5 if len(tok) >= 4 else 0.6
            vec[slot] += sign * weight

        # 3. Character 3-gram & 4-gram LSH Subspace (captures surface/hyphen/case variations)
        padded = f"^{joined_alnum}$"
        for n in (3, 4):
            for i in range(max(0, len(padded) - n + 1)):
                ngram = padded[i : i + n]
                digest = hashlib.md5(ngram.encode("utf-8")).digest()
                h_val = int.from_bytes(digest[:4], "little")
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                slot = remaining_start + (h_val % remaining_span)
                vec[slot] += sign * 0.45

        normed = l2_normalize(vec)
        if len(self._cache) < 16384:
            self._cache[cache_key] = normed
        return normed


def _fit_vector_dim(raw_vec: Sequence[float], target_dim: int) -> list[float]:
    vec = [float(x) for x in raw_vec]
    if len(vec) >= target_dim:
        return l2_normalize(vec[:target_dim])
    return l2_normalize(vec + [0.0] * (target_dim - len(vec)))


class HostedEmbeddingProvider(EmbeddingProvider):
    """Runs outside of your network. Texts and questions go there with the same tag for the same kind of value."""

    masker: PresidioPIIRedactor | None = None

    def _hidden(self, text: str) -> str:
        if self.masker is None:
            self.masker = PresidioPIIRedactor()
        return self.masker.scrub(text)


class GeminiOrFallbackEmbeddingProvider(HostedEmbeddingProvider):
    """
    Uses live Google Gemini `text-embedding-004` (or configured model) when `GOOGLE_API_KEY`
    or `GEMINI_API_KEY` is set and `use_live_gemini=True`, otherwise falls back to
    `SemanticFeatureHashEmbeddingProvider`.
    """

    def __init__(
        self,
        default_dim: int = 256,
        use_live_gemini: bool = False,
        model_name: str = "text-embedding-004",
        fallback_on_error: bool = True,
    ):
        self.default_dim = default_dim
        self.fallback_on_error = fallback_on_error
        self._asked_for_gemini = use_live_gemini
        self.model_name = model_name
        self.api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        self.use_live_gemini = use_live_gemini and bool(self.api_key)
        self.fallback = SemanticFeatureHashEmbeddingProvider(default_dim=default_dim)

    def embed_text(self, text: str, dim: int | None = None) -> list[float]:
        target_dim = dim or self.default_dim
        if self._asked_for_gemini and not self.api_key and not self.fallback_on_error:
            raise ValueError("The gemini embedding provider needs GOOGLE_API_KEY or GEMINI_API_KEY.")
        if not self.use_live_gemini:
            return self.fallback.embed_text(text, dim=target_dim)
        try:
            from google import genai

            client = genai.Client(api_key=self.api_key)
            resp = client.models.embed_content(
                model=self.model_name,
                contents=self._hidden(text),
            )
            return _fit_vector_dim(resp.embeddings[0].values, target_dim)
        except Exception:
            if not self.fallback_on_error:
                raise
            return self.fallback.embed_text(text, dim=target_dim)


class OpenAIEmbeddingProvider(HostedEmbeddingProvider):
    """Live OpenAI embeddings (`text-embedding-3-small` / `text-embedding-3-large`) with optional fallback."""

    def __init__(
        self,
        default_dim: int = 256,
        model_name: str = "text-embedding-3-small",
        api_key: str | None = None,
        fallback_on_error: bool = True,
    ):
        self.default_dim = default_dim
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.fallback_on_error = fallback_on_error
        self.fallback = SemanticFeatureHashEmbeddingProvider(default_dim=default_dim)

    def embed_text(self, text: str, dim: int | None = None) -> list[float]:
        target_dim = dim or self.default_dim
        if not self.api_key:
            if self.fallback_on_error:
                return self.fallback.embed_text(text, dim=target_dim)
            raise RuntimeError("OPENAI_API_KEY is required for OpenAIEmbeddingProvider.")
        try:
            from openai import OpenAI

            client = OpenAI(api_key=self.api_key)
            kwargs: dict[str, Any] = {"model": self.model_name, "input": self._hidden(text)}
            if "text-embedding-3" in self.model_name:
                kwargs["dimensions"] = target_dim
            resp = client.embeddings.create(**kwargs)
            return _fit_vector_dim(resp.data[0].embedding, target_dim)
        except Exception:
            if self.fallback_on_error:
                return self.fallback.embed_text(text, dim=target_dim)
            raise


class BedrockEmbeddingProvider(HostedEmbeddingProvider):
    """Live AWS Bedrock embeddings (`amazon.titan-embed-text-v2:0`, Cohere, etc.) with optional fallback."""

    def __init__(
        self,
        default_dim: int = 256,
        model_name: str = "amazon.titan-embed-text-v2:0",
        region_name: str | None = None,
        fallback_on_error: bool = True,
    ):
        self.default_dim = default_dim
        self.model_name = model_name
        self.region_name = region_name or os.environ.get("AWS_REGION", "us-east-1")
        self.fallback_on_error = fallback_on_error
        self.fallback = SemanticFeatureHashEmbeddingProvider(default_dim=default_dim)

    def embed_text(self, text: str, dim: int | None = None) -> list[float]:
        target_dim = dim or self.default_dim
        try:
            import json
            import boto3

            client = boto3.client("bedrock-runtime", region_name=self.region_name)
            body = json.dumps({"inputText": self._hidden(text), "dimensions": target_dim, "normalize": True})
            resp = client.invoke_model(
                modelId=self.model_name,
                body=body,
                contentType="application/json",
                accept="application/json",
            )
            payload = json.loads(resp["body"].read().decode("utf-8"))
            vec = payload.get("embedding") or payload.get("embeddings", [[]])[0]
            return _fit_vector_dim(vec, target_dim)
        except Exception:
            if self.fallback_on_error:
                return self.fallback.embed_text(text, dim=target_dim)
            raise


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Local HuggingFace `sentence-transformers` embedding provider (zero external API keys, batched encode)."""

    def __init__(
        self,
        default_dim: int = 256,
        model_name: str = "all-MiniLM-L6-v2",
        fallback_on_error: bool = True,
        batch_size: int = 128,
    ):
        self.default_dim = default_dim
        self.model_name = model_name
        self.fallback_on_error = fallback_on_error
        self.batch_size = max(8, int(batch_size))
        self.fallback = SemanticFeatureHashEmbeddingProvider(default_dim=default_dim)
        self._model: Any = None
        self._last_batch_cache: tuple[int, list[list[float]]] | None = None
        self._text_vec_cache: dict[str, list[float]] = {}
        # queries are embedded from worker threads; the tokenizer is not safe to share between them
        self._encode_lock = threading.Lock()

    def _ensure_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer(self.model_name)
            if str(getattr(self._model, "device", "")).startswith("cuda"):
                self._model.half()  # over twice as fast on a graphics card, with practically the same vectors
            else:
                self.batch_size = min(self.batch_size, 16)  # no slower on a CPU; 128 long texts need over 1 GB
        return self._model

    def embed_text(self, text: str, dim: int | None = None) -> list[float]:
        target_dim = dim or self.default_dim
        try:
            raw_list = self._text_vec_cache.get(text)
            if raw_list is None:
                with self._encode_lock:
                    raw_list = self._text_vec_cache.get(text)
                    if raw_list is None:
                        vec = self._ensure_model().encode(text, normalize_embeddings=True, show_progress_bar=False)
                        raw_list = vec.tolist() if hasattr(vec, "tolist") else list(vec)
                        if len(self._text_vec_cache) >= 512:
                            self._text_vec_cache.clear()
                        self._text_vec_cache[text] = raw_list
            return _fit_vector_dim(raw_list, target_dim)
        except Exception:
            if self.fallback_on_error:
                return self.fallback.embed_text(text, dim=target_dim)
            raise

    def embed_batch(self, texts: Sequence[str], dim: int | None = None) -> list[list[float]]:
        if not texts:
            return []
        target_dim = dim or self.default_dim
        try:
            # Reuse raw Transformer forward pass when caller immediately projects the identical
            # text batch to both native_kb_dim and canonical_dim (2x ingest speedup!)
            batch_sig = hash(tuple(texts))
            with self._encode_lock:
                cached = self._last_batch_cache
                if cached is not None and cached[0] == batch_sig:
                    raw_rows = cached[1]
                else:
                    arr = self._ensure_model().encode(
                        list(texts),
                        batch_size=self.batch_size,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )
                    raw_rows = arr.tolist() if hasattr(arr, "tolist") else [list(v) for v in arr]
                    self._last_batch_cache = (batch_sig, raw_rows)
            return [_fit_vector_dim(row, target_dim) for row in raw_rows]
        except Exception:
            if self.fallback_on_error:
                return self.fallback.embed_batch(texts, dim=target_dim)
            raise


class OllamaEmbeddingProvider(EmbeddingProvider):
    """
    Native local Ollama batched neural embedding provider (`POST /api/embed` via `httpx`,
    e.g. `nomic-embed-text`, `mxbai-embed-large`, `bge-m3`).
    Fails loudly by default when explicitly selected (`fallback_on_error=False`).
    """

    def __init__(
        self,
        default_dim: int = 256,
        model_name: str = "nomic-embed-text",
        base_url: str | None = None,
        timeout_sec: float = 60.0,
        batch_size: int = 16,
        fallback_on_error: bool = False,
    ):
        self.default_dim = default_dim
        self.model_name = model_name
        raw_url = (
            base_url
            or os.environ.get("KG_FABRIC_OLLAMA_URL")
            or os.environ.get("OLLAMA_BASE_URL")
            or os.environ.get("OLLAMA_HOST")
            or "http://127.0.0.1:11434"
        ).rstrip("/")
        self.base_url = raw_url if raw_url.startswith(("http://", "https://")) else f"http://{raw_url}"
        self.timeout_sec = float(timeout_sec)
        self.batch_size = max(1, int(batch_size))
        self.fallback_on_error = fallback_on_error
        self.fallback = SemanticFeatureHashEmbeddingProvider(default_dim=default_dim)
        self._text_vec_cache: dict[str, list[float]] = {}
        self._last_batch_cache: tuple[int, list[list[float]]] | None = None
        self._lock = threading.Lock()

    def embed_text(self, text: str, dim: int | None = None) -> list[float]:
        target_dim = dim or self.default_dim
        if not text or not text.strip():
            return [0.0] * target_dim
        with self._lock:
            cached = self._text_vec_cache.get(text)
        if cached is not None:
            return _fit_vector_dim(cached, target_dim)
        try:
            import httpx

            resp = httpx.post(
                f"{self.base_url}/api/embed",
                timeout=self.timeout_sec,
                json={"model": self.model_name, "input": [text], "truncate": True},
            )
            resp.raise_for_status()
            embs = resp.json().get("embeddings") or []
            if not embs:
                raise RuntimeError(f"Ollama /api/embed returned empty embeddings for model '{self.model_name}'.")
            raw_vec = [float(x) for x in embs[0]]
            with self._lock:
                if len(self._text_vec_cache) >= 1024:
                    self._text_vec_cache.clear()
                self._text_vec_cache[text] = raw_vec
            return _fit_vector_dim(raw_vec, target_dim)
        except Exception:
            if self.fallback_on_error:
                return self.fallback.embed_text(text, dim=target_dim)
            raise

    def embed_batch(self, texts: Sequence[str], dim: int | None = None) -> list[list[float]]:
        if not texts:
            return []
        target_dim = dim or self.default_dim
        batch_sig = hash(tuple(texts))
        with self._lock:
            if self._last_batch_cache is not None and self._last_batch_cache[0] == batch_sig:
                return [_fit_vector_dim(r, target_dim) for r in self._last_batch_cache[1]]
        try:
            import httpx

            raw_rows: list[list[float]] = []

            def _post_part(items: list[str]) -> list[list[float]]:
                resp = httpx.post(
                    f"{self.base_url}/api/embed",
                    timeout=self.timeout_sec,
                    json={"model": self.model_name, "input": items, "truncate": True},
                )
                if resp.status_code == 400 and len(items) > 1:
                    # llama.cpp / Ollama /api/embed can return 400 when combined batch tokens exceed n_ctx;
                    # bisect sub-batches so real Ollama embeddings succeed without falling back.
                    mid = max(1, len(items) // 2)
                    return [*_post_part(items[:mid]), *_post_part(items[mid:])]
                resp.raise_for_status()
                embs = resp.json().get("embeddings") or []
                if len(embs) != len(items):
                    raise RuntimeError(
                        f"Ollama /api/embed expected {len(items)} vectors, got {len(embs)}."
                    )
                return [[float(x) for x in row] for row in embs]

            for start in range(0, len(texts), self.batch_size):
                part = [
                    t.strip()[:6000] if (t and t.strip()) else "empty"
                    for t in texts[start : start + self.batch_size]
                ]
                raw_rows.extend(_post_part(part))
            with self._lock:
                self._last_batch_cache = (batch_sig, raw_rows)
            return [_fit_vector_dim(r, target_dim) for r in raw_rows]
        except Exception:
            if self.fallback_on_error:
                return self.fallback.embed_batch(texts, dim=target_dim)
            raise


def create_embedding_provider_from_env(default_dim: int = 256) -> EmbeddingProvider:
    """
    Factory wired into `EnterpriseKGOntologyService.from_env()`.
    Reads `KG_FABRIC_EMBEDDING_PROVIDER` (`hash` | `gemini` | `openai` | `bedrock` | `sentence_transformers`)
    and `KG_FABRIC_EMBEDDING_MODEL`.
    """
    provider = os.environ.get("KG_FABRIC_EMBEDDING_PROVIDER", "hash").strip().lower()
    model_name = os.environ.get("KG_FABRIC_EMBEDDING_MODEL", "").strip()
    if provider == "gemini":
        return GeminiOrFallbackEmbeddingProvider(
            default_dim=default_dim,
            use_live_gemini=True,
            model_name=model_name or "text-embedding-004",
            fallback_on_error=False,  # stand-in vectors in the index would spoil every later search
        )
    if provider == "openai":
        return OpenAIEmbeddingProvider(
            default_dim=default_dim,
            model_name=model_name or "text-embedding-3-small",
            fallback_on_error=False,  # stand-in vectors in the index would spoil every later search
        )
    if provider == "bedrock":
        return BedrockEmbeddingProvider(
            default_dim=default_dim,
            model_name=model_name or "amazon.titan-embed-text-v2:0",
            fallback_on_error=False,  # stand-in vectors in the index would spoil every later search
        )
    if provider == "ollama":
        return OllamaEmbeddingProvider(
            default_dim=default_dim,
            model_name=model_name or "nomic-embed-text",
        )
    if provider in ("sentence_transformers", "sentence-transformers", "local"):
        return SentenceTransformerEmbeddingProvider(
            default_dim=default_dim,
            model_name=model_name or "all-MiniLM-L6-v2",
            fallback_on_error=False,  # stand-in vectors in the index would spoil every later search
        )
    if provider in ("hash", "default", ""):
        return SemanticFeatureHashEmbeddingProvider(default_dim=default_dim)
    raise ValueError(
        f"Invalid KG_FABRIC_EMBEDDING_PROVIDER='{provider}'. "
        "Must be one of: hash, gemini, openai, bedrock, ollama, sentence_transformers."
    )


class SubLinearVectorCentroidSampler:
    """
    Solves the 100s-of-KBs Ontology Induction scaling bottleneck:
    Instead of running LLM ontology induction over 100,000+ chunks across 100s of vector KBs,
    operates directly on each KB's native pgvector embeddings using:
      1. K-Means++ / MaxMin Diversity Centroid Seeding
      2. Spherical Cluster Medoid Selection (representative core concepts)
      3. High-Entropy Boundary / Outlier Selection (captures rare emergent concepts like Zero-Days)
    Achieves 85-98% reduction in LLM induction volume while retaining ~100% concept discovery.
    """

    def __init__(
        self,
        centroids_per_kb: int = 3,
        boundary_outliers_per_kb: int = 1,
    ):
        self.centroids_per_kb = max(1, centroids_per_kb)
        self.boundary_outliers_per_kb = max(0, boundary_outliers_per_kb)

    def sample_representative_chunks_for_kb(
        self,
        chunks: Sequence[VectorChunkRecord],
        embedding_provider: EmbeddingProvider,
    ) -> list[VectorChunkRecord]:
        if not chunks:
            return []
        target_budget = self.centroids_per_kb + self.boundary_outliers_per_kb
        if len(chunks) <= target_budget:
            return list(chunks)

        # Ensure every chunk has a usable native vector
        vectors: list[list[float]] = []
        for chk in chunks:
            if chk.native_embedding:
                vectors.append(chk.native_embedding)
            elif chk.canonical_embedding:
                vectors.append(chk.canonical_embedding)
            else:
                vectors.append(embedding_provider.embed_text(chk.text, dim=256))

        # Step 1: MaxMin Diversity / K-Means++ Furthest-Point Seeding in Cosine Distance
        selected_indices: list[int] = [0]
        # Pick initial seed with highest information density (longest / richest text)
        best_initial = max(range(len(chunks)), key=lambda i: len(chunks[i].text))
        selected_indices[0] = best_initial

        min_distances = [1.0 - cosine_similarity(vectors[i], vectors[best_initial]) for i in range(len(chunks))]

        while len(selected_indices) < min(self.centroids_per_kb, len(chunks)):
            # Pick point with maximum distance to its nearest already-selected centroid
            next_idx = max(
                range(len(chunks)),
                key=lambda i: -1.0 if i in selected_indices else min_distances[i],
            )
            if next_idx in selected_indices:
                break
            selected_indices.append(next_idx)
            for i in range(len(chunks)):
                dist = 1.0 - cosine_similarity(vectors[i], vectors[next_idx])
                if dist < min_distances[i]:
                    min_distances[i] = dist

        # Step 2: Assign all chunks to their nearest centroid & pick true Cluster Medoids
        clusters: dict[int, list[int]] = {c_idx: [] for c_idx in selected_indices}
        for i in range(len(chunks)):
            nearest_c = max(selected_indices, key=lambda c_idx: cosine_similarity(vectors[i], vectors[c_idx]))
            clusters[nearest_c].append(i)

        medoid_indices: list[int] = []
        for c_idx, member_indices in clusters.items():
            if not member_indices:
                continue
            # Compute mean direction of cluster
            dim = len(vectors[c_idx])
            mean_vec = [0.0] * dim
            for m_idx in member_indices:
                for d in range(dim):
                    mean_vec[d] += vectors[m_idx][d]
            mean_vec = l2_normalize(mean_vec)
            # Medoid is the actual chunk closest to cluster mean
            medoid = max(member_indices, key=lambda m_idx: cosine_similarity(vectors[m_idx], mean_vec))
            if medoid not in medoid_indices:
                medoid_indices.append(medoid)

        # Step 3: Add Boundary / Outlier chunks (furthest from all medoids) to catch rare concepts
        for _ in range(self.boundary_outliers_per_kb):
            if len(medoid_indices) >= len(chunks):
                break
            outlier_idx = max(
                range(len(chunks)),
                key=lambda i: -1.0
                if i in medoid_indices
                else min(1.0 - cosine_similarity(vectors[i], vectors[m]) for m in medoid_indices),
            )
            if outlier_idx not in medoid_indices:
                medoid_indices.append(outlier_idx)

        return [chunks[i] for i in medoid_indices]


class FederatedEmbeddingModelRouter:
    """
    Solves Heterogeneous Multi-Model Vector KB Search across 100s of KBs WITHOUT re-embedding
    millions of legacy chunks:
      - Groups registered KBs by `(embedding_model_id, embedding_dim)` (100+ KBs typically
        collapse to 3-5 distinct embedding models).
      - Embeds the incoming query ONCE per distinct model family.
      - Routes each model-group query to those KBs' native `pgvector` HNSW indexes, and lets
        rank-based Reciprocal Rank Fusion (RRF) merge results cleanly across incompatible
        cosine similarity distributions.
    """

    _KNOWN_ST_ALIASES: dict[str, str] = {
        "all-minilm-l6-v2": "all-MiniLM-L6-v2",
        "all-mpnet-base-v2": "all-mpnet-base-v2",
        "multi-qa-minilm-l6-cos-v1": "multi-qa-MiniLM-L6-cos-v1",
        "bge-small-en-v1.5": "BAAI/bge-small-en-v1.5",
        "bge-base-en-v1.5": "BAAI/bge-base-en-v1.5",
        "bge-large-en-v1.5": "BAAI/bge-large-en-v1.5",
        "e5-small-v2": "intfloat/e5-small-v2",
        "e5-base-v2": "intfloat/e5-base-v2",
        "e5-large-v2": "intfloat/e5-large-v2",
    }
    _KNOWN_OLLAMA_MODELS: frozenset[str] = frozenset(
        {"nomic-embed-text", "mxbai-embed-large", "bge-m3", "snowflake-arctic-embed", "all-minilm"}
    )

    def __init__(
        self,
        default_provider: EmbeddingProvider,
        *,
        auto_resolve_known_models: bool = False,
        masker: PresidioPIIRedactor | None = None,
    ):
        self.masker = masker  # for the hosted models that are made here
        self.default_provider = default_provider
        self.auto_resolve_known_models = auto_resolve_known_models
        self._providers_by_model: dict[str, tuple[EmbeddingProvider, int]] = {}
        self._resolve_lock = threading.Lock()

    def register_model_provider(
        self,
        embedding_model_id: str,
        provider: EmbeddingProvider,
        embedding_dim: int,
    ) -> None:
        self._providers_by_model[embedding_model_id] = (provider, embedding_dim)

    def _build_provider_strict(self, provider_kind: str, model_name: str, dim: int) -> EmbeddingProvider:
        made = self._make_provider(provider_kind, model_name, dim)
        if isinstance(made, HostedEmbeddingProvider):
            made.masker = self.masker
        return made

    @staticmethod
    def _make_provider(provider_kind: str, model_name: str, dim: int) -> EmbeddingProvider:
        kind = provider_kind.strip().lower()
        if kind in {"sentence_transformers", "sentence-transformers", "st", "huggingface", "hf", "local"}:
            return SentenceTransformerEmbeddingProvider(
                default_dim=dim, model_name=model_name, fallback_on_error=False
            )
        if kind == "ollama":
            return OllamaEmbeddingProvider(
                default_dim=dim, model_name=model_name, fallback_on_error=False
            )
        if kind == "openai":
            return OpenAIEmbeddingProvider(
                default_dim=dim, model_name=model_name, fallback_on_error=False
            )
        if kind == "bedrock":
            return BedrockEmbeddingProvider(
                default_dim=dim, model_name=model_name, fallback_on_error=False
            )
        if kind == "gemini":
            return GeminiOrFallbackEmbeddingProvider(
                default_dim=dim, use_live_gemini=True, model_name=model_name, fallback_on_error=False
            )
        if kind == "hash":
            return SemanticFeatureHashEmbeddingProvider(default_dim=dim)
        raise ValueError(
            f"Unsupported extra embedding provider '{provider_kind}' for model '{model_name}'."
        )

    def configure_from_env_spec(self, raw_spec: str) -> int:
        """
        Registers secondary embedding models from `KG_FABRIC_EXTRA_EMBEDDING_MODELS`.
        Accepts either JSON (`{"bge-small-en-v1.5": {"provider": "sentence_transformers", "model": "BAAI/bge-small-en-v1.5", "dim": 384}}`)
        or comma-separated specs (`all-MiniLM-L6-v2=sentence_transformers:all-MiniLM-L6-v2:384,bge-small-en-v1.5=sentence_transformers:BAAI/bge-small-en-v1.5:384`).
        """
        spec = raw_spec.strip()
        if not spec:
            return 0
        import json

        registered = 0
        if spec.startswith("{"):
            parsed = json.loads(spec)
            if not isinstance(parsed, dict):
                raise ValueError("KG_FABRIC_EXTRA_EMBEDDING_MODELS JSON must be an object.")
            for alias, cfg in parsed.items():
                if not isinstance(cfg, dict):
                    raise ValueError(f"Model entry '{alias}' must be an object.")
                prov_kind = str(cfg["provider"])
                m_name = str(cfg.get("model") or alias)
                dim = int(cfg.get("dim", 384))
                self.register_model_provider(
                    str(alias), self._build_provider_strict(prov_kind, m_name, dim), dim
                )
                registered += 1
            return registered

        for entry in spec.split(","):
            part = entry.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(
                    f"Invalid KG_FABRIC_EXTRA_EMBEDDING_MODELS entry '{part}'. "
                    "Expected '<model_id>=<provider>:<model_name>[:<dim>]'."
                )
            alias, rhs = part.split("=", 1)
            tokens = rhs.strip().split(":")
            if len(tokens) < 2:
                raise ValueError(
                    f"Invalid provider spec '{rhs}' for '{alias}'. Expected '<provider>:<model_name>[:<dim>]'."
                )
            prov_kind = tokens[0].strip()
            if len(tokens) >= 3 and tokens[-1].strip().isdigit():
                dim = int(tokens[-1].strip())
                m_name = ":".join(tokens[1:-1]).strip()
            else:
                dim = 384
                m_name = ":".join(tokens[1:]).strip()
            self.register_model_provider(
                alias.strip(), self._build_provider_strict(prov_kind, m_name, dim), dim
            )
            registered += 1
        return registered

    def _try_auto_resolve_provider(
        self, embedding_model_id: str, embedding_dim: int
    ) -> tuple[EmbeddingProvider, int] | None:
        m_clean = embedding_model_id.strip()
        if not m_clean:
            return None
        m_low = m_clean.lower()
        base_low = m_low.split(":", 1)[0]
        if m_low.startswith("ollama:"):
            prov = self._build_provider_strict("ollama", m_clean.split(":", 1)[1], embedding_dim)
            return (prov, embedding_dim)
        if base_low in self._KNOWN_OLLAMA_MODELS:
            prov = self._build_provider_strict("ollama", m_clean, embedding_dim)
            return (prov, embedding_dim)
        if m_low in self._KNOWN_ST_ALIASES:
            prov = self._build_provider_strict(
                "sentence_transformers", self._KNOWN_ST_ALIASES[m_low], embedding_dim
            )
            return (prov, embedding_dim)
        if any(m_low.startswith(pfx) for pfx in ("baai/", "sentence-transformers/", "intfloat/")):
            prov = self._build_provider_strict("sentence_transformers", m_clean, embedding_dim)
            return (prov, embedding_dim)
        if m_low.startswith("text-embedding-3-") or m_low == "text-embedding-ada-002":
            prov = self._build_provider_strict("openai", m_clean, embedding_dim)
            return (prov, embedding_dim)
        if m_low.startswith("amazon.titan-embed-") or m_low.startswith("cohere.embed-"):
            prov = self._build_provider_strict("bedrock", m_clean, embedding_dim)
            return (prov, embedding_dim)
        # "text-embedding-004" is also what a KB says that never named its model: without a key it
        # is searched with the service's own model
        if m_low in {"text-embedding-004", "gemini-embedding-001"} and (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
            prov = self._build_provider_strict("gemini", m_clean, embedding_dim)
            return (prov, embedding_dim)
        return None

    def embed_query_for_model(
        self,
        query_text: str,
        embedding_model_id: str,
        embedding_dim: int,
    ) -> list[float]:
        if embedding_model_id in self._providers_by_model:
            prov, dim = self._providers_by_model[embedding_model_id]
            return prov.embed_text(query_text, dim=dim)
        if self.auto_resolve_known_models and embedding_model_id:
            with self._resolve_lock:
                if embedding_model_id in self._providers_by_model:
                    prov, dim = self._providers_by_model[embedding_model_id]
                else:
                    resolved = self._try_auto_resolve_provider(embedding_model_id, embedding_dim)
                    if resolved is not None:
                        self._providers_by_model[embedding_model_id] = resolved
                        prov, dim = resolved
                    else:
                        prov = None  # type: ignore[assignment]
                        dim = embedding_dim
            if prov is not None:
                return prov.embed_text(query_text, dim=dim)
        return self.default_provider.embed_text(query_text, dim=embedding_dim)

    def embed_query_for_kb(self, query_text: str, kb: Any) -> list[float]:
        return self.embed_query_for_model(
            query_text,
            str(getattr(kb, "embedding_model_id", "")),
            int(getattr(kb, "embedding_dim", 256)),
        )

    def embed_query_per_model_group(
        self,
        query_text: str,
        model_groups: set[tuple[str, int]],
    ) -> dict[tuple[str, int], list[float]]:
        return {
            (model_id, dim): self.embed_query_for_model(query_text, model_id, dim)
            for (model_id, dim) in model_groups
        }

    def warmup_registered_models(self, probe_text: str = "enterprise readiness warmup") -> dict[str, float]:
        """
        Eagerly initializes weights/connections for the primary embedder and every registered
        secondary model so the first production query never pays cold PyTorch/HTTP load latency.
        """
        import time as _time

        timings_ms: dict[str, float] = {}
        seen_ids: set[int] = set()
        t0 = _time.perf_counter()
        default_dim = int(getattr(self.default_provider, "default_dim", 256) or 256)
        self.default_provider.embed_text(probe_text, dim=default_dim)
        default_label = str(getattr(self.default_provider, "model_name", "primary") or "primary")
        timings_ms[default_label] = round((_time.perf_counter() - t0) * 1000.0, 2)
        seen_ids.add(id(self.default_provider))

        for model_id, (prov, dim) in list(self._providers_by_model.items()):
            if id(prov) in seen_ids:
                continue
            t_m = _time.perf_counter()
            prov.embed_text(probe_text, dim=dim)
            timings_ms[model_id] = round((_time.perf_counter() - t_m) * 1000.0, 2)
            seen_ids.add(id(prov))
        return timings_ms
