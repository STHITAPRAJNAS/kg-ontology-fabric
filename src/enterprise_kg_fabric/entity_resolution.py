from __future__ import annotations

import re
from typing import Sequence

from .models import (
    ChunkExtractionResult,
    EnterpriseCompiledTBox,
    ExtractedEntityMention,
    KGEntityNode,
    KGRelationEdge,
    OntologyStatus,
    UpperOntologyCategory,
    utc_now_iso,
)
from .vector_clustering import EmbeddingProvider, cosine_similarity


class SiblingCollisionGuard:
    """
    Prevents catastrophic false entity merges across 100s of KBs when two distinct
    entities have very high embedding cosine similarity (>0.95) but differ in:
      - Numeric identifiers / ordinals (e.g. `payment-router-01` vs `payment-router-02`, `CC-104` vs `CC-209`)
      - Cloud regions / zones (e.g. `us-east-1` vs `us-east-2` vs `eu-central-1`)
      - Environments (e.g. `prod` vs `staging` vs `canary` vs `dev`)
      - Version numbers (e.g. `PCI-DSS-3.2` vs `PCI-DSS-4.0`)
    """

    _REGION_RE = re.compile(r"\b(us|eu|ap|sa|ca|me|af)\-(east|west|central|north|south|northeast|southeast)\-\d\b", re.I)
    _ENV_TOKENS = {"prod", "production", "staging", "stage", "dev", "canary", "sandbox", "dr"}
    _NUMBER_SEQ_RE = re.compile(r"\d+(?:\.\d+)?")
    _DOTTED_FQN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)+$")

    @classmethod
    def extract_numbers(cls, text: str) -> list[str]:
        # Normalize leading zeros on pure integers ("01" -> "1") so "Router 1" and "router-01" CAN merge,
        # while "router-01" ("1") and "router-02" ("2") CANNOT merge.
        raw_nums = cls._NUMBER_SEQ_RE.findall(text)
        normalized: list[str] = []
        for n in raw_nums:
            if "." in n:
                normalized.append(n)
            else:
                normalized.append(str(int(n)))
        return normalized

    @classmethod
    def extract_regions(cls, text: str) -> set[str]:
        return {m.group(0).lower() for m in cls._REGION_RE.finditer(text)}

    @classmethod
    def extract_envs(cls, text: str) -> set[str]:
        tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        envs = tokens.intersection(cls._ENV_TOKENS)
        if "production" in envs:
            envs.discard("production")
            envs.add("prod")
        if "stage" in envs:
            envs.discard("stage")
            envs.add("staging")
        return envs

    @classmethod
    def can_merge(cls, name_a: str, name_b: str) -> tuple[bool, str]:
        nums_a = cls.extract_numbers(name_a)
        nums_b = cls.extract_numbers(name_b)
        if nums_a != nums_b and (nums_a or nums_b):
            return False, f"Numeric identifier mismatch: {nums_a} vs {nums_b}"

        regs_a = cls.extract_regions(name_a)
        regs_b = cls.extract_regions(name_b)
        if regs_a and regs_b and regs_a != regs_b:
            return False, f"Region mismatch: {regs_a} vs {regs_b}"

        envs_a = cls.extract_envs(name_a)
        envs_b = cls.extract_envs(name_b)
        if envs_a and envs_b and envs_a != envs_b:
            return False, f"Environment mismatch: {envs_a} vs {envs_b}"

        # Distinct dotted namespaces/FQNs (e.g. `sales.gold.customers.customer_id` vs
        # `treasury.gold.customers.customer_id`) are separate physical assets, never synonyms.
        a_clean, b_clean = name_a.strip(), name_b.strip()
        if (
            cls._DOTTED_FQN_RE.match(a_clean)
            and cls._DOTTED_FQN_RE.match(b_clean)
            and a_clean.lower() != b_clean.lower()
        ):
            return False, f"Distinct qualified identifier mismatch: {a_clean} vs {b_clean}"

        return True, "OK"


class CrossKBEntityResolver:
    """
    Resolves entity mentions and relationship triples extracted across 100s of KBs
    into canonical `KGEntityNode`s and bi-temporal `KGRelationEdge`s.
    """

    _NOISE_SUFFIX_WORDS = {"service", "microservice", "cluster", "database", "db", "system", "workload", "standard"}
    _EXACT_IDENTITY_CLASSES = frozenset(
        {"DataCatalog", "DataSchema", "DataTable", "DataColumn", "DataContract"}
    )

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        entity_similarity_threshold: float = 0.86,
        canonical_embedding_dim: int = 256,
    ):
        self.embedding_provider = embedding_provider
        self.similarity_threshold = entity_similarity_threshold
        self.canonical_embedding_dim = canonical_embedding_dim

    @classmethod
    def normalize_entity_slug(cls, surface_name: str) -> str:
        # Convert camelCase and separators into normalized tokens
        s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", surface_name.strip())
        tokens = re.findall(r"[a-zA-Z0-9]+", s.lower())
        # Normalize integer tokens ("01" -> "01" kept consistent, strip trailing generic noise words if core tokens exist)
        core_tokens = [t for t in tokens if t not in cls._NOISE_SUFFIX_WORDS]
        if not core_tokens:
            core_tokens = tokens
        return "_".join(core_tokens)

    @classmethod
    def token_set(cls, surface_name: str) -> set[str]:
        s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", surface_name.strip())
        tokens = set(re.findall(r"[a-z0-9]+", s.lower()))
        core = tokens - cls._NOISE_SUFFIX_WORDS
        return core if core else tokens

    def resolve_extractions(
        self,
        extractions: Sequence[ChunkExtractionResult],
        tbox: EnterpriseCompiledTBox,
        existing_entities: dict[str, KGEntityNode] | None = None,
    ) -> tuple[dict[str, KGEntityNode], list[KGRelationEdge], int, int]:
        """
        Returns:
          - canonical_entities_by_id
          - resolved_edges
          - cross_kb_merged_entity_count
          - sibling_collisions_prevented_count
        """
        canonical_entities: dict[str, KGEntityNode] = (
            dict(existing_entities) if existing_entities else {}
        )
        surface_to_entity_id: dict[str, str] = {}
        slug_to_entity_id: dict[str, str] = {}
        # Token-inverted blocking index: `(ontology_class, token) -> list[entity_id]`
        # Reduces candidate comparison from O(N^2) to O(N) while preserving 100% identical
        # Jaccard >= 0.5 merges and sibling-collision guards!
        class_token_to_eids: dict[tuple[str, str], list[str]] = {}
        ent_tokens_cache: dict[str, set[str]] = {}

        def _index_entity_tokens(eid: str, ent: KGEntityNode) -> None:
            toks = self.token_set(ent.canonical_name)
            ent_tokens_cache[eid] = toks
            for tok in toks:
                bucket = class_token_to_eids.setdefault((ent.ontology_class, tok), [])
                if eid not in bucket:
                    bucket.append(eid)

        for eid, ent in canonical_entities.items():
            slug_key = f"{ent.upper_category.value}::{self.normalize_entity_slug(ent.canonical_name)}"
            slug_to_entity_id[slug_key] = eid
            surface_to_entity_id[f"{ent.upper_category.value}::{ent.canonical_name.lower()}"] = eid
            for alias in ent.aliases:
                surface_to_entity_id[f"{ent.upper_category.value}::{alias.lower()}"] = eid
            _index_entity_tokens(eid, ent)

        # Pre-compute batched embeddings for all unique `(canon_cls, surface_name)` mentions
        unique_mention_keys: list[tuple[str, str]] = []
        seen_mkeys: set[tuple[str, str]] = set()
        for chunk_res in extractions:
            for m in chunk_res.entities:
                c_cls = tbox.resolve_class(m.proposed_class)
                mk = (c_cls, m.surface_name)
                if mk not in seen_mkeys:
                    seen_mkeys.add(mk)
                    unique_mention_keys.append(mk)
            for tr in chunk_res.triples:
                for p_cls, s_name in (
                    (tr.subject_class, tr.subject_name),
                    (tr.object_class, tr.object_name),
                ):
                    c_cls = tbox.resolve_class(p_cls)
                    mk = (c_cls, s_name)
                    if mk not in seen_mkeys:
                        seen_mkeys.add(mk)
                        unique_mention_keys.append(mk)

        precomputed_vecs: dict[tuple[str, str], list[float]] = {}
        if unique_mention_keys:
            batch_vecs = self.embedding_provider.embed_batch(
                [f"{c_cls} {s_name}" for c_cls, s_name in unique_mention_keys],
                dim=self.canonical_embedding_dim,
            )
            precomputed_vecs = dict(zip(unique_mention_keys, batch_vecs))

        sibling_collisions_prevented = 0

        def _resolve_or_create_entity(
            mention: ExtractedEntityMention,
            kb_id: str,
            chunk_id: str,
            acl_groups: list[str] | None = None,
        ) -> KGEntityNode:
            nonlocal sibling_collisions_prevented
            chunk_acls = list(acl_groups) if acl_groups else ["public"]

            canon_cls = tbox.resolve_class(mention.proposed_class)
            cls_def = tbox.classes.get(canon_cls)
            upper_cat = (
                cls_def.upper_category
                if cls_def is not None
                else (mention.upper_category or UpperOntologyCategory.SYSTEM_OR_ASSET)
            )
            gov_bucket = (
                cls_def.status
                if cls_def is not None
                else OntologyStatus.QUARANTINED_CANDIDATE
            )

            exact_key = f"{upper_cat.value}::{mention.surface_name.lower()}"
            if exact_key in surface_to_entity_id:
                target_ent = canonical_entities[surface_to_entity_id[exact_key]]
                self._merge_provenance_into_entity(target_ent, mention, kb_id, chunk_id, chunk_acls)
                return target_ent

            slug = self.normalize_entity_slug(mention.surface_name)
            slug_key = f"{upper_cat.value}::{slug}"
            if slug_key in slug_to_entity_id:
                candidate_ent = canonical_entities[slug_to_entity_id[slug_key]]
                can_merge, _ = SiblingCollisionGuard.can_merge(
                    candidate_ent.canonical_name, mention.surface_name
                )
                if can_merge:
                    surface_to_entity_id[exact_key] = candidate_ent.entity_id
                    self._merge_provenance_into_entity(candidate_ent, mention, kb_id, chunk_id, chunk_acls)
                    return candidate_ent
                else:
                    sibling_collisions_prevented += 1

            mention_vec = precomputed_vecs.get((canon_cls, mention.surface_name)) or self.embedding_provider.embed_text(
                f"{canon_cls} {mention.surface_name}", dim=self.canonical_embedding_dim
            )
            mention_tokens = self.token_set(mention.surface_name)

            # Physical catalog & contract assets are keyed by their exact identifier/FQN;
            # skip fuzzy token/embedding merging across distinct tables, columns, or contracts.
            candidate_eids: list[str] = []
            if canon_cls not in self._EXACT_IDENTITY_CLASSES:
                seen_cands: set[str] = set()
                for tok in mention_tokens:
                    for cand_eid in class_token_to_eids.get((canon_cls, tok), ()):
                        if cand_eid not in seen_cands:
                            seen_cands.add(cand_eid)
                            candidate_eids.append(cand_eid)

            best_match: KGEntityNode | None = None
            best_score = 0.0

            for cand_eid in candidate_eids:
                existing_ent = canonical_entities[cand_eid]
                sim = cosine_similarity(mention_vec, existing_ent.embedding)
                ex_tokens = ent_tokens_cache.get(cand_eid) or self.token_set(existing_ent.canonical_name)
                union_len = len(mention_tokens | ex_tokens)
                jaccard = len(mention_tokens & ex_tokens) / union_len if union_len > 0 else 0.0
                combined_score = 0.55 * sim + 0.45 * jaccard

                if combined_score >= 0.72 or sim >= self.similarity_threshold:
                    can_merge, _ = SiblingCollisionGuard.can_merge(
                        existing_ent.canonical_name, mention.surface_name
                    )
                    if not can_merge:
                        sibling_collisions_prevented += 1
                        continue
                    if combined_score > best_score and jaccard >= 0.5:
                        best_score = combined_score
                        best_match = existing_ent

            if best_match is not None:
                surface_to_entity_id[exact_key] = best_match.entity_id
                slug_to_entity_id[slug_key] = best_match.entity_id
                self._merge_provenance_into_entity(best_match, mention, kb_id, chunk_id, chunk_acls)
                return best_match

            entity_id = f"ent::{tbox.tenant_id}::{canon_cls.lower()}::{slug}"
            raw_dom = str(mention.attributes.get("domain_path") or (cls_def.domain_path if cls_def else "") or "")
            new_node = KGEntityNode(
                entity_id=entity_id,
                tenant_id=tbox.tenant_id,
                canonical_name=mention.surface_name,
                ontology_class=canon_cls,
                upper_category=upper_cat,
                domain_path=raw_dom,
                aliases=[mention.surface_name],
                summary=mention.summary,
                properties=dict(mention.attributes),
                source_kb_ids=[kb_id],
                source_chunk_ids=[chunk_id],
                acl_groups=list(chunk_acls),
                mention_count=1,
                confidence=mention.confidence,
                governance_bucket=gov_bucket,
                embedding=mention_vec,
            )
            canonical_entities[entity_id] = new_node
            surface_to_entity_id[exact_key] = entity_id
            slug_to_entity_id[slug_key] = entity_id
            _index_entity_tokens(entity_id, new_node)
            return new_node

        # Pass 1: Resolve all entity mentions across all extracted chunks
        for chunk_res in extractions:
            for ent_mention in chunk_res.entities:
                _resolve_or_create_entity(
                    ent_mention, chunk_res.kb_id, chunk_res.chunk_id, chunk_res.acl_groups
                )

        # Pass 2: Resolve all relationship triples using canonical entity IDs
        edges_by_signature: dict[str, KGRelationEdge] = {}
        for chunk_res in extractions:
            for triple in chunk_res.triples:
                subj_node = _resolve_or_create_entity(
                    ExtractedEntityMention(
                        surface_name=triple.subject_name,
                        proposed_class=triple.subject_class,
                        confidence=triple.confidence,
                    ),
                    chunk_res.kb_id,
                    chunk_res.chunk_id,
                    chunk_res.acl_groups,
                )
                obj_node = _resolve_or_create_entity(
                    ExtractedEntityMention(
                        surface_name=triple.object_name,
                        proposed_class=triple.object_class,
                        confidence=triple.confidence,
                    ),
                    chunk_res.kb_id,
                    chunk_res.chunk_id,
                    chunk_res.acl_groups,
                )
                canon_pred = tbox.resolve_predicate(triple.predicate)
                rel_def = tbox.relations.get(canon_pred)
                is_func = rel_def.is_functional if rel_def is not None else False
                gov_bucket = (
                    rel_def.status
                    if (
                        rel_def is not None
                        and subj_node.governance_bucket == OntologyStatus.APPROVED
                        and obj_node.governance_bucket == OntologyStatus.APPROVED
                    )
                    else OntologyStatus.QUARANTINED_CANDIDATE
                )

                edge_sig = f"{subj_node.entity_id}--{canon_pred}-->{obj_node.entity_id}"
                if edge_sig not in edges_by_signature:
                    edges_by_signature[edge_sig] = KGRelationEdge(
                        edge_id=f"edge::{subj_node.entity_id}::{canon_pred}::{obj_node.entity_id}",
                        tenant_id=tbox.tenant_id,
                        source_entity_id=subj_node.entity_id,
                        target_entity_id=obj_node.entity_id,
                        predicate=canon_pred,
                        is_functional=is_func,
                        confidence=triple.confidence,
                        t_valid=triple.t_valid,
                        t_invalid="ACTIVE",
                        source_kb_ids=[chunk_res.kb_id],
                        source_chunk_ids=[chunk_res.chunk_id],
                        evidence_snippets=[triple.evidence_snippet] if triple.evidence_snippet else [],
                        qualifiers=dict(triple.qualifiers),
                        acl_groups=list(chunk_res.acl_groups),
                        governance_bucket=gov_bucket,
                    )
                else:
                    existing_edge = edges_by_signature[edge_sig]
                    if chunk_res.kb_id not in existing_edge.source_kb_ids:
                        existing_edge.source_kb_ids.append(chunk_res.kb_id)
                    if chunk_res.chunk_id not in existing_edge.source_chunk_ids:
                        existing_edge.source_chunk_ids.append(chunk_res.chunk_id)
                    for acl in chunk_res.acl_groups:
                        if acl not in existing_edge.acl_groups:
                            existing_edge.acl_groups.append(acl)
                    if triple.qualifiers:
                        existing_edge.qualifiers.update(triple.qualifiers)
                    if (
                        triple.evidence_snippet
                        and triple.evidence_snippet not in existing_edge.evidence_snippets
                    ):
                        existing_edge.evidence_snippets.append(triple.evidence_snippet)
                    existing_edge.confidence = max(existing_edge.confidence, triple.confidence)
                    if triple.t_valid > existing_edge.t_valid:
                        existing_edge.t_valid = triple.t_valid

        cross_kb_merged_count = sum(
            1 for e in canonical_entities.values() if len(e.source_kb_ids) >= 2
        )
        return (
            canonical_entities,
            list(edges_by_signature.values()),
            cross_kb_merged_count,
            sibling_collisions_prevented,
        )

    @staticmethod
    def _merge_provenance_into_entity(
        entity: KGEntityNode,
        mention: ExtractedEntityMention,
        kb_id: str,
        chunk_id: str,
        acl_groups: list[str] | None = None,
    ) -> None:
        if mention.surface_name not in entity.aliases:
            entity.aliases.append(mention.surface_name)
        # Prefer compact hyphenated technical identifier as canonical_name when merging spaced surface variants
        if " " in entity.canonical_name and " " not in mention.surface_name and "-" in mention.surface_name:
            entity.canonical_name = mention.surface_name
        if kb_id not in entity.source_kb_ids:
            entity.source_kb_ids.append(kb_id)
        if chunk_id not in entity.source_chunk_ids:
            entity.source_chunk_ids.append(chunk_id)
        was_public = "public" in {g.lower() for g in entity.acl_groups}
        adds_public = "public" in {g.lower() for g in (acl_groups or [])}
        is_authoritative_okf = bool(
            mention.attributes.get("okf_path") and "okf_path" not in entity.properties
        )
        if not was_public and adds_public:
            # Never carry a restricted KB's summary or attributes onto a node that becomes publicly visible.
            if mention.summary:
                entity.summary = mention.summary
            entity.properties = dict(mention.attributes)
        elif mention.attributes and (was_public == adds_public):
            if is_authoritative_okf:
                if mention.summary:
                    entity.summary = mention.summary
                for k, v in mention.attributes.items():
                    entity.properties[k] = v
            else:
                for k, v in mention.attributes.items():
                    entity.properties.setdefault(k, v)
        if mention.attributes.get("domain_path") and (
            not entity.domain_path
            or (is_authoritative_okf and (was_public == adds_public or adds_public))
        ):
            from .models import normalize_domain_path

            entity.domain_path = normalize_domain_path(str(mention.attributes["domain_path"]))
            if entity.domain_path:
                entity.properties["domain_path"] = entity.domain_path
        for acl in acl_groups or []:
            if acl not in entity.acl_groups:
                entity.acl_groups.append(acl)
        entity.mention_count += 1
        entity.confidence = max(entity.confidence, mention.confidence)
        entity.updated_at = utc_now_iso()
