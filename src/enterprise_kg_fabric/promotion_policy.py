"""
Configurable Graph and OKF entry/promotion rules (Milestone 5 / Task 12).

Loads `policies/default.yaml` (or an override path supplied directly or via
`KG_FABRIC_PROMOTION_POLICY`), validates every key and value type with exact 1-based YAML line
numbers so invalid configurations fail fast at startup, merges hierarchical per-domain overrides
over defaults, and evaluates:
  - `decide_graph(triple, tbox, domain)`: approved predicates + named non-generic endpoints.
  - `decide_okf(group, domain)`: eligible page kind + reliable chunk order + >= 1 value signal.
"""
from __future__ import annotations

import importlib.resources
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .models import EnterpriseCompiledTBox, OntologyStatus, normalize_domain_path
from .page_scorer import PageKind

_TOP_KEYS = frozenset({"version", "defaults", "domains"})
_SECTION_KEYS = frozenset({"graph", "okf"})
_GRAPH_KEYS = frozenset(
    {
        "require_approved_predicate",
        "min_endpoint_length",
        "reject_bare_pronouns",
        "generic_endpoints",
        "pronouns",
    }
)
_OKF_KEYS = frozenset(
    {
        "allowed_kinds",
        "require_order_reliable",
        "min_source_pages",
        "min_demand",
        "allow_named_owner",
        "allow_detected_conflict",
    }
)
_VALID_PAGE_KINDS = frozenset(k.value for k in PageKind)
_GENERIC_NP_RE = re.compile(
    r"^(?:this|that|these|those|the|a|an|our|their|my|your)\s+"
    r"(?:team|teams|system|systems|service|services|process|processes|user|users|"
    r"customer|customers|page|pages|document|documents|application|applications|"
    r"database|databases|platform|platforms|component|components|tool|tools|workflow|workflows)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Decision:
    allow: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class _GraphRuleConfig:
    require_approved_predicate: bool
    min_endpoint_length: int
    reject_bare_pronouns: bool
    generic_endpoints: frozenset[str]
    pronouns: frozenset[str]


@dataclass(frozen=True)
class _OKFRuleConfig:
    allowed_kinds: frozenset[str]
    require_order_reliable: bool
    min_source_pages: int
    min_demand: float
    allow_named_owner: bool
    allow_detected_conflict: bool


class _LineAnnotatedDict(dict[str, Any]):
    """Dictionary carrying 1-based YAML line numbers for each key and for the mapping itself."""

    def __init__(self, line: int) -> None:
        super().__init__()
        self._line = line
        self._key_lines: dict[str, int] = {}


class _LineTrackingSafeLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[str, Any]:
        self.flatten_mapping(node)
        mapping = _LineAnnotatedDict(node.start_mark.line + 1)
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            key_str = str(key)
            mapping._key_lines[key_str] = key_node.start_mark.line + 1
            mapping[key_str] = self.construct_object(value_node, deep=deep)
        return mapping


_LineTrackingSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _LineTrackingSafeLoader.construct_mapping,
)


def _key_line(mapping: Mapping[str, Any], key: str, fallback: int = 1) -> int:
    if isinstance(mapping, _LineAnnotatedDict):
        return mapping._key_lines.get(key, mapping._line)
    return fallback


def _map_line(mapping: Any, fallback: int = 1) -> int:
    if isinstance(mapping, _LineAnnotatedDict):
        return mapping._line
    return fallback


def _err(line: int, key: str, msg: str) -> ValueError:
    return ValueError(f"Invalid promotion policy at line {line} (key '{key}'): {msg}")


def _validate_bool(mapping: Mapping[str, Any], key: str, val: Any) -> bool:
    if not isinstance(val, bool):
        raise _err(_key_line(mapping, key), key, f"expected boolean, got {type(val).__name__}")
    return val


def _validate_int(mapping: Mapping[str, Any], key: str, val: Any, *, min_val: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise _err(
            _key_line(mapping, key),
            key,
            f"expected integer >= {min_val}, got {val!r}",
        )
    return val


def _validate_float(
    mapping: Mapping[str, Any], key: str, val: Any, *, min_val: float = 0.0, max_val: float = 1.0
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise _err(_key_line(mapping, key), key, f"expected number, got {type(val).__name__}")
    fval = float(val)
    if fval < min_val or fval > max_val:
        raise _err(
            _key_line(mapping, key),
            key,
            f"expected number between {min_val} and {max_val}, got {fval}",
        )
    return fval


def _validate_str_list(mapping: Mapping[str, Any], key: str, val: Any) -> list[str]:
    if not isinstance(val, list) or any(not isinstance(item, str) for item in val):
        raise _err(_key_line(mapping, key), key, "expected list of strings")
    return [item for item in val]


def _validate_section_block(
    section_map: Any,
    parent_key: str,
    parent_line: int,
    *,
    partial: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(section_map, Mapping):
        raise _err(parent_line, parent_key, "expected mapping with 'graph' and/or 'okf'")
    for k in section_map:
        if k not in _SECTION_KEYS:
            raise _err(
                _key_line(section_map, k, parent_line),
                k,
                f"unknown policy section '{k}' (allowed: {sorted(_SECTION_KEYS)})",
            )
    if not partial and ("graph" not in section_map or "okf" not in section_map):
        missing_k = "graph" if "graph" not in section_map else "okf"
        raise _err(_map_line(section_map, parent_line), missing_k, f"missing required section '{missing_k}'")

    graph_out: dict[str, Any] = {}
    if "graph" in section_map:
        g_raw = section_map["graph"]
        g_line = _key_line(section_map, "graph", parent_line)
        if not isinstance(g_raw, Mapping):
            raise _err(g_line, "graph", "expected mapping")
        for gk, gv in g_raw.items():
            if gk not in _GRAPH_KEYS:
                raise _err(
                    _key_line(g_raw, gk, g_line),
                    gk,
                    f"unknown graph policy key '{gk}' (allowed: {sorted(_GRAPH_KEYS)})",
                )
            if gk in {"require_approved_predicate", "reject_bare_pronouns"}:
                graph_out[gk] = _validate_bool(g_raw, gk, gv)
            elif gk == "min_endpoint_length":
                graph_out[gk] = _validate_int(g_raw, gk, gv, min_val=1)
            elif gk in {"generic_endpoints", "pronouns"}:
                items = _validate_str_list(g_raw, gk, gv)
                graph_out[gk] = frozenset(" ".join(s.strip().lower().split()) for s in items if s.strip())

    okf_out: dict[str, Any] = {}
    if "okf" in section_map:
        o_raw = section_map["okf"]
        o_line = _key_line(section_map, "okf", parent_line)
        if not isinstance(o_raw, Mapping):
            raise _err(o_line, "okf", "expected mapping")
        for ok_k, ok_v in o_raw.items():
            if ok_k not in _OKF_KEYS:
                raise _err(
                    _key_line(o_raw, ok_k, o_line),
                    ok_k,
                    f"unknown okf policy key '{ok_k}' (allowed: {sorted(_OKF_KEYS)})",
                )
            if ok_k in {"require_order_reliable", "allow_named_owner", "allow_detected_conflict"}:
                okf_out[ok_k] = _validate_bool(o_raw, ok_k, ok_v)
            elif ok_k == "min_source_pages":
                okf_out[ok_k] = _validate_int(o_raw, ok_k, ok_v, min_val=1)
            elif ok_k == "min_demand":
                okf_out[ok_k] = _validate_float(o_raw, ok_k, ok_v, min_val=0.0, max_val=1.0)
            elif ok_k == "allowed_kinds":
                kinds = [s.strip().upper() for s in _validate_str_list(o_raw, ok_k, ok_v)]
                bad = [k for k in kinds if k not in _VALID_PAGE_KINDS]
                if bad:
                    raise _err(
                        _key_line(o_raw, ok_k, o_line),
                        ok_k,
                        f"unknown PageKind values {bad} (allowed: {sorted(_VALID_PAGE_KINDS)})",
                    )
                okf_out[ok_k] = frozenset(kinds)

    return graph_out, okf_out


def _norm_endpoint(raw: str) -> str:
    cleaned = str(raw or "").strip().strip(" \"'`.,;:()[]{}")
    return " ".join(cleaned.lower().split())


class PromotionPolicy:
    """Evaluates configurable Graph and OKF entry rules with hierarchical domain overrides."""

    def __init__(
        self,
        *,
        default_graph: _GraphRuleConfig,
        default_okf: _OKFRuleConfig,
        domain_overrides: dict[str, tuple[dict[str, Any], dict[str, Any]]] | None = None,
    ) -> None:
        self._default_graph = default_graph
        self._default_okf = default_okf
        self._domain_overrides = dict(domain_overrides or {})

    @classmethod
    def _read_bundled_default_text(cls) -> str:
        pkg_files = importlib.resources.files("enterprise_kg_fabric").joinpath(
            "policies/default.yaml"
        )
        return pkg_files.read_text(encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path | None = None) -> PromotionPolicy:
        """
        Loads the promotion policy YAML from `path`, or `KG_FABRIC_PROMOTION_POLICY` when set,
        merging over the packaged `policies/default.yaml`. Stops immediately with a `ValueError`
        naming the 1-based line number and key if the file is malformed or contains invalid keys.
        """
        base_policy = cls._parse_yaml_text(cls._read_bundled_default_text(), is_overlay=False)
        eff_path = str(path).strip() if path is not None else os.getenv("KG_FABRIC_PROMOTION_POLICY", "").strip()
        if not eff_path:
            return base_policy

        p_obj = Path(eff_path)
        if not p_obj.is_file():
            raise ValueError(f"Promotion policy file not found at line 1 (key 'path'): {eff_path}")
        overlay_text = p_obj.read_text(encoding="utf-8")
        return cls._parse_yaml_text(overlay_text, is_overlay=True, base=base_policy)

    @classmethod
    def _parse_yaml_text(
        cls,
        raw_yaml: str,
        *,
        is_overlay: bool,
        base: PromotionPolicy | None = None,
    ) -> PromotionPolicy:
        try:
            loaded = yaml.load(raw_yaml, Loader=_LineTrackingSafeLoader)  # noqa: S506 - SafeLoader subclass
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            line_no = (mark.line + 1) if mark is not None else 1
            raise ValueError(
                f"Invalid promotion policy YAML syntax at line {line_no} (key '<syntax>'): {exc}"
            ) from exc

        if not isinstance(loaded, Mapping):
            raise _err(1, "<root>", "policy root must be a YAML mapping")

        for top_k in loaded:
            if top_k not in _TOP_KEYS:
                raise _err(
                    _key_line(loaded, top_k),
                    top_k,
                    f"unknown top-level key '{top_k}' (allowed: {sorted(_TOP_KEYS)})",
                )

        if "version" in loaded:
            _validate_int(loaded, "version", loaded["version"], min_val=1)

        base_g_dict: dict[str, Any] = (
            {
                "require_approved_predicate": base._default_graph.require_approved_predicate,
                "min_endpoint_length": base._default_graph.min_endpoint_length,
                "reject_bare_pronouns": base._default_graph.reject_bare_pronouns,
                "generic_endpoints": base._default_graph.generic_endpoints,
                "pronouns": base._default_graph.pronouns,
            }
            if base is not None
            else {}
        )
        base_o_dict: dict[str, Any] = (
            {
                "allowed_kinds": base._default_okf.allowed_kinds,
                "require_order_reliable": base._default_okf.require_order_reliable,
                "min_source_pages": base._default_okf.min_source_pages,
                "min_demand": base._default_okf.min_demand,
                "allow_named_owner": base._default_okf.allow_named_owner,
                "allow_detected_conflict": base._default_okf.allow_detected_conflict,
            }
            if base is not None
            else {}
        )

        if "defaults" in loaded:
            g_upd, o_upd = _validate_section_block(
                loaded["defaults"],
                "defaults",
                _key_line(loaded, "defaults"),
                partial=is_overlay,
            )
            base_g_dict.update(g_upd)
            base_o_dict.update(o_upd)
        elif not is_overlay:
            raise _err(1, "defaults", "missing required top-level key 'defaults'")

        for req_gk in _GRAPH_KEYS:
            if req_gk not in base_g_dict:
                raise _err(1, req_gk, f"missing required defaults.graph key '{req_gk}'")
        for req_ok in _OKF_KEYS:
            if req_ok not in base_o_dict:
                raise _err(1, req_ok, f"missing required defaults.okf key '{req_ok}'")

        merged_domains: dict[str, tuple[dict[str, Any], dict[str, Any]]] = (
            {k: (dict(v[0]), dict(v[1])) for k, v in base._domain_overrides.items()}
            if base is not None
            else {}
        )
        if "domains" in loaded and loaded["domains"] is not None:
            doms_raw = loaded["domains"]
            d_line = _key_line(loaded, "domains")
            if not isinstance(doms_raw, Mapping):
                raise _err(d_line, "domains", "expected mapping of domain_path -> overrides")
            for raw_dom, dom_block in doms_raw.items():
                dom_line = _key_line(doms_raw, raw_dom, d_line)
                norm_dom = normalize_domain_path(raw_dom)
                if not norm_dom:
                    raise _err(dom_line, str(raw_dom), "domain override key must be non-empty")
                dg, do = _validate_section_block(
                    dom_block,
                    str(raw_dom),
                    dom_line,
                    partial=True,
                )
                prev_g, prev_o = merged_domains.get(norm_dom, ({}, {}))
                merged_domains[norm_dom] = ({**prev_g, **dg}, {**prev_o, **do})

        return cls(
            default_graph=_GraphRuleConfig(**base_g_dict),
            default_okf=_OKFRuleConfig(**base_o_dict),
            domain_overrides=merged_domains,
        )

    def _effective_rules(self, domain: str) -> tuple[_GraphRuleConfig, _OKFRuleConfig]:
        g_dict: dict[str, Any] = {
            "require_approved_predicate": self._default_graph.require_approved_predicate,
            "min_endpoint_length": self._default_graph.min_endpoint_length,
            "reject_bare_pronouns": self._default_graph.reject_bare_pronouns,
            "generic_endpoints": self._default_graph.generic_endpoints,
            "pronouns": self._default_graph.pronouns,
        }
        o_dict: dict[str, Any] = {
            "allowed_kinds": self._default_okf.allowed_kinds,
            "require_order_reliable": self._default_okf.require_order_reliable,
            "min_source_pages": self._default_okf.min_source_pages,
            "min_demand": self._default_okf.min_demand,
            "allow_named_owner": self._default_okf.allow_named_owner,
            "allow_detected_conflict": self._default_okf.allow_detected_conflict,
        }
        norm_dom = normalize_domain_path(domain or "")
        if norm_dom and self._domain_overrides:
            parts = norm_dom.split("/")
            for depth in range(1, len(parts) + 1):
                prefix = "/".join(parts[:depth])
                if prefix in self._domain_overrides:
                    dg, do = self._domain_overrides[prefix]
                    g_dict.update(dg)
                    o_dict.update(do)
        return _GraphRuleConfig(**g_dict), _OKFRuleConfig(**o_dict)

    @staticmethod
    def _is_generic_endpoint(raw_name: str, cfg: _GraphRuleConfig) -> bool:
        norm = _norm_endpoint(raw_name)
        if len(norm) < cfg.min_endpoint_length:
            return True
        if cfg.reject_bare_pronouns and norm in cfg.pronouns:
            return True
        if norm in cfg.generic_endpoints:
            return True
        if _GENERIC_NP_RE.match(norm):
            return True
        return False

    def decide_graph(
        self,
        triple: Any,
        tbox: EnterpriseCompiledTBox | None,
        domain: str = "",
    ) -> Decision:
        """
        Decides whether an extracted triple may enter the property graph:
          - Deterministic triples (`qualifiers.zero_model_parsed == True`) bypass this gate.
          - Generic or bare-pronoun endpoints return `allow=False` with `"generic_endpoint"`.
          - Unapproved predicates return `allow=False` with `"unapproved_predicate"` (for `held_facts`).
        """
        quals = (
            triple.get("qualifiers", {})
            if isinstance(triple, Mapping)
            else getattr(triple, "qualifiers", {})
        ) or {}
        is_det = (
            bool(triple.get("zero_model_parsed"))
            if isinstance(triple, Mapping)
            else bool(getattr(triple, "zero_model_parsed", False))
        ) or bool(quals.get("zero_model_parsed"))
        if is_det:
            return Decision(allow=True, reasons=("deterministic_bypass",))

        g_cfg, _ = self._effective_rules(domain)
        subj = (
            str(triple.get("subject_name") or triple.get("subject") or "")
            if isinstance(triple, Mapping)
            else str(getattr(triple, "subject_name", None) or getattr(triple, "subject", "") or "")
        )
        obj = (
            str(triple.get("object_name") or triple.get("object") or "")
            if isinstance(triple, Mapping)
            else str(getattr(triple, "object_name", None) or getattr(triple, "object", "") or "")
        )
        pred_raw = (
            str(triple.get("predicate") or "")
            if isinstance(triple, Mapping)
            else str(getattr(triple, "predicate", "") or "")
        )

        reasons: list[str] = []
        subj_generic = self._is_generic_endpoint(subj, g_cfg)
        obj_generic = self._is_generic_endpoint(obj, g_cfg)
        if subj_generic or obj_generic:
            reasons.append("generic_endpoint")
            if subj_generic:
                reasons.append("generic_subject")
            if obj_generic:
                reasons.append("generic_object")

        if g_cfg.require_approved_predicate:
            canon_pred = (
                tbox.resolve_predicate(pred_raw) if tbox is not None else pred_raw.strip().upper()
            )
            rel_def = tbox.relations.get(canon_pred) if (tbox is not None and canon_pred) else None
            if rel_def is None or rel_def.status != OntologyStatus.APPROVED:
                reasons.append("unapproved_predicate")

        if reasons:
            return Decision(allow=False, reasons=tuple(reasons))
        return Decision(allow=True, reasons=("approved_predicate_and_named_endpoints",))

    def decide_okf(self, group: Any, domain: str = "") -> Decision:
        """
        Decides whether a candidate `ConceptGroup` qualifies to be synthesized as an OKF concept:
          - `kind` in `allowed_kinds` (`DEFINITION`, `METRIC`, `POLICY`, `RUNBOOK`, `SYSTEM`)
          - At least one source page with `order_reliable=True` (when `require_order_reliable`)
          - At least one value signal: `>= min_source_pages` (2+), `demand >= min_demand` (0.5),
            a named accountable owner, or a detected conflict.
        """
        def _field(name: str, default: Any = None) -> Any:
            if isinstance(group, Mapping):
                return group.get(name, default)
            return getattr(group, name, default)

        eff_domain = domain or str(_field("domain_path", "") or "")
        _, o_cfg = self._effective_rules(eff_domain)

        raw_kind = _field("kind", "")
        kind_str = (
            raw_kind.value
            if isinstance(raw_kind, PageKind)
            else str(raw_kind or "").strip().upper()
        )
        if kind_str not in o_cfg.allowed_kinds:
            return Decision(allow=False, reasons=("disallowed_kind",))

        pages_seq = _field("pages", None)
        if isinstance(pages_seq, Sequence) and not isinstance(pages_seq, (str, bytes)):
            has_reliable = any(bool(getattr(p, "order_reliable", False)) for p in pages_seq)
            page_count = len(pages_seq)
            has_owner_from_pages = any(
                bool(str(getattr(p, "author", "") or "").strip()) for p in pages_seq
            )
        else:
            pids = _field("page_ids", ()) or ()
            page_count = int(_field("source_page_count", len(pids)))
            has_reliable = bool(_field("has_order_reliable_page", _field("order_reliable", True)))
            has_owner_from_pages = False

        if o_cfg.require_order_reliable and not has_reliable:
            return Decision(allow=False, reasons=("unreliable_chunk_order",))

        demand_val = float(_field("max_demand", _field("demand", 0.0)) or 0.0)
        owner_val = str(_field("owner", "") or "").strip()
        has_named_owner = bool(_field("has_named_owner", False)) or bool(owner_val) or has_owner_from_pages
        conflicts_val = _field("conflicts", ()) or ()
        has_conflict = bool(_field("has_conflict", False)) or bool(conflicts_val)

        positive_reasons: list[str] = []
        if page_count >= o_cfg.min_source_pages:
            positive_reasons.append("multi_page_support")
        if demand_val >= o_cfg.min_demand:
            positive_reasons.append("demand_threshold_met")
        if o_cfg.allow_named_owner and has_named_owner:
            positive_reasons.append("named_owner")
        if o_cfg.allow_detected_conflict and has_conflict:
            positive_reasons.append("detected_conflict")

        if not positive_reasons:
            return Decision(allow=False, reasons=("insufficient_promotion_signal",))
        return Decision(allow=True, reasons=tuple(positive_reasons))
