from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def _clean_acl_list(raw: Any) -> list[str] | None:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        return None
    cleaned: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            return None
        tok = item.strip().lower()
        if tok:
            cleaned.add(tok)
    if not cleaned:
        return None
    return sorted(cleaned)


def _token_prefix_for_metadata_key(raw_key: str) -> str:
    key = raw_key.strip()
    low = key.lower()
    if "display_name" in low or "displayname" in low:
        raise ValueError(
            f"ACL metadata key '{raw_key}' references display names, which are not unique. Use *_ids keys."
        )
    stem = low
    if stem.startswith("allowed_"):
        stem = stem[len("allowed_") :]
    if stem.endswith("_ids"):
        stem = stem[: -len("_ids")]
    elif stem.endswith("ids") and len(stem) > 3:
        stem = stem[:-3]
    elif stem.endswith("_id"):
        stem = stem[: -len("_id")]
    stem = stem.replace("_", "").strip()
    return stem or "principal"


def resolve_row_acl(
    metadata: Mapping[str, Any] | None,
    default: Sequence[str] | None,
    *,
    acl_metadata_keys: Sequence[str] | None = None,
    page_acl_override: Sequence[str] | None = None,
) -> list[str] | None:
    """
    Resolves fail-closed row-level ACL groups from legacy vector table metadata.

    - If `page_acl_override` is supplied (from `kg_page_metadata`), validates and returns it,
      replacing any space-wide `default` or row metadata.
    - If `metadata` defines a non-null `acl_groups` key, validates it strictly; empty lists or
      malformed values (e.g. bare strings) return `None` (refuse row).
    - If `acl_metadata_keys` are configured (e.g. SharePoint `allowed_group_ids`,
      `allowed_siteGroup_ids`, `allowed_user_ids`), extracts prefixed tokens (`group:<id>`,
      `sitegroup:<id>`, `user:<id>`); display-name keys are rejected.
    - Falls back to `default` when provided and valid; otherwise returns `None` (refuse row).
    """
    if page_acl_override is not None:
        return _clean_acl_list(page_acl_override)
    if isinstance(metadata, Mapping) and "acl_groups" in metadata and metadata["acl_groups"] is not None:
        return _clean_acl_list(metadata["acl_groups"])
    if acl_metadata_keys and isinstance(metadata, Mapping):
        tokens: set[str] = set()
        saw_key = False
        for key in acl_metadata_keys:
            prefix = _token_prefix_for_metadata_key(key)
            if key not in metadata or metadata[key] is None:
                continue
            saw_key = True
            raw_vals = metadata[key]
            if isinstance(raw_vals, (str, bytes)) or not isinstance(raw_vals, Sequence):
                return None
            for val in raw_vals:
                if not isinstance(val, str):
                    return None
                item = val.strip().lower()
                if not item:
                    continue
                tokens.add(item if ":" in item else f"{prefix}:{item}")
        if tokens:
            return sorted(tokens)
        if saw_key and default is None:
            return None
    if default is not None:
        return _clean_acl_list(default)
    return None


def combine_acls(acl_lists: Iterable[Sequence[str]]) -> list[str] | None:
    """
    Conservatively intersects ACL group lists across merged/assembled sources so derived pages
    and concepts can never widen visibility:
      - Returns `None` if `acl_lists` is empty or any source list is invalid/empty.
      - Ignores sources marked `public`.
      - Intersects the remaining non-public group sets (case-insensitively).
      - Returns `None` if the intersection is empty (sources may not be merged).
      - Returns `["public"]` if every source is public.
    """
    normalized_sets: list[set[str]] = []
    for raw_list in acl_lists:
        cleaned = _clean_acl_list(raw_list)
        if not cleaned:
            return None
        normalized_sets.append(set(cleaned))
    if not normalized_sets:
        return None

    non_public = [s for s in normalized_sets if "public" not in s]
    if not non_public:
        return ["public"]

    common = set.intersection(*non_public)
    if not common:
        return None
    return sorted(common)


NO_READERS = "__no_readers__"  # a row whose source names no readers any more: kept, but shown to nobody


def readers_after_sync(current: list[str], known: list[str] | None, at_source: list[str]) -> list[str]:
    """
    Readers of a stored row after its source was read again. `known` is what the source said last time. Readers set
    through the API stay until the source changes its own. Without `known` (stored by an older version) the
    result is never wider than either side.
    """
    if known is not None:
        return current if sorted(known) == sorted(at_source) else at_source
    if "public" in at_source:
        return current
    if "public" in current:
        return at_source
    return sorted(set(current) & set(at_source)) or [NO_READERS]
