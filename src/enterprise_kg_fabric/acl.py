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


def resolve_row_acl(
    metadata: Mapping[str, Any] | None,
    default: Sequence[str] | None,
) -> list[str] | None:
    """
    Resolves fail-closed row-level ACL groups from legacy vector table metadata.

    - If `metadata` defines a non-null `acl_groups` key, validates it strictly; empty lists or
      malformed values (e.g. bare strings) return `None` (refuse row).
    - If `metadata` is `None` or omits `acl_groups` (or it is `None`), falls back to `default`
      when provided and valid; otherwise returns `None` (refuse row).
    """
    if isinstance(metadata, Mapping) and "acl_groups" in metadata and metadata["acl_groups"] is not None:
        return _clean_acl_list(metadata["acl_groups"])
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
