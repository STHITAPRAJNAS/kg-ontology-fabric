"""
Cross-space page clustering for scalable ontology induction (Milestone 4 / Task 10).

Groups selected pages by top-level domain and runs deterministic spherical k-means reusing
`normalize_rows`, `train_centroids`, and `assign_to_centroids` from `chunk_clusters.py`.
Selects at most `max_representatives` (default 5) representative pages per cluster while
preferring distinct spaces/KBs and guaranteeing 100% coverage of every KB/space that has
at least one selected page.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, Field

from .chunk_clusters import assign_to_centroids, normalize_rows, train_centroids
from .models import normalize_domain_path
from .page_assembler import PageRecord


class PageCluster(BaseModel):
    """One top-level-domain cluster of selected pages with up to 5 representative pages."""

    cluster_id: str
    domain_path: str
    page_ids: list[str] = Field(default_factory=list)
    representative_page_ids: list[str] = Field(default_factory=list)


def _top_level_domain(domain_path: str) -> str:
    norm = normalize_domain_path(domain_path or "")
    if not norm or norm in {"general", "default"}:
        return "general"
    return norm.split("/", 1)[0] or "general"


def _space_key(page: PageRecord) -> tuple[str, str]:
    space = (page.space or "").strip() or page.kb_id
    return (page.kb_id, space)


def _resolve_page_vectors(
    pages: Sequence[PageRecord],
    vectors: Sequence[Sequence[float]] | Mapping[str, Sequence[float]],
) -> list[list[float]]:
    if isinstance(vectors, Mapping):
        resolved: list[list[float]] = []
        for p in pages:
            composite = f"{p.kb_id}::{p.page_id}"
            vec = vectors.get(composite)
            if vec is None:
                vec = vectors.get(p.page_id)
            if vec is None:
                vec = vectors.get(p.doc_id)
            if vec is None:
                raise KeyError(
                    f"Missing page vector for page_id='{p.page_id}' (kb_id='{p.kb_id}')."
                )
            resolved.append([float(x) for x in vec])
        return resolved

    vec_list = list(vectors)
    if len(vec_list) != len(pages):
        raise ValueError(
            f"`vectors` length ({len(vec_list)}) must match `pages` length ({len(pages)})."
        )
    return [[float(x) for x in v] for v in vec_list]


def _choose_representatives(
    ranked_indices: Sequence[int],
    dom_pages: Sequence[PageRecord],
    dom_ids: Sequence[str],
    covered_spaces: set[tuple[str, str]],
    max_representatives: int,
) -> list[int]:
    """
    Chooses up to `max_representatives` page indices from `ranked_indices` (already sorted
    nearest-to-centroid first), prioritizing:
      1. Pages from `(kb_id, space)` pairs not yet covered anywhere in the domain.
      2. Pages from distinct `(kb_id, space)` pairs within this cluster.
      3. Remaining nearest-to-centroid pages up to `max_representatives`.
    """
    chosen: list[int] = []
    chosen_set: set[int] = set()
    seen_cluster_spaces: set[tuple[str, str]] = set()

    # Pass 1: uncovered spaces across the domain
    for idx in ranked_indices:
        if len(chosen) >= max_representatives:
            break
        sk = _space_key(dom_pages[idx])
        if sk not in covered_spaces and sk not in seen_cluster_spaces:
            chosen.append(idx)
            chosen_set.add(idx)
            seen_cluster_spaces.add(sk)
            covered_spaces.add(sk)

    # Pass 2: distinct spaces within this cluster
    for idx in ranked_indices:
        if len(chosen) >= max_representatives:
            break
        if idx in chosen_set:
            continue
        sk = _space_key(dom_pages[idx])
        if sk not in seen_cluster_spaces:
            chosen.append(idx)
            chosen_set.add(idx)
            seen_cluster_spaces.add(sk)
            covered_spaces.add(sk)

    # Pass 3: fill remaining slots up to max_representatives by centroid proximity
    for idx in ranked_indices:
        if len(chosen) >= max_representatives:
            break
        if idx not in chosen_set:
            chosen.append(idx)
            chosen_set.add(idx)
            covered_spaces.add(_space_key(dom_pages[idx]))

    # Keep deterministic ordering matching ranked_indices priority while preserving chosen set
    _ = dom_ids
    return chosen


def cluster_pages(
    pages: Sequence[PageRecord],
    vectors: Sequence[Sequence[float]] | Mapping[str, Sequence[float]],
    *,
    target_size: int = 8,
    max_representatives: int = 5,
    seed: int = 7,
) -> list[PageCluster]:
    """
    Groups `pages` by top-level domain and clusters them using spherical k-means from `chunk_clusters.py`.
    Each returned `PageCluster` has at most `max_representatives` (default 5) `representative_page_ids`,
    preferring distinct spaces/KBs and guaranteeing that every KB and space present in `pages`
    appears in at least one cluster's `representative_page_ids`.
    """
    page_list = list(pages)
    if not page_list:
        return []
    eff_target = max(1, int(target_size))
    eff_max_rep = max(1, min(5, int(max_representatives)))
    vec_list = _resolve_page_vectors(page_list, vectors)

    bare_counts = Counter(p.page_id for p in page_list)
    use_composite = any(cnt > 1 for cnt in bare_counts.values())
    page_tokens = [
        f"{p.kb_id}::{p.page_id}" if use_composite else p.page_id for p in page_list
    ]

    by_domain: dict[str, list[int]] = {}
    for global_idx, p in enumerate(page_list):
        by_domain.setdefault(_top_level_domain(p.domain_path), []).append(global_idx)

    out_clusters: list[PageCluster] = []
    for dom in sorted(by_domain.keys()):
        g_indices = sorted(
            by_domain[dom],
            key=lambda gi: (page_list[gi].kb_id, page_list[gi].page_id),
        )
        dom_pages = [page_list[gi] for gi in g_indices]
        dom_ids = [page_tokens[gi] for gi in g_indices]
        dom_vecs = [vec_list[gi] for gi in g_indices]

        mat = normalize_rows(dom_vecs)
        k = max(1, min(len(dom_pages), round(len(dom_pages) / eff_target)))
        centroids = train_centroids(mat, k=k, seed=seed)
        c_idx_arr, sim_arr = assign_to_centroids(mat, centroids)

        members_by_centroid: dict[int, list[int]] = {}
        for local_i in range(len(dom_pages)):
            cid = int(c_idx_arr[local_i])
            members_by_centroid.setdefault(cid, []).append(local_i)

        # Sort each cluster's members nearest-to-centroid first, tie-broken deterministically
        ranked_clusters: list[tuple[int, list[int]]] = []
        for cid, m_list in sorted(members_by_centroid.items()):
            ranked = sorted(
                m_list,
                key=lambda li: (-float(sim_arr[li]), dom_pages[li].kb_id, dom_pages[li].page_id),
            )
            ranked_clusters.append((cid, ranked))

        # Process clusters with the richest distinct-space diversity first
        ranked_clusters.sort(
            key=lambda item: (-len({_space_key(dom_pages[li]) for li in item[1]}), item[0])
        )

        covered_spaces: set[tuple[str, str]] = set()
        best_page_for_space: dict[tuple[str, str], tuple[float, int]] = {}
        for local_i, p in enumerate(dom_pages):
            sk = _space_key(p)
            sim_val = float(sim_arr[local_i])
            prev = best_page_for_space.get(sk)
            if prev is None or sim_val > prev[0]:
                best_page_for_space[sk] = (sim_val, local_i)

        raw_domain_clusters: list[tuple[list[str], list[str], int]] = []
        for _, ranked in ranked_clusters:
            before_cov = len(covered_spaces)
            rep_indices = _choose_representatives(
                ranked, dom_pages, dom_ids, covered_spaces, eff_max_rep
            )
            new_cov = len(covered_spaces) - before_cov
            raw_domain_clusters.append(
                (
                    [dom_ids[li] for li in ranked],
                    [dom_ids[li] for li in rep_indices],
                    new_cov,
                )
            )

        # Guarantee 100% KB & space coverage when a cluster had > max_representatives distinct spaces
        uncovered = sorted(
            set(best_page_for_space.keys()) - covered_spaces,
            key=lambda sk: (-best_page_for_space[sk][0], sk[0], sk[1]),
        )
        if uncovered:
            uncovered_page_indices = [best_page_for_space[sk][1] for sk in uncovered]
            for start in range(0, len(uncovered_page_indices), eff_max_rep):
                slice_idx = uncovered_page_indices[start : start + eff_max_rep]
                for li in slice_idx:
                    covered_spaces.add(_space_key(dom_pages[li]))
                slice_ids = [dom_ids[li] for li in slice_idx]
                raw_domain_clusters.append((slice_ids, list(slice_ids), len(slice_ids)))

        # Emit clusters introducing new space coverage first so tight budgets still maximize KB coverage
        raw_domain_clusters.sort(key=lambda item: (-item[2], item[0][0]))
        for seq_num, (all_pids, rep_pids, _) in enumerate(raw_domain_clusters):
            out_clusters.append(
                PageCluster(
                    cluster_id=f"pclust_{dom}_{seq_num:04d}",
                    domain_path=dom,
                    page_ids=all_pids,
                    representative_page_ids=rep_pids[:eff_max_rep],
                )
            )

    return out_clusters
