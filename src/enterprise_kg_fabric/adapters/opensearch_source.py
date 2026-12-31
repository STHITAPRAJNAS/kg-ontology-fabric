"""
Existing OpenSearch indexes of other teams, searched where they are. The app keeps a pointer per document (id,
hash, readers), as for existing PostgreSQL tables: text and vectors stay in the index.

The client only reads: scan, search and mget. A login with the role `readall` on the allowed indexes is enough.
"""

from __future__ import annotations

import fnmatch
import json
import math
import os
from collections.abc import AsyncIterator, Sequence
from typing import Any

from ..models import VectorKBRegistration

_PAGE = 500


def _value(source: dict[str, Any], path: str) -> Any:
    """`metadata.acl` in {"metadata": {"acl": 1}} or in {"metadata.acl": 1}."""
    if not path:
        return None
    if path in source:
        return source[path]
    at: Any = source
    for part in path.split("."):
        if not isinstance(at, dict) or part not in at:
            return None
        at = at[part]
    return at


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return 1.0 - sum(x * y for x, y in zip(a, b)) / norm if norm else 1.0


class OpenSearchSource:
    """
    `aliases` name the clusters: {"search1": "https://reader:password@search.example:9200"}. A registration holds
    the alias only. `allowed` lists what may be read, as `alias/index`, with `*` as a wildcard.
    """

    def __init__(self, aliases: dict[str, str] | None = None, allowed: Sequence[str] | None = None) -> None:
        if aliases is None:
            raw = os.getenv("KG_FABRIC_OPENSEARCH_ALIASES", "").strip()
            aliases = {str(k): str(v) for k, v in json.loads(raw).items()} if raw else {}
        if allowed is None:
            allowed = os.getenv("KG_FABRIC_ALLOWED_OPENSEARCH_INDEXES", "").split(",")
        self.aliases = aliases
        self.allowed = [p.strip() for p in allowed if p.strip()]
        self.keyword_pool = max(0, int(os.getenv("KG_FABRIC_SOURCE_KEYWORD_POOL", "40")))
        self._clients: dict[str, Any] = {}
        self._cosine: dict[str, bool] = {}

    def check(self, kb: VectorKBRegistration) -> None:
        """Refuses an index that the operator has not allowed. Called before every use, not only when it is registered."""
        name, alias = kb.table_name, kb.postgres_dsn_alias
        if alias not in self.aliases:
            raise PermissionError(f"No OpenSearch cluster '{alias}' in KG_FABRIC_OPENSEARCH_ALIASES.")
        if not name or name.startswith((".", "_", "-")) or any(c in name for c in '*?,/\\"<>| #:') or name != name.lower():
            raise PermissionError(f"'{name}' is not the name of one index.")
        if not any(fnmatch.fnmatchcase(f"{alias}/{name}", p) for p in self.allowed):
            raise PermissionError(f"The index '{alias}/{name}' is not in KG_FABRIC_ALLOWED_OPENSEARCH_INDEXES.")

    def _client(self, kb: VectorKBRegistration) -> Any:
        self.check(kb)
        alias = kb.postgres_dsn_alias
        if alias not in self._clients:
            from opensearchpy import AsyncOpenSearch

            # Certificates are always checked. A private CA comes from SSL_CERT_FILE
            self._clients[alias] = AsyncOpenSearch(
                self.aliases[alias], timeout=float(os.getenv("KG_FABRIC_OPENSEARCH_TIMEOUT_SEC", "20")), max_retries=1,
                verify_certs=True, ca_certs=os.getenv("SSL_CERT_FILE") or None,
            )  # fmt: skip
        return self._clients[alias]

    async def close(self) -> None:
        for client in self._clients.values():
            await client.close()
        self._clients.clear()

    @staticmethod
    def _row(kb: VectorKBRegistration, hit: dict[str, Any]) -> dict[str, Any]:
        cm, src = kb.column_mapping, hit.get("_source") or {}
        if cm.metadata_column:
            meta = _value(src, cm.metadata_column)
        else:  # the fields of the document itself, as many indexes have them
            meta = {k: v for k, v in src.items() if k not in (cm.text_column, cm.embedding_column)}
        return {
            "cid": str(hit["_id"] if cm.id_column == "_id" else _value(src, cm.id_column)), "did": _value(src, cm.doc_id_column),
            "txt": _value(src, cm.text_column), "emb": _value(src, cm.embedding_column), "meta": meta,
            "upd_ts": _value(src, cm.updated_at_column),
        }  # fmt: skip

    async def _scan(self, kb: VectorKBRegistration, query: dict[str, Any], leave_out: list[str]) -> AsyncIterator[dict[str, Any]]:
        from opensearchpy.helpers import async_scan

        body = {"query": query, "_source": {"excludes": leave_out}}
        async for hit in async_scan(self._client(kb), index=kb.table_name, query=body, size=_PAGE, raise_on_error=True):
            yield hit

    async def vector_size(self, kb: VectorKBRegistration) -> int | None:
        mapping = await self._client(kb).indices.get_mapping(index=kb.table_name)
        field: Any = {"properties": next(iter(mapping.values()))["mappings"].get("properties", {})}
        for part in kb.column_mapping.embedding_column.split("."):
            field = (field.get("properties") or {}).get(part) or {}
        # Only the cosine score can be turned back into a distance without the vector
        self._cosine[f"{kb.postgres_dsn_alias}/{kb.table_name}"] = (
            (field.get("method") or {}).get("space_type") or field.get("space_type")
        ) == "cosinesimil" and (field.get("method") or {}).get("engine") in ("faiss", "lucene")
        return int(field["dimension"]) if field.get("dimension") else None

    async def rows(self, kb: VectorKBRegistration, since: str | None = None, with_vectors: bool = False) -> list[dict[str, Any]]:
        """All documents, or those changed after `since`."""
        cm = kb.column_mapping
        query = {"range": {cm.updated_at_column: {"gt": since}}} if since and cm.updated_at_column else {"match_all": {}}
        return [self._row(kb, h) async for h in self._scan(kb, query, [] if with_vectors else [cm.embedding_column])]

    async def vectors(self, kb: VectorKBRegistration) -> AsyncIterator[tuple[str, list[float]]]:
        async for hit in self._scan(kb, {"exists": {"field": kb.column_mapping.embedding_column}}, [kb.column_mapping.text_column]):
            row = self._row(kb, hit)
            if row["emb"]:
                yield row["cid"], row["emb"]

    async def by_id(self, kb: VectorKBRegistration, ids: Sequence[str], fields: Sequence[str]) -> dict[str, dict[str, Any]]:
        """These documents, as far as they still exist. An index that is gone is an error, not an empty answer."""
        client, cm, out = self._client(kb), kb.column_mapping, {}
        wanted = [f for f in {*fields, *([] if cm.id_column == "_id" else [cm.id_column])} if f] or False
        if fields and not all(fields):
            wanted = True  # the metadata are the document itself
        for start in range(0, len(ids), _PAGE):
            part = list(ids[start : start + _PAGE])
            if cm.id_column == "_id":
                res = await client.mget(index=kb.table_name, body={"ids": part}, _source=wanted)
                hits = [d for d in res["docs"] if d.get("found")]
                errors = [d["error"] for d in res["docs"] if d.get("error")]
                if errors:
                    raise RuntimeError(f"OpenSearch cannot read '{kb.table_name}': {errors[0].get('type')}")
            else:
                res = await client.search(index=kb.table_name, body={"query": {"terms": {cm.id_column: part}}, "size": len(part), "_source": wanted})
                hits = res["hits"]["hits"]
            out.update({r["cid"]: r for r in (self._row(kb, h) for h in hits)})
        return out

    async def nearest(
        self, kb: VectorKBRegistration, vector: Sequence[float], words: str, k: int, only_ids: Sequence[str] | None = None
    ) -> list[dict[str, Any]]:
        """
        The nearest documents, and those that fit the words of the question best (BM25 of the index), with the cosine
        distance of each. `only_ids` limits the search to what a caller may read.
        """
        cm, client = kb.column_mapping, self._client(kb)
        key = f"{kb.postgres_dsn_alias}/{kb.table_name}"
        if key not in self._cosine:
            await self.vector_size(kb)
        exact = self._cosine[key]
        allowed = None if only_ids is None else {"ids": {"values": list(only_ids)}} if cm.id_column == "_id" else {"terms": {cm.id_column: list(only_ids)}}
        knn: dict[str, Any] = {"vector": list(vector), "k": k, **({"filter": allowed} if allowed else {})}
        ids = [f for f in (cm.id_column, cm.doc_id_column) if f and f != "_id"]
        searches: list[dict[str, Any]] = [
            {"index": kb.table_name},
            {"size": k, "query": {"knn": {cm.embedding_column: knn}}, "_source": ids if exact else [*ids, cm.embedding_column]},
        ]
        if words.strip() and self.keyword_pool:
            text = {"match": {cm.text_column: {"query": words[:2000]}}}
            query = {"bool": {"must": text, "filter": allowed}} if allowed else text
            searches += [{"index": kb.table_name}, {"size": min(k, self.keyword_pool), "query": query, "_source": [*ids, cm.embedding_column]}]
        res = (await client.msearch(body=searches))["responses"]
        for r in res:
            if r.get("error"):
                raise RuntimeError(f"OpenSearch cannot search '{kb.table_name}': {r['error'].get('reason') or r['error'].get('type')}")
        out: dict[str, dict[str, Any]] = {}
        for n, r in enumerate(res):
            for hit in r["hits"]["hits"]:
                row = self._row(kb, hit)
                if row["cid"] in out:
                    continue
                if n == 0 and exact:
                    dist = 2.0 - 2.0 * float(hit["_score"])  # score = (1 + cosine) / 2
                elif row["emb"]:
                    dist = _cosine_distance(vector, row["emb"])
                else:
                    dist = 1.0  # found by its words, without a vector
                out[row["cid"]] = {"cid": row["cid"], "did": row["did"], "dist": dist}
        return list(out.values())
