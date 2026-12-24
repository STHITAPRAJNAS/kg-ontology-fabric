"""
Apache Ossie (incubating) semantic models, read and written. Written for specification 0.3.0.dev0, a
draft that may still change; the 0.1 and 0.2 shape with a `semantic_model` list is read too.
https://github.com/apache/ossie/blob/main/core-spec/spec.md

Both ways go through the service's own exchange format (`parse_osi_semantic_model`,
`export_osi_semantic_model_yaml`), so permissions and reviews apply as they do there.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

OSSIE_VERSION = "0.3.0.dev0"
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPES = (
    ("DateTimeTz", ("TIMESTAMPTZ", "TIMESTAMP_TZ", "TIMESTAMP_LTZ")), ("DateTime", ("TIMESTAMP", "DATETIME")), ("Date", ("DATE",)),
    ("Time", ("TIME",)), ("Boolean", ("BOOL",)), ("Float", ("FLOAT", "DOUBLE", "REAL")), ("Decimal", ("DECIMAL", "NUMERIC", "NUMBER")),
    ("Integer", ("INT", "BIGINT", "SMALLINT", "TINYINT", "LONG")), ("String", ("STRING", "VARCHAR", "TEXT", "CHAR")),
)  # fmt: skip
_BACK = {"String": "STRING", "Integer": "BIGINT", "Decimal": "DECIMAL", "Float": "DOUBLE", "Boolean": "BOOLEAN", "Date": "DATE", "Time": "TIME", "DateTime": "TIMESTAMP_NTZ", "DateTimeTz": "TIMESTAMP"}
_KEYWORDS = frozenset("and or not null is in like between case when then else end distinct as filter where true false interval over partition by order asc desc".split())
_AGGREGATE = re.compile(r"\b(sum|count|avg|min|max|median|stddev\w*|var\w*|approx\w*|percentile\w*|any_value)\s*\(", re.I)


def is_ossie(raw: dict[str, Any]) -> bool:
    if isinstance(raw.get("semantic_model"), (list, dict)):
        return True
    sets = raw.get("datasets")
    return isinstance(sets, list) and bool(sets) and all(isinstance(d, dict) and "source" in d for d in sets)


def _expr(obj: Any) -> str:
    e = obj.get("expression") if isinstance(obj, dict) else None
    if isinstance(e, str):
        return e
    if not isinstance(e, dict):
        return ""
    if e.get("sql"):
        return str(e["sql"])
    variants = e.get("nonportable_dialects") or e.get("dialects") or []
    return next((str(v["expression"]) for v in variants if isinstance(v, dict) and v.get("expression")), "")


def _synonyms(obj: dict[str, Any]) -> list[str]:
    ctx = obj.get("ai_context")
    return [str(s) for s in ctx.get("synonyms") or []] if isinstance(ctx, dict) else []


def _text(obj: dict[str, Any]) -> str:
    ctx = obj.get("ai_context")
    note = ctx if isinstance(ctx, str) else str(ctx.get("instructions") or "") if isinstance(ctx, dict) else ""
    return " ".join(x for x in (str(obj.get("description") or "").strip(), note.strip()) if x)


def ossie_to_exchange(raw: dict[str, Any]) -> dict[str, Any]:
    wrapped = raw.get("semantic_model")
    models = [raw] if wrapped is None else wrapped if isinstance(wrapped, list) else [wrapped]
    out: dict[str, Any] = {"model_id": "", "tables": [], "terms": [], "metrics": [], "relationships": []}
    for model in models:
        if not isinstance(model, dict) or not isinstance(model.get("datasets"), list):
            raise ValueError("An Ossie model needs a `datasets` list.")
        name = str(model.get("name") or "ossie_model")
        out["model_id"] = out["model_id"] or name
        out["title"] = str(model.get("description") or name)
        address: dict[str, str] = {}
        column: dict[tuple[str, str], str] = {}
        for ds in model["datasets"]:
            ds_name, src = str(ds["name"]), ds.get("source")
            if isinstance(src, dict):
                if src.get("kind") != "table" or not src.get("identifier"):
                    raise ValueError(f"Dataset '{ds_name}': source kind '{src.get('kind')}' is not supported, only 'table'.")
                src = ".".join(str(p) for p in src["identifier"])
            # A query has no table address; the dataset keeps its own name
            fqn = str(src) if re.fullmatch(r"[\w\-$]+(\.[\w\-$]+){0,2}", str(src or "")) else f"{name}.query.{ds_name}"
            address[ds_name.lower()] = fqn
            cols = []
            for f in ds.get("fields") or []:
                sql = _expr(f).strip().strip('`"')
                physical = sql if _NAME.match(sql) else ""
                column[(ds_name.lower(), str(f["name"]).lower())] = physical or str(f["name"])
                note = "" if physical else f"Computed: {sql}" if sql else ""
                if physical and physical != f["name"]:
                    note = f"Called {f['name']} in the semantic model."
                cols.append({
                    "name": physical or str(f["name"]), "data_type": _BACK.get(str(f.get("datatype")), "STRING"),
                    "description": " ".join(x for x in (_text(f), note, f"Also called: {', '.join(_synonyms(f))}." if _synonyms(f) else "") if x),
                })  # fmt: skip
            pk = [column.get((ds_name.lower(), str(k).lower()), str(k)) for k in ds.get("primary_key") or []]
            out["tables"].append({"asset_fqn": fqn, "description": _text(ds), "primary_keys": pk, "columns": cols})
            if _synonyms(ds):
                out["terms"].append({"name": ds_name, "synonyms": _synonyms(ds), "description": _text(ds) or f"Dataset {ds_name}", "mapped_assets": [fqn]})
            out["metrics"] += [_metric(m, [fqn]) for m in ds.get("metrics") or []]
        for m in model.get("metrics") or []:
            used = [fqn for n, fqn in address.items() if re.search(rf"\b{re.escape(n)}\s*\.", _expr(m), re.I)]
            out["metrics"].append(_metric(m, used))
        for r in model.get("relationships") or []:
            a, b = str(r["from"]).lower(), str(r["to"]).lower()
            if a not in address or b not in address:
                raise ValueError(f"Relationship '{r.get('name')}' names a dataset that the model does not have.")
            for fc, tc in zip(r.get("from_columns") or [], r.get("to_columns") or []):
                out["relationships"].append({
                    "left_asset": address[a], "left_col": column.get((a, str(fc).lower()), str(fc)),
                    "right_asset": address[b], "right_col": column.get((b, str(tc).lower()), str(tc)),
                })  # fmt: skip
    return out


def _metric(m: dict[str, Any], assets: list[str]) -> dict[str, Any]:
    return {"metric_id": m["name"], "display_name": m["name"], "description": _text(m), "synonyms": _synonyms(m), "sql_expr": _expr(m), "source_assets": assets}


def _unresolved(sql: str, known: Iterable[str]) -> bool:
    bare = re.sub(r"'[^']*'", " ", sql)
    names = re.findall(r"[A-Za-z_][\w.]*(?!\s*\(|[\w.])", bare)
    ok = {k.lower() for k in known}
    return any(n.lower() not in ok and n.lower() not in _KEYWORDS for n in names)


def exchange_to_ossie(doc: dict[str, Any], name: str) -> dict[str, Any]:
    """The tables, joins and metrics of an export. A metric without an aggregate expression is left out: Ossie needs one."""
    if not doc.get("tables"):
        raise ValueError("There is no table to export that you may see. An Ossie model needs at least one.")
    used: set[str] = set()
    names: dict[str, str] = {}
    for t in doc["tables"]:
        parts = [re.sub(r"\W", "_", p) for p in str(t["asset_fqn"]).split(".")]
        short = next(c for c in (*("_".join(parts[-n:]) for n in range(1, len(parts) + 1)), "_".join(parts) + f"_{len(used)}") if c.lower() not in used)
        used.add(short.lower())
        names[t["asset_fqn"]] = short
    synonyms: dict[str, set[str]] = {}
    for term in doc.get("terms") or []:
        if len(term.get("mapped_assets") or []) == 1:
            synonyms.setdefault(term["mapped_assets"][0], set()).update([term["name"], *term.get("synonyms", [])])
    fields: dict[str, set[str]] = {}
    datasets = []
    for t in doc["tables"]:
        fqn = t["asset_fqn"]
        cols = {c["name"]: c for c in t["columns"]}
        fields[fqn] = set(cols)
        d: dict[str, Any] = {"name": names[fqn], "source": fqn}
        if t["primary_keys"]:
            d["primary_key"] = list(t["primary_keys"])
        if t.get("description"):
            d["description"] = t["description"]
        if synonyms.get(fqn):
            d["ai_context"] = {"synonyms": sorted(synonyms[fqn])}
        d["fields"] = []
        for c in cols.values():
            f: dict[str, Any] = {"name": c["name"], "expression": {"sql": c["name"] if _NAME.match(c["name"]) else '"' + c["name"].replace('"', '""') + '"'}}
            kind = next((k for k, starts in _TYPES if str(c.get("data_type", "")).upper().startswith(starts)), None)
            if kind:
                f["datatype"] = kind
            if c.get("description"):
                f["description"] = c["description"]
            d["fields"].append(f)
        datasets.append(d)
    by_name = {d["name"]: d for d in datasets}
    top: list[dict[str, Any]] = []
    for m in doc.get("metrics") or []:
        sql = str(m.get("sql_expr") or "").strip()
        assets = [a for a in m.get("source_assets") or [] if a in names]
        if not _AGGREGATE.search(sql) or not assets:
            continue
        own = fields[assets[0]] if len(assets) == 1 else set()
        everywhere = {f"{names[a]}.{f}" for a in assets for f in fields[a]}
        entry: dict[str, Any] = {"name": re.sub(r"\W+", "_", m["display_name"]).strip("_") or m["metric_id"]}
        if not _unresolved(sql, own) and entry["name"].lower() not in {f.lower() for f in own}:
            entry["expression"], home = {"sql": sql}, by_name[names[assets[0]]].setdefault("metrics", [])
        elif not _unresolved(sql, everywhere):
            entry["expression"], home = {"sql": sql}, top
        else:
            entry["expression"], home = {"nonportable_dialects": [{"dialect": "SOURCE_SQL", "expression": sql}]}, top
        if m.get("description"):
            entry["description"] = m["description"]
        if m.get("synonyms"):
            entry["ai_context"] = {"synonyms": list(m["synonyms"])}
        if entry["name"] not in {x["name"] for x in home}:
            home.append(entry)
    joins: dict[str, dict[str, Any]] = {}
    for r in doc.get("relationships") or []:
        a, b, ca, cb = r["left_asset"], r["right_asset"], r["left_col"], r["right_col"]
        if r.get("provenance") == "INFERRED_FROM_COLUMN_NAMES":
            continue  # a guess from column names; the format has no way to say so
        if a in names and b in names and ca in fields[a] and cb in fields[b]:
            key = "_".join([names[a], ca, "to", names[b], cb])
            joins[key] = {"name": re.sub(r"\W", "_", key), "from": names[a], "to": names[b], "from_columns": [ca], "to_columns": [cb]}
    out: dict[str, Any] = {"version": OSSIE_VERSION, "name": name, "datasets": datasets}
    if joins:
        out["relationships"] = [joins[k] for k in sorted(joins)]
    if top:
        out["metrics"] = top
    return out
