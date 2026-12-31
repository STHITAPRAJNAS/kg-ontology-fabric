"""
Runs once in the container `setup`: certificates, databases, logins, vector tables of other teams, the app's schema.

The bought company is optional. BOUGHT_FROM_DSN names a database of this app that holds EnterpriseRAG-Bench
(examples/enterprise_bench/load.py, 384 dimensions, BAAI/bge-small-en-v1.5): each of its knowledge bases becomes one
table in the schema `src`. From them, 130 messy "team drives" are made in the schema `drives`.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import subprocess
import time
import sys
from pathlib import Path
from typing import Any

import asyncpg

sys.path.insert(0, str(Path(__file__).parent))
from company import APP_PASSWORD, FAQ, FOLDER, READER_PASSWORD, SUPPLIERS  # noqa: E402
from fake_servers import make_certificates  # noqa: E402

WORK = Path("/work")
APP, TEAMS = os.environ["APP_ADMIN_DSN"], os.environ["TEAMS_ADMIN_DSN"]
DRIVES, ROWS = 130, 600


def _vec(v: Any) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


async def _database(name: str) -> asyncpg.Connection:
    c = await asyncpg.connect(TEAMS)
    if not await c.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", name):
        await c.execute(f"CREATE DATABASE {name}")
    await c.close()
    c = await asyncpg.connect(TEAMS.rsplit("/", 1)[0] + "/" + name)
    await c.execute("CREATE EXTENSION IF NOT EXISTS vector")
    return c


async def _may_read(c: asyncpg.Connection, *schemas: str) -> None:
    for s in schemas:
        await c.execute(f"GRANT USAGE ON SCHEMA {s} TO kg_reader; GRANT SELECT ON ALL TABLES IN SCHEMA {s} TO kg_reader")


async def team_tables() -> None:
    from sentence_transformers import SentenceTransformer

    c = await asyncpg.connect(TEAMS)
    if not await c.fetchval("SELECT 1 FROM pg_roles WHERE rolname = 'kg_reader'"):
        await c.execute(f"CREATE ROLE kg_reader LOGIN PASSWORD '{READER_PASSWORD}' NOSUPERUSER NOBYPASSRLS")
    await c.close()

    mini = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    c = await _database("service")
    await c.execute("DROP SCHEMA IF EXISTS support CASCADE; CREATE SCHEMA support")
    await c.execute("CREATE TABLE support.faq_chunks (id TEXT PRIMARY KEY, content TEXT, embedding vector(384), metadata JSONB, doc_id TEXT, updated_at TIMESTAMPTZ DEFAULT now())")
    for (i, text, acl), v in zip(FAQ, mini.encode([t for _, t, _ in FAQ], normalize_embeddings=True), strict=True):
        await c.execute("INSERT INTO support.faq_chunks VALUES ($1, $2, $3::vector, $4::jsonb, $1)", i, text, _vec(v), json.dumps({"acl_groups": acl, "title": text.split("?")[0]}))
    await _may_read(c, "support")
    await c.close()

    bge = SentenceTransformer("BAAI/bge-small-en-v1.5")
    c = await _database("suppliers")
    await c.execute("DROP TABLE IF EXISTS data_supplier_notes")
    await c.execute("CREATE TABLE data_supplier_notes (id BIGSERIAL PRIMARY KEY, text VARCHAR NOT NULL, metadata_ JSON, node_id VARCHAR, embedding vector(384))")
    for (i, text, acl), v in zip(SUPPLIERS, bge.encode([t for _, t, _ in SUPPLIERS], normalize_embeddings=True), strict=True):
        meta = {"acl_groups": acl, "title": "Supplier note", "ref_doc_id": i}
        await c.execute("INSERT INTO data_supplier_notes (text, metadata_, node_id, embedding) VALUES ($1, $2::json, $3, $4::vector)", text, json.dumps(meta), i, _vec(v))
    await _may_read(c, "public")
    await c.close()


async def bought_company(source: str) -> None:
    src, dst = await asyncpg.connect(source), await _database("bought")
    kbs = [r[0] for r in await src.fetch("SELECT DISTINCT kb_id FROM unified_rag_chunks ORDER BY 1")]
    await dst.execute("DROP SCHEMA IF EXISTS src CASCADE; DROP SCHEMA IF EXISTS drives CASCADE; CREATE SCHEMA src; CREATE SCHEMA drives")
    total = 0
    for kb in kbs:
        await dst.execute(f'CREATE TABLE src."{kb}" (node_id TEXT PRIMARY KEY, doc_id TEXT, content TEXT, embedding vector(384), metadata JSONB, updated_at TIMESTAMPTZ DEFAULT now())')
        rows = await src.fetch(
            """SELECT chunk_id, doc_id, text, canonical_embedding::text AS v, (metadata || '{"acl_groups": ["public"]}'::jsonb)::text AS m
               FROM unified_rag_chunks WHERE kb_id = $1""", kb,
        )  # fmt: skip
        await dst.executemany(f'INSERT INTO src."{kb}" VALUES ($1, $2, $3, $4::vector, $5::jsonb)', [tuple(r) for r in rows])
        total += len(rows)
    print("bought company:", len(kbs), "tables,", total, "passages", flush=True)
    await src.close()
    await messy_drives(dst, kbs)
    await _may_read(dst, "src", "drives")
    await dst.execute("ANALYZE")
    await dst.close()


def _spoil(rnd: random.Random, text: str) -> str:
    kind = rnd.randrange(7)
    if kind == 0:
        return "<div class='x'><p style=\"mso-fareast\">" + text.replace(" ", "&nbsp;", 40) + "</div></div><script>track()</script>"
    if kind == 1:
        return text.encode("utf-8").decode("latin-1").replace("e", "é", 20).encode("utf-8").decode("latin-1")
    if kind == 2:
        return ""
    if kind == 3:
        return "x"
    if kind == 4:
        return "iVBORw0KGgoAAAANSUhEUgAA" * 60
    if kind == 5:
        return text.upper()[:300] + "\n" * 40 + "Page 1 of 1\n" * 30
    return (text + "\n") * 12


OLD = [
    "Return policy (old, valid until 2021). Customers can return unused products within 14 days of delivery. Opened headphones are never taken back.",
    "FW: FW: Re: returns. As far as I remember, unused products can be returned within 60 days, but better ask somebody.",
    "Holidays, draft of 2019. Everybody has 25 days of holiday a year.",
    "Loyalty points before the change: 100 loyalty points are worth 5 pounds. They expire after 12 months.",
    "Notes from the store meeting. Price match up to 25 percent was discussed. No decision.",
]
NO_READERS = "Board only, do not forward: BrightCart sells its shops in Wales to Calder Group for 61 million pounds, project MANATEE."


async def messy_drives(c: asyncpg.Connection, kbs: list[str]) -> None:
    """Shared drives as they are: subjects mixed, copies of copies, old versions, broken text, rows without permissions."""
    from sentence_transformers import SentenceTransformer

    bge, rnd, seen = SentenceTransformer("BAAI/bge-small-en-v1.5"), random.Random(4), dict[str, int]()
    old_vectors = [_vec(v) for v in bge.encode([*OLD, NO_READERS], normalize_embeddings=True)]
    for n in range(DRIVES):
        t = f"drives.team_drive_{n:03d}"
        await c.execute(f"CREATE TABLE {t} (node_id TEXT PRIMARY KEY, doc_id TEXT, content TEXT, embedding vector(384), metadata JSONB, updated_at TIMESTAMPTZ DEFAULT now())")
        rows: list[tuple[Any, ...]] = []
        for kb in rnd.sample(kbs, min(6, len(kbs))):
            rows += [tuple(r) for r in await c.fetch(f'SELECT node_id, doc_id, content, embedding::text, metadata::text FROM src."{kb}" ORDER BY md5(node_id || $1) LIMIT {ROWS // 6}', str(n))]
        out = []
        for i, (node, doc, text, vec, meta) in enumerate(rows):
            m: Any = json.loads(meta)
            m["title"] = rnd.choice([m.get("title"), "Copy of " + str(m.get("title")), "Document1", "", None, "final_v3_REALLY_final"])
            p = rnd.random()
            what = "a plain copy"
            if p < 0.08:
                text, what = _spoil(rnd, text), "broken text"
            elif p < 0.13:
                m.pop("acl_groups")
                what = "no readers"
            elif p < 0.15:
                m["acl_groups"], what = rnd.choice(["public", None, [], {"read": "all"}, [None], 7]), "readers in a wrong form"
            elif p < 0.16:
                m, what = rnd.choice([None, [], "none", 3]), "metadata in a wrong form"
            elif p < 0.18:
                vec, what = None, "no vector"
            seen[what] = seen.get(what, 0) + 1
            out.append((f"d{n}-{i}-{node}"[:200], rnd.choice([f"copy-{n}-{doc}", doc, "", None]), text, vec, json.dumps(m)))
        for k, text in enumerate(OLD):
            if n % 9 == k:
                out.append((f"d{n}-old-{k}", f"old-{n}-{k}", text, old_vectors[k], json.dumps({"acl_groups": ["group:staff"], "title": "Archive"})))
        if n % 10 == 0:
            for k, bad in enumerate(({}, {"acl_groups": []}, {"acl_groups": "public"}, None)):
                out.append((f"d{n}-secret-{k}", f"secret-{n}-{k}", NO_READERS, old_vectors[-1], json.dumps(bad)))
        await c.executemany(f"INSERT INTO {t} VALUES ($1, $2, $3, $4::vector, $5::jsonb)", out)
    print("messy drives:", DRIVES, "tables,", seen, flush=True)
    # Two tables that cannot work: one with other columns, one whose owner names the wrong size of vector
    await c.execute("CREATE TABLE drives.team_drive_broken (key TEXT, words TEXT)")
    await c.execute("CREATE TABLE drives.team_drive_768 (node_id TEXT PRIMARY KEY, doc_id TEXT, content TEXT, embedding vector(768), metadata JSONB, updated_at TIMESTAMPTZ DEFAULT now())")
    await c.execute("INSERT INTO drives.team_drive_768 VALUES ('a', 'a', 'A note with a vector of another model.', $1::vector, '{\"acl_groups\": [\"public\"]}')", _vec([0.01] * 768))


async def main() -> None:
    if (WORK / "prepared").exists():  # `docker compose start` runs this again, in the middle of the working day
        print("ready since", (WORK / "prepared").read_text(), flush=True)
        return
    make_certificates(WORK)
    for name, text in FOLDER.items():
        (WORK / "hr" / name).parent.mkdir(parents=True, exist_ok=True)
        (WORK / "hr" / name).write_text(text, encoding="utf-8")
    subprocess.run(["chmod", "-R", "a+rX", str(WORK)], check=True)
    await team_tables()
    if source := os.environ.get("BOUGHT_FROM_DSN"):
        await bought_company(source)
    subprocess.run(
        ["kg-fabric", "migrate-db", "--app-role", "kg_app"], check=True,
        env={**os.environ, "PGVECTOR_DSN": APP, "KG_FABRIC_APP_ROLE_PASSWORD": APP_PASSWORD, "KG_FABRIC_CANONICAL_DIM": "384"},
    )  # fmt: skip
    (WORK / "prepared").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print("ready", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
