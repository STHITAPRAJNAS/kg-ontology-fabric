# Load a Folder, or Write Your Own Source

A source keeps one knowledge base equal to some place where documents live: new, changed and removed documents, and who may read each one. Confluence and SharePoint have [their own guide](./connect_confluence_and_sharepoint.md). This page covers the other two cases.

## A folder

Good for a first test, for an export, or for a share that is mounted on the server.

```bash
export KG_FABRIC_CONN_DOCS=/data/handbook      # the folder, as the server sees it

curl -X POST $URL/v1/sources -H 'Content-Type: application/json' -d '{
  "source_id": "handbook", "tenant_id": "acme", "kind": "folder", "kb_id": "kb_handbook",
  "domain_tag": "hr", "base_url_env": "KG_FABRIC_CONN_DOCS", "spaces": ["policies", "benefits"],
  "default_readers": ["group:staff"]}'

curl -X POST "$URL/v1/sources/handbook/check?tenant_id=acme"   # changes nothing
curl -X POST "$URL/v1/sources/handbook/sync?tenant_id=acme"
```

- `spaces` are folders below the root. Leave it out for all of it.
- **`default_readers` is required.** A folder does not say who may read it, and the service does not guess. Use `["public"]` for documents that every caller of the tenant may see.
- A file named `.access.json` with `{"readers": ["group:hr"]}` applies to its folder and everything below, **instead of** `default_readers`. Another such file further down can only take readers away, never add any. A file that cannot be read hides everything below it.
- Markdown, text, HTML, CSV, Word and JSON are read. PDF, PowerPoint and Excel need `docling`. Links are not followed, and names that start with a dot are left out.
- For JSON files, `options` can name the fields: `{"json_title": "subject", "json_text": ["body"], "json_id": "id"}`. Without them, the whole file becomes readable text.
- If more than 30% of the files disappear at once, nothing is removed until an administrator confirms it. An unmounted share looks like that.

## Your own source

Write a class with four methods. The sync does the rest: comparing, removing, permissions, retries, and the limit on removals.

```python
from enterprise_kg_fabric.connectors import NOBODY, Loaded, Scan, SourceDenied, SourceError, SourceItem, register_adapter


class Tickets:
    def __init__(self, cfg, transport=None):
        self.cfg, self.warnings = cfg, set()

    async def scan(self, known, state, full):
        """Every item. `version` must change when the text does."""
        rows = await my_client.list()                       # raise SourceError if it cannot be read now
        items = [SourceItem(item_id=r["id"], container=r["project"], version=r["updated"], title=r["title"], url=r["link"]) for r in rows]
        return Scan(items, set(known) - {i.item_id for i in items})

    async def access(self, item):
        """Who may read it. NOBODY if you do not know, never an empty list."""
        return [f"group:{g}" for g in await my_client.readers(item.item_id)] or [NOBODY]

    async def load(self, item):
        r = await my_client.get(item.item_id)               # raise SourceDenied if it refuses this item
        return Loaded(r["body"], {"page_id": item.item_id, "title": item.title, "url": item.url})

    async def close(self): ...


register_adapter("tickets", Tickets, needs=("base_url_env", "token_env"))
```

To have it found without an import, name it as an entry point in your package:

```toml
[project.entry-points."enterprise_kg_fabric.sources"]
tickets = "my_package.tickets:Tickets"
```

Secrets stay in environment variables whose names start with `KG_FABRIC_CONN_`. The source stores only the names.

`tests/test_content_sources.py` has a small adapter that you can copy, with the cases worth testing: a page that is locked later, one that is removed, and a source that does not answer.

## Loading a lot at once

- `KG_FABRIC_CHUNK_CHARS` (default 650) sets the length of a passage. On a public test, 2,000 found as many of the right documents as 650 with almost three times fewer passages. Longer passages cost more tokens in each answer. A change applies to documents loaded after it.
- `KG_FABRIC_WRITE_PARALLEL` (default 4) sets the connections for large writes.
- For the first load of an **empty** database, building the vector index at the end saves time: see `--index-last` in `examples/enterprise_bench/load.py`.
