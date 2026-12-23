"""
A folder tree as a source: exports, a mounted share, a Git checkout, or test data.

Who may read a file is written in `.access.json` files: `{"readers": ["group:<id>", "user:<id>"]}` in a
folder counts for everything below it. A deeper file can only narrow it: a reader must be named, or be
let in by `public`, at every level. `default_readers` in the settings counts where no such file exists.

JSON files become text, field by field. `options` may name the fields:
  {"json_title": "summary", "json_text": ["description", "comments"], "json_id": "key"}
A file that carries `title_field_name` and `content_field_names` itself needs no settings.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any

from ..multimodal_ingestor import MultimodalDocumentIngestor
from .base import NOBODY, ContentSourceConfig, Loaded, Scan, SourceError, SourceItem, env
from .text import docx_to_markdown, storage_to_markdown

ACCESS_FILE = ".access.json"
_PLAIN = {".md", ".txt", ".csv", ".tsv", ".vtt", ".srt", ".py", ".js", ".ts", ".java", ".go", ".sql", ".rst", ".log", ".yaml", ".yml", ".toml"}
_DOCLING = {".pdf", ".pptx", ".xlsx"}
_HINTS = {"title_field_name", "content_field_names"}
# Common names in exports -> what pages carry here
_FIELDS = {
    "author": ("author", "owner", "creator", "reporter", "created_by", "mailbox_owner"),
    "updated_at": ("last_updated", "updated_at", "last_modified", "modified", "last_email_at", "created_at", "recorded_at"),
    "space": ("space", "project", "repo", "channel", "drive_area", "team"),
    "status": ("status", "state"),
    "labels": ("labels", "tags", "topics"),
    "url": ("url", "link", "webUrl"),
}


def json_text(value: Any, depth: int = 0) -> str:
    """Readable text for a JSON value. Nothing is dropped, so that a search for any value finds it."""
    if isinstance(value, dict):
        rows = [(k, json_text(v, depth + 1)) for k, v in value.items() if v not in (None, "", [], {})]
        return "\n".join(f"{k.replace('_', ' ')}: {v}" if "\n" not in v else f"{k.replace('_', ' ')}:\n{v}" for k, v in rows)
    if isinstance(value, list):
        parts = [json_text(v, depth + 1) for v in value]
        return ("\n\n" if any("\n" in p for p in parts) else "\n").join(p if "\n" in p else f"- {p}" for p in parts if p)
    return "" if value is None else str(value)


class Folder:
    batch_size = 256  # reading a file costs little; embedding goes faster in large groups

    def __init__(self, cfg: ContentSourceConfig, transport: Any = None) -> None:
        self.cfg = cfg
        self.root = Path(env(cfg.base_url_env)).resolve()
        if not self.root.is_dir():
            raise ValueError(f"The folder in '{cfg.base_url_env}' does not exist.")
        self.warnings: set[str] = set()
        self._access: dict[Path, list[set[str]]] = {}

    async def close(self) -> None:
        return None

    async def scan(self, known: dict[str, SourceItem], state: dict[str, Any], full: bool) -> Scan:
        self._access.clear()
        items = await asyncio.to_thread(self._walk)
        return Scan(items, set(known) - {i.item_id for i in items})

    def _walk(self) -> list[SourceItem]:
        def failed(exc: OSError) -> None:
            raise SourceError(f"A folder cannot be read ({type(exc).__name__}). Nothing was changed.") from exc

        items = []
        for top in self.cfg.spaces or ["."]:
            start = (self.root / top).resolve()
            if not start.is_relative_to(self.root) or not start.is_dir():
                raise SourceError(f"'{top}' is not a folder in the source. Nothing was changed.")
            for here, folders, files in os.walk(start, onerror=failed):  # does not follow links to folders
                folders[:] = sorted(f for f in folders if not f.startswith("."))
                for name in sorted(files):
                    path = Path(here) / name
                    if name.startswith(".") or path.is_symlink():
                        continue
                    st = path.stat()
                    rel = path.relative_to(self.root).as_posix()
                    items.append(
                        SourceItem(item_id=rel, container=rel.split("/")[0] if "/" in rel else ".", version=f"{st.st_mtime_ns}-{st.st_size}", extra={"size": st.st_size})
                    )
        return items

    def _rules(self, folder: Path) -> list[set[str]]:
        """The lists of readers from the root down to `folder`."""
        if folder not in self._access:
            above = [] if folder == self.root else self._rules(folder.parent)
            file = folder / ACCESS_FILE
            if file.exists():
                try:
                    names = json.loads(file.read_text(encoding="utf-8-sig"))["readers"]
                    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                        raise ValueError("readers must be a list of names")
                    above = [*above, {n.strip().lower() for n in names if n.strip()}]
                except (OSError, ValueError, KeyError, TypeError):
                    rel = file.relative_to(self.root).as_posix()
                    self.warnings.add(f"'{rel}' cannot be read, so nobody can see the files below it.")
                    above = [*above, set()]
            self._access[folder] = above
        return self._access[folder]

    async def access(self, item: SourceItem) -> list[str]:
        rules = self._rules((self.root / item.item_id).parent) or [{r.strip().lower() for r in self.cfg.default_readers if r.strip()}]
        limits = [r for r in rules if "public" not in r]
        if not limits:
            return ["public"]
        return sorted(set.intersection(*limits)) or [NOBODY]

    async def load(self, item: SourceItem) -> Loaded:
        return await asyncio.to_thread(self._load, item)

    def _load(self, item: SourceItem) -> Loaded:
        path = self.root / item.item_id
        suffix = path.suffix.lower()
        meta: dict[str, Any] = {
            "page_id": item.item_id, "version": item.version, "ancestors": list(PurePosixPath(item.item_id).parts[:-1]), "space": item.container,
        }
        if item.extra.get("size", 0) > self.cfg.max_file_mb * 1_000_000:
            return Loaded("", meta, skipped="too large")
        if suffix == ".json":
            return self._json(json.loads(path.read_text(encoding="utf-8-sig")), item, meta)
        if suffix == ".docx":
            text = docx_to_markdown(path.read_bytes())
        elif suffix in {".html", ".htm"}:
            text = storage_to_markdown(path.read_text(encoding="utf-8-sig", errors="replace"))
        elif suffix in _PLAIN or (suffix in _DOCLING and MultimodalDocumentIngestor.docling_available()):
            doc = MultimodalDocumentIngestor.parse_file_to_raw_document(path, doc_id="x", kb_id="x")
            text, meta = doc.content, {**doc.metadata, **meta}
        else:
            return Loaded("", meta, skipped=f"{suffix} needs docling" if suffix in _DOCLING else f"file type {suffix or 'unknown'}")
        first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        item.title = first.lstrip("# ")[:200] if first.startswith("#") else path.stem
        return Loaded(text, {**meta, "title": item.title})

    def _json(self, data: Any, item: SourceItem, meta: dict[str, Any]) -> Loaded:
        if not isinstance(data, dict):
            item.title = Path(item.item_id).stem
            return Loaded(json_text(data), {**meta, "title": item.title})
        opt = self.cfg.options
        title_key = data.get("title_field_name") or opt.get("json_title") or next((k for k in ("title", "subject", "name", "summary") if data.get(k)), None)
        text_keys = data.get("content_field_names") or opt.get("json_text") or [k for k in data if k not in _HINTS and k != title_key]
        item.title = str(data.get(title_key) or Path(item.item_id).stem)[:300]
        if opt.get("json_id") and data.get(opt["json_id"]):
            meta["page_id"] = str(data[opt["json_id"]])
        for name, keys in _FIELDS.items():
            value = next((data[k] for k in keys if data.get(k)), None)
            if value is not None:
                meta[name] = [str(v) for v in value] if isinstance(value, list) else str(value)
        parts = [json_text(data[k]) if len(text_keys) == 1 else f"## {k.replace('_', ' ').capitalize()}\n\n{json_text(data[k])}" for k in text_keys if data.get(k)]
        return Loaded("\n\n".join(parts), {**meta, "title": item.title})
