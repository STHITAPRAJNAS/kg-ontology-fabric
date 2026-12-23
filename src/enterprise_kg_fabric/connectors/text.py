"""Confluence storage format and Word files to Markdown, with the standard library only."""
from __future__ import annotations

import io
import re
import zipfile
from html.parser import HTMLParser
from xml.etree import ElementTree

_BLOCKS = {"p", "div", "blockquote", "ac:task", "ac:layout-cell", "ac:rich-text-body", "section"}
_SKIP = {"script", "style", "ac:task-id", "ac:task-status", "ac:placeholder"}


def _table(rows: list[list[str]]) -> str:
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    lines = ["| " + " | ".join(c.replace("|", "\\|") for c in r + [""] * (width - len(r))) + " |" for r in rows]
    return "\n".join([lines[0], "|" + " --- |" * width, *lines[1:]])


class _Storage(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.buf: list[str] = []
        self.skip = 0
        self.lists: list[list[int | str]] = []
        self.tables: list[list[list[str]]] = []
        self.cells: list[tuple[list[str], list[str]]] = []
        self.param: str | None = None
        self.prefix = ""
        self.pre = False

    def flush(self) -> None:
        raw = "".join(self.buf)
        text = raw.strip("\n") if self.pre else " ".join(raw.split())
        self.buf = []
        if text.strip():
            self.out.append(self.prefix + text)
            self.prefix = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        if tag in _SKIP or self.skip:
            self.skip += tag not in {"br", "hr", "img", "col"}
            return
        if tag == "ac:parameter":
            # Titles of panels and labels of statuses are text. Other settings are not.
            if a.get("ac:name") == "title":
                self.param = "title"
            else:
                self.skip = 1
        elif re.fullmatch(r"h[1-6]", tag):
            self.flush()
            self.prefix = "#" * int(tag[1]) + " "
        elif tag in {"ul", "ol"}:
            self.flush()
            self.lists.append([tag, 0])
        elif tag == "li":
            self.flush()
            depth = max(0, len(self.lists) - 1)
            mark = "- "
            if self.lists and self.lists[-1][0] == "ol":
                self.lists[-1][1] = int(self.lists[-1][1]) + 1
                mark = f"{self.lists[-1][1]}. "
            self.prefix = "  " * depth + mark
        elif tag == "table":
            self.flush()
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self.tables[-1].append([])
        elif tag in {"td", "th"} and self.tables:
            self.cells.append((self.out, self.buf))
            self.out, self.buf = [], []
        elif tag == "pre":
            self.flush()
            self.pre = True
        elif tag == "br":
            self.buf.append("\n" if self.pre else " ")
        elif tag == "ri:page":
            self.buf.append(a.get("ri:content-title", ""))
        elif tag == "ac:structured-macro" and a.get("ac:name") != "status":
            self.flush()
        elif tag in _BLOCKS:
            self.flush()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if not self.skip and tag in {"br", "ri:page"}:
            self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        if self.skip:
            self.skip -= tag not in {"br", "hr", "img", "col"}
            return
        if tag == "ac:parameter":
            self.param = None
            self.buf.append(" ")
        elif tag in {"ul", "ol"}:
            self.flush()
            if self.lists:
                self.lists.pop()
        elif tag in {"td", "th"} and self.cells:
            self.flush()
            text = " ".join(" ".join(self.out).split())
            self.out, self.buf = self.cells.pop()
            if self.tables and self.tables[-1]:
                self.tables[-1][-1].append(text)
        elif tag == "table" and self.tables:
            text = _table(self.tables.pop())
            if text:
                self.out.append(text)
        elif tag == "pre":
            self.code("".join(self.buf))
            self.buf, self.pre = [], False
        elif tag in _BLOCKS or tag == "li" or re.fullmatch(r"h[1-6]", tag):
            self.flush()
            if tag not in _BLOCKS:
                self.prefix = ""

    def code(self, text: str) -> None:
        if text.strip():
            self.out.append(f"```\n{text.strip(chr(10))}\n```")

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.buf.append(data)

    def unknown_decl(self, data: str) -> None:
        # <![CDATA[...]]> holds the text of code blocks and links
        if self.skip or not data.startswith("CDATA["):
            return
        text = data[6:]
        if "\n" in text:
            self.flush()
            self.code(text)
        else:
            self.buf.append(text)


def storage_to_markdown(html: str) -> str:
    p = _Storage()
    p.feed(html)
    p.close()
    while p.cells:  # a table that was never closed still gives its text
        p.handle_endtag("td")
    while p.tables:
        p.handle_endtag("table")
    p.flush()
    return "\n\n".join(p.out)


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def docx_to_markdown(data: bytes, max_xml: int = 100_000_000) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if z.getinfo("word/document.xml").file_size > max_xml:
            raise ValueError("The document is too large.")
        xml = z.read("word/document.xml")
    if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:
        raise ValueError("The document declares XML entities.")
    body = ElementTree.fromstring(xml).find(f"{_W}body")
    out: list[str] = []

    def text_of(el: ElementTree.Element) -> str:
        parts = []
        for x in el.iter():
            if x.tag == f"{_W}t":
                parts.append(x.text or "")
            elif x.tag in {f"{_W}tab", f"{_W}br"}:
                parts.append(" ")
        return " ".join("".join(parts).split())

    for el in body if body is not None else []:
        if el.tag == f"{_W}p":
            text = text_of(el)
            style = el.find(f"{_W}pPr/{_W}pStyle")
            level = re.fullmatch(r"Heading([1-6])", style.get(f"{_W}val", "") if style is not None else "")
            if text:
                bullet = "- " if el.find(f"{_W}pPr/{_W}numPr") is not None and not level else ""
                out.append(("#" * int(level[1]) + " " if level else bullet) + text)
        elif el.tag == f"{_W}tbl":
            out.append(_table([[text_of(c) for c in r.findall(f"{_W}tc")] for r in el.findall(f"{_W}tr")]))
    return "\n\n".join(t for t in out if t)
