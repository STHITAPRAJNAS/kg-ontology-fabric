"""
Numbers the lines and sentences of a passage, so that a model names its evidence instead of copying it.

Small models copy badly: they change words, join lines, or quote the prompt. Here the model answers with
a line number and the quote is cut out of the source by code, so it is always the exact text.

The idea of evidence units that are cited by id comes from ontology-anything (Apache-2.0,
`src/pipeline/grounded_v2/compact.rs`). The code here is our own.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

_LONG_LINE = 220
_MAX_SPAN = 700
_REFERS_BACK = re.compile(
    r"\b(?:he|she|it|they|him|her|them|his|hers|its|their|who|I|we|my|our|"
    r"(?:the|this|that)\s+(?:company|firm|group|team|person|project|system|service|tool|product|document|same))\b",
    re.I,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)(?<!\betc\.)(?<!\b[A-Z]\.)(?:[\"')\]*_]+)?\s+(?=[\"'(\[*`_-]*[A-Z0-9])")
_NO_CONTENT = re.compile(r"^[\W_]*$")
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_HEADING = re.compile(r"^\s*(?:#{1,6}|h[1-6]\.)\s")
_LIST_INTRO = re.compile(r"^.{1,100}:[\s*_]*$")
_EMOJI_CODE = re.compile(r":\w+:\s*$")
_LIST_ITEM = re.compile(r"^\s*(?:[-*•+]|\(?\d{1,2}[.)]|\[[ x]\])\s")


@dataclass(frozen=True)
class EvidenceUnit:
    start: int
    end: int
    shown: str
    lead_in: int | None = None  # index of the heading or "...:" line this unit stands under
    first: int | None = None  # index of the first sentence of the same line, which names the speaker of a chat turn


def _cells(row: str) -> list[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def split_units(body: str) -> list[EvidenceUnit]:
    """The parts of `body` that can state a fact, in order. Every part is an exact slice of `body`."""
    # Text that went through JSON twice has its line breaks as the two characters \ and n
    breaks = r"\n|\\n" if body.count("\\n") >= 2 else r"\n"
    units: list[EvidenceUnit] = []
    heading: int | None = None  # the last title
    lead_in: int | None = None  # the "...:" line of a list, for the items of that list only, else the title
    header: list[str] = []
    at = 0
    for line in re.split(f"({breaks})", body):
        start, at = at, at + len(line)
        if not line.strip() or line == "\\n":
            continue
        if _NO_CONTENT.match(line):
            continue
        if _TABLE_ROW.match(line):
            cells = _cells(line)
            if len(header) != len(cells):
                header = cells
                units.append(EvidenceUnit(start, at, line.strip(), lead_in))
                continue
            shown = " | ".join(f"{h}: {c}" for h, c in zip(header, cells) if c)
            units.append(EvidenceUnit(start, at, shown, lead_in))
            continue
        header = []
        if not _LIST_ITEM.match(line) and lead_in != len(units) - 1:
            lead_in = heading
        cuts = [0]
        if len(line) > _LONG_LINE:
            cuts += [m.end() for m in _SENTENCE_END.finditer(line)]
        cuts.append(len(line))
        first = len(units)
        for a, b in zip(cuts, cuts[1:]):
            text = line[a:b]
            if _NO_CONTENT.match(text):
                continue
            a += len(text) - len(text.lstrip())
            b -= len(text) - len(text.rstrip())
            units.append(EvidenceUnit(start + a, start + b, text.strip(), lead_in, first))
        if _HEADING.match(line):
            heading = lead_in = len(units) - 1
        elif _LIST_INTRO.match(line) and not _EMOJI_CODE.search(line):
            lead_in = len(units) - 1
    return units


def numbered(units: list[EvidenceUnit]) -> str:
    return "\n".join(f"[{i}] {u.shown}" for i, u in enumerate(units, 1))


def evidence_span(units: list[EvidenceUnit], index: int, names_both: Callable[[int, int], bool]) -> tuple[int, int]:
    """
    Start and end of the text that proves a fact stated in unit `index`. A list item often leaves one end
    to the line it stands under, and "he", "it" or "the company" stand for a name some sentences before. Then
    the span starts at the nearest earlier part that names it, so the whole proof is in the quote.
    `names_both(start, end)` says whether both ends of the fact are named in that part of the text.
    """
    unit = units[index]
    if names_both(unit.start, unit.end):
        return unit.start, unit.end
    if _REFERS_BACK.search(unit.shown):
        earlier = list(range(index - 1, -1, -1))
    else:
        earlier = [i for i in (index - 1, unit.first, unit.lead_in) if i is not None and 0 <= i < index]
    for i in earlier:
        start = units[i].start
        if unit.end - start <= _MAX_SPAN and names_both(start, unit.end):
            return start, unit.end
    return unit.start, unit.end
