"""
The scoring rules of ontology-anything's public benchmark, rewritten in Python.

Their `ontology_bench` program only scores its own runs, so it cannot score another tool. This file
follows their Rust code line by line (commit 83b10846): `src/bench/accuracy.rs` for the scores,
`src/pipeline/grounded_v2/verify.rs` for `normalize`, `find_exact` and `split_sentences`.
`public_bench.py check` proves that it gives the numbers they published.

  entity     right if a gold entity has the same type and shares one name or alias with it
  relation   right if a gold relation has the same type, and both ends are right entities
  repeated   a second hit on the same gold fact counts as wrong
  unsupported  a wrong entity whose name is nowhere in the text, or a wrong relation whose two names
             never stand within three sentences of each other

Left out: their rule for audio files, which joins words. The public benchmark has no audio.
"""
from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import regex  # knows the same Unicode properties as Rust's char methods; `re` does not

_ALNUM = regex.compile(r"[\p{Alphabetic}\p{N}]")
_SPACE = regex.compile(r"\p{White_Space}")
_SEPARATORS = set("-_/|()[]{}:;\"“”·•–—\u3001\u3002'’,")
_ASCII_DIGITS = set("0123456789")


def _alnum(c: str) -> bool:
    return bool(_ALNUM.match(c))


def _space(c: str) -> bool:
    return bool(_SPACE.match(c))


def _ascii_alnum(c: str) -> bool:
    return c.isascii() and c.isalnum()


def normalize(text: str) -> str:
    """Lower case, one space between words, no punctuation. `1,000` becomes `1000`."""
    src = unicodedata.normalize("NFC", text)
    out: list[str] = []
    gap = False
    for i, c in enumerate(src):
        if _alnum(c):
            if gap and out:
                out.append(" ")
            gap = False
            out.append(c.lower())
        elif c in ",." and 0 < i < len(src) - 1 and src[i - 1] in _ASCII_DIGITS and src[i + 1] in _ASCII_DIGITS:
            continue
        elif _space(c) or c in _SEPARATORS:
            gap = True
        # Other marks, such as a full stop after a word, vanish without leaving a space
    return "".join(out)


def contains_name(text: str, name: str) -> bool:
    """Both normalized. `ann` is in `ann lee` but not in `annual`. Other scripts need no word edge."""
    at = text.find(name) if name else -1
    while at >= 0:
        end = at + len(name)
        left = at == 0 or not (_ascii_alnum(text[at - 1]) and _ascii_alnum(text[at]))
        right = end == len(text) or not (_ascii_alnum(text[end]) and _ascii_alnum(text[end - 1]))
        if left and right:
            return True
        at = text.find(name, at + 1)
    return False


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    start = 0

    def add(piece: str) -> None:
        if any(_alnum(c) for c in piece):
            out.append(piece)

    for i, c in enumerate(text):
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if c == "\n":
            ends = True
        elif c in ".!?。？！":
            in_number = c == "." and i > 0 and text[i - 1] in _ASCII_DIGITS and nxt != "" and nxt in _ASCII_DIGITS
            ends = not in_number and (nxt == "" or _space(nxt))
        else:
            ends = False
        if ends:
            add(text[start : i + 1])
            start = i + 1
    add(text[start:])
    return out


@dataclass
class Counts:
    """What one document adds to the totals."""

    ent_tp: int = 0
    ent_fp: int = 0
    ent_fn: int = 0
    rel_tp: int = 0
    rel_fp: int = 0
    rel_fn: int = 0
    facts: int = 0
    unsupported: int = 0

    def __add__(self, other: Counts) -> Counts:
        return Counts(**{k: v + getattr(other, k) for k, v in asdict(self).items()})


def _names(name: str, aliases: Iterable[str] = ()) -> set[str]:
    return {n for n in map(normalize, (name, *aliases)) if n}


def score_document(gold: dict[str, Any], text: str, output: dict[str, Any]) -> Counts:
    """`output` holds `entities` (type, name, aliases) and `relations` (type, source, target)."""
    c = Counts()
    gold_names = [_names(e["name"], e.get("aliases") or ()) for e in gold["entities"]]
    sentences = [normalize(s) for s in split_sentences(text)]

    def gold_entities(names: set[str], type_: str | None = None) -> list[int]:
        return [
            i
            for i, e in enumerate(gold["entities"])
            if (type_ is None or e["type"] == type_) and gold_names[i] & names
        ]

    def mentions(names: set[str]) -> list[int]:
        return [i for i, s in enumerate(sentences) if any(contains_name(s, n) for n in names)]

    found: set[int] = set()
    for e in output["entities"]:
        c.facts += 1
        names = _names(e["name"], e.get("aliases") or ())
        hits = gold_entities(names, e["type"])
        new = next((i for i in hits if i not in found), None)
        if new is not None:
            found.add(new)
            c.ent_tp += 1
        else:
            c.ent_fp += 1
            c.unsupported += not hits and not mentions(names)
    c.ent_fn = len(gold["entities"]) - len(found)

    gold_relations = [
        (r["type"], set(gold_entities(_names(r["source"]))), set(gold_entities(_names(r["target"]))))
        for r in gold["relations"]
    ]
    found = set()
    for r in output["relations"]:
        c.facts += 1
        s_names = _names(r["source"]["name"], r["source"].get("aliases") or ())
        t_names = _names(r["target"]["name"], r["target"].get("aliases") or ())
        s = set(gold_entities(s_names, r["source"]["type"]))
        t = set(gold_entities(t_names, r["target"]["type"]))
        hits = [i for i, (ty, gs, gt) in enumerate(gold_relations) if ty == r["type"] and gs & s and gt & t]
        new = next((i for i in hits if i not in found), None)
        if new is not None:
            found.add(new)
            c.rel_tp += 1
        else:
            c.rel_fp += 1
            if not hits:
                at_t = mentions(t_names)
                c.unsupported += not any(abs(a - b) <= 2 for a in mentions(s_names) for b in at_t)
    c.rel_fn = len(gold["relations"]) - len(found)
    return c


METRICS = ("entity_f1", "relation_f1", "unsupported_share")


def _ratio(a: Any, b: Any) -> Any:
    """a / b, and 0 where b is 0, as in their code."""
    return np.divide(a, b, out=np.zeros_like(np.asarray(a, dtype=float)), where=np.asarray(b) != 0)


def _table(counts: Sequence[Counts]) -> dict[str, np.ndarray]:
    return {k: np.array([getattr(c, k) for c in counts], dtype=float) for k in Counts.__dataclass_fields__}


def _metric(t: dict[str, Any], name: str) -> Any:
    if name == "unsupported_share":
        return _ratio(t["unsupported"], t["facts"])
    k = name[:3]
    # The same as 2PR / (P + R)
    return _ratio(2 * t[f"{k}_tp"], 2 * t[f"{k}_tp"] + t[f"{k}_fp"] + t[f"{k}_fn"])


def summary(counts: Sequence[Counts]) -> dict[str, Any]:
    """Counts of all documents added up first, then the scores, as they do it."""
    total = sum(counts, Counts())
    t = {k: np.array(float(v)) for k, v in asdict(total).items()}
    out: dict[str, Any] = {"documents": len(counts), **asdict(total)}
    for k in ("ent", "rel"):
        name = {"ent": "entity", "rel": "relation"}[k]
        out[f"{name}_precision"] = float(_ratio(t[f"{k}_tp"], t[f"{k}_tp"] + t[f"{k}_fp"]))
        out[f"{name}_recall"] = float(_ratio(t[f"{k}_tp"], t[f"{k}_tp"] + t[f"{k}_fn"]))
    return out | {m: float(_metric(t, m)) for m in METRICS}


def paired_bootstrap(
    ours: Sequence[Counts], theirs: Sequence[Counts], rounds: int = 10_000, seed: int = 20261224
) -> dict[str, dict[str, Any]]:
    """
    95% intervals. Every round draws documents with replacement and scores both systems on the same
    draw, so a hard document is hard for both. `ours_minus_theirs` is the interval that decides.
    """
    if len(ours) != len(theirs) or not ours:
        raise ValueError("both systems need the same documents, at least one")
    n = len(ours)
    draws = np.random.default_rng(seed).integers(0, n, size=(rounds, n))
    a = {k: v[draws].sum(axis=1) for k, v in _table(ours).items()}
    b = {k: v[draws].sum(axis=1) for k, v in _table(theirs).items()}

    def interval(x: np.ndarray) -> list[float]:
        return [round(float(q), 4) for q in np.percentile(x, [2.5, 97.5])]

    out = {}
    for m in METRICS:
        x, y = _metric(a, m), _metric(b, m)
        out[m] = {"ours": interval(x), "theirs": interval(y), "ours_minus_theirs": interval(x - y)}
    return out
