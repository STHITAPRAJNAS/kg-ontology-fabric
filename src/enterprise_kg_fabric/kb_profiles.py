"""
Word statistics per knowledge base: in how many passages does each word, and each pair of neighbouring
words, stand? With them a question can be sent to the right KBs before anything is searched. No LLM.

Ranking by words is CORI (Callan 1995), a known method for choosing among search indexes. The pairs
("proxima bank", "retry budget") are what finds names. Measured in docs/scale_results.md.

A profile holds hashes and counts, no text. It is kept per set of readers, so that nobody learns from the
choice that a hidden passage exists.
"""
from __future__ import annotations

import math
import zlib
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple

from pydantic import BaseModel, Field

from .chunk_clusters import _np

_COMMON = frozenset(
    "a an the and or of to in for with is are was were be been by on at from that this it as its their our we i you they do does "
    "did how what when where which who why should would could can may must not no if then than into about after before any all us "
    "re my your me have has had there so also but s t".split()
)
_BLOCK = 20_000  # passages counted at once


class KBProfile(BaseModel):
    """`keys` are sorted 32-bit hashes (uint32), `counts` the number of passages with each (uint16)."""

    kb_id: str
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    passages: int = 0
    words: int = 0
    keys: bytes = b""
    counts: bytes = b""


class _WordsOnly(dict[int, int]):
    """For `str.translate`: what belongs to no word becomes a space."""

    def __missing__(self, char: int) -> int:
        self[char] = char if chr(char).isalnum() else 32
        return self[char]


_WORDS_ONLY = _WordsOnly()


def split_words(text: str) -> list[str]:
    """Letters and digits, in lower case. A thousand passages per question go through here, so no regular expression."""
    return text.lower().translate(_WORDS_ONLY).split()


def telling_words(tokens: Sequence[str]) -> list[str]:
    return [w for w in tokens if w not in _COMMON]


def telling_pairs(tokens: Sequence[str]) -> list[str]:
    return [f"{a} {b}" for a, b in zip(tokens, tokens[1:]) if a not in _COMMON and b not in _COMMON and len(a) > 1 and len(b) > 1]


def _hash(term: str) -> int:
    return zlib.crc32(term.encode())


def _add_up(keys: Any, counts: Any) -> tuple[Any, Any]:
    np = _np()
    out, where = np.unique(keys, return_inverse=True)
    return out, np.bincount(where, weights=counts, minlength=len(out)).astype(np.int64)


class ProfileBuilder:
    """Counts passage by passage. A pair that stands in one passage only is not kept: that is three quarters of all pairs."""

    def __init__(self, kb_id: str) -> None:
        self.kb_id = kb_id
        self.groups: dict[tuple[str, ...], _Counter] = {}

    def add(self, text: str, acl_groups: Sequence[str]) -> None:
        readers = tuple(sorted({str(g).lower() for g in acl_groups})) or ("public",)
        self.groups.setdefault(readers, _Counter()).add(text)

    def finish(self) -> list[KBProfile]:
        np = _np()
        out = []
        for readers, c in sorted(self.groups.items()):
            c.close()
            parts = [c.done[False]] if c.done[False] is not None else []
            if c.done[True] is not None:
                keys, counts = c.done[True]
                parts.append((keys[counts >= 2], counts[counts >= 2]))
            keys, counts = (
                _add_up(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])) if parts else (np.empty(0), np.empty(0))
            )
            out.append(_pack(self.kb_id, list(readers), c.passages, c.words, keys, counts))
        return out


class _Counter:
    def __init__(self) -> None:
        self.passages = self.words = 0
        self.done: dict[bool, tuple[Any, Any] | None] = {False: None, True: None}  # words, pairs
        self.open: dict[bool, list[int]] = {False: [], True: []}

    def add(self, text: str) -> None:
        tokens = split_words(text)
        self.passages += 1
        self.words += len(tokens)
        self.open[False].extend({_hash(w) for w in telling_words(tokens)})
        self.open[True].extend({_hash(p) for p in telling_pairs(tokens)})
        if self.passages % _BLOCK == 0:
            self.close()

    def close(self) -> None:
        np = _np()
        for kind, items in self.open.items():
            if not items:
                continue
            keys, counts = np.array(items, dtype=np.uint32), np.ones(len(items), dtype=np.int64)
            before = self.done[kind]
            if before is not None:
                keys, counts = np.concatenate([before[0], keys]), np.concatenate([before[1], counts])
            self.done[kind] = _add_up(keys, counts)
            self.open[kind] = []


def profile_passages(kb_id: str, passages: Iterable[tuple[str, Sequence[str]]]) -> list[KBProfile]:
    """One profile per set of readers, from (text, acl_groups)."""
    builder = ProfileBuilder(kb_id)
    for text, acls in passages:
        builder.add(text, acls)
    return builder.finish()


def _pack(kb_id: str, acls: list[str], passages: int, words: int, keys: Any, counts: Any) -> KBProfile:
    np = _np()
    return KBProfile(
        kb_id=kb_id, acl_groups=acls, passages=passages, words=words,
        keys=np.asarray(keys).astype("<u4").tobytes(), counts=np.minimum(counts, 65535).astype("<u2").tobytes(),
    )


def merge_profiles(profiles: Sequence[KBProfile]) -> KBProfile:
    """Adds up profiles of one KB: of several sets of readers, or of old and new passages."""
    np = _np()
    if len(profiles) == 1:
        return profiles[0]
    keys, counts = _add_up(
        np.concatenate([np.frombuffer(p.keys, dtype="<u4") for p in profiles]),
        np.concatenate([np.frombuffer(p.counts, dtype="<u2") for p in profiles]),
    )
    first = profiles[0]
    return _pack(first.kb_id, first.acl_groups, sum(p.passages for p in profiles), sum(p.words for p in profiles), keys, counts)


def add_passages(old: Sequence[KBProfile], new: Sequence[KBProfile]) -> list[KBProfile]:
    by_readers: dict[tuple[str, ...], list[KBProfile]] = {}
    for p in [*old, *new]:
        by_readers.setdefault(tuple(p.acl_groups), []).append(p)
    return [merge_profiles(ps) for ps in by_readers.values()]


def rank_by_words(
    query: str, profiles: Mapping[str, Sequence[KBProfile]]
) -> tuple[dict[str, float], dict[str, float], dict[str, list[tuple[str, int]]]]:
    """
    Per KB a score for the words of the question, one for its word pairs, and the pairs found with their number of
    passages. KBs without a match are left out. `profiles` holds only what the caller may read.
    """
    np = _np()
    tokens = split_words(query)
    words, pairs = list(dict.fromkeys(telling_words(tokens))), list(dict.fromkeys(telling_pairs(tokens)))
    terms = [*words, *pairs]
    kbs = [(kb, ps) for kb, ps in profiles.items() if sum(p.passages for p in ps)]
    if not terms or not kbs:
        return {}, {}, {}
    wanted = np.array([_hash(t) for t in terms], dtype=np.uint32)
    df = np.zeros((len(kbs), len(terms)))
    for row, (_, ps) in enumerate(kbs):
        for p in ps:
            keys = np.frombuffer(p.keys, dtype="<u4")
            if len(keys):
                at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
                df[row] += np.where(keys[at] == wanted, np.frombuffer(p.counts, dtype="<u2")[at], 0)
    size = np.array([sum(p.passages for p in ps) for _, ps in kbs], dtype=float)
    length = np.array([sum(p.words for p in ps) for _, ps in kbs], dtype=float)
    holds = (df > 0).sum(axis=0)
    n, w = len(kbs), len(words)

    used = holds[:w] > 0
    rarity = np.log((n + 0.5) / np.maximum(holds[:w], 1)) / math.log(n + 1)
    here = df[:, :w] / (df[:, :w] + 50 + 150 * (length / max(length.mean(), 1.0))[:, None])
    by_word = (np.where(used, 0.4 + 0.6 * here * rarity, 0.0)).sum(axis=1)

    rate = df[:, w:] / size[:, None]
    top = rate.max(axis=0, initial=0.0)
    by_pair = (np.log((n + 1) / (holds[w:] + 0.5)) * rate / np.where(top > 0, top, 1.0)).sum(axis=1)

    has_word, has_pair = (df[:, :w] > 0).any(axis=1), (df[:, w:] > 0).any(axis=1)
    return (
        {kb: float(by_word[i]) for i, (kb, _) in enumerate(kbs) if has_word[i]},
        {kb: float(by_pair[i]) for i, (kb, _) in enumerate(kbs) if has_pair[i]},
        {
            kb: sorted(((t, int(c)) for t, c in zip(pairs, df[i, w:].tolist()) if c), key=lambda x: (holds[w + pairs.index(x[0])], x[0]))
            for i, (kb, _) in enumerate(kbs)
            if has_pair[i]
        },
    )


def fuse_ranks(rankings: Iterable[tuple[Mapping[str, float], float]], k: int = 10) -> dict[str, float]:
    """Reciprocal rank fusion of (scores, weight). Being absent from a ranking adds nothing."""
    out: dict[str, float] = {}
    for scores, weight in rankings:
        for rank, kb in enumerate(sorted(scores, key=lambda x: (-scores[x], x))):
            out[kb] = out.get(kb, 0.0) + weight / (k + rank)
    return out


class WordCounts(NamedTuple):
    """How common the words of a question are in the passages that the caller may read."""

    passages: int
    avg_words: float
    holding: dict[str, int]


def count_words(query: str, profiles: Iterable[KBProfile]) -> WordCounts | None:
    np = _np()
    words = list(dict.fromkeys(telling_words(split_words(query))))
    wanted = np.array([_hash(w) for w in words], dtype=np.uint32)
    held, passages, total = np.zeros(len(words)), 0, 0
    for p in profiles:
        passages, total = passages + p.passages, total + p.words
        keys = np.frombuffer(p.keys, dtype="<u4")
        if len(keys) and len(words):
            at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
            held += np.where(keys[at] == wanted, np.frombuffer(p.counts, dtype="<u2")[at], 0)
    return WordCounts(passages, total / passages, {w: int(n) for w, n in zip(words, held)}) if passages else None


def keyword_scores(query: str, texts: Sequence[str], counts: WordCounts | None) -> list[float]:
    """BM25 of a few passages. `counts` says how rare a word is; without it, the passages themselves do."""
    words = list(dict.fromkeys(telling_words(split_words(query))))
    split = [split_words(t) for t in texts]
    if counts is None:
        sets = [set(s) for s in split]
        counts = WordCounts(len(texts), sum(map(len, split)) / max(1, len(split)), {w: sum(w in s for s in sets) for w in words})
    weight = {w: math.log(1 + (counts.passages - n + 0.5) / (n + 0.5)) for w in words for n in [min(counts.holding.get(w, 0), counts.passages)]}
    out, words_set = [], set(words)
    for s in split:
        long = 1.2 * (0.25 + 0.75 * len(s) / max(1.0, counts.avg_words))
        there = words_set.intersection(s)
        out.append(sum(weight[w] * n * 2.2 / (n + long) for w in words if w in there for n in (s.count(w),)) if there else 0)
    return out
