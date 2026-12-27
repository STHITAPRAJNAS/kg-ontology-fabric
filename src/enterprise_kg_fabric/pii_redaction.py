"""
Masks personal data and secrets in what leaves the service.

Documents and tables are stored and searched as their source holds them. Card numbers, social security
numbers, bank accounts and secrets are replaced in every answer of the REST API and the MCP server, in
exports and on the command line, and in every request to a language model or a hosted embedding model.

A password or a number of nine digits is only known by the words before it. What is taken out of a text
(a name, a quote, a claim, an answer of a model) loses these words, and the last step would not find it.
So such parts are covered with what the whole text shows, before they are stored: see `cover`.
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import re
import zipfile
from collections import Counter
from enum import Enum
from functools import cache
from typing import Any, Callable, Iterator

from pydantic import BaseModel, Field


class PIIRedactionMode(str, Enum):
    """What a found value is replaced with."""

    REPLACE_TAG = "replace_tag"  # e.g. <US_SSN>, <EMAIL_ADDRESS>, <BEARER_JWT_TOKEN>
    HMAC_PSEUDONYMIZE = "hmac_pseudonymize"  # Deterministic keyed token e.g. <EMAIL_ADDRESS_9f3a1c2b> for safe cross-KB linkage
    MASK = "mask"  # Partial masking e.g. ***-**-6789


class PIIDetectionSpan(BaseModel):
    entity_type: str
    start: int
    end: int
    score: float
    engine: str = "patterns"


class PIIRedactionResult(BaseModel):
    scrubbed_text: str
    redaction_counts: dict[str, int] = Field(default_factory=dict)
    total_redactions: int = 0
    engine_used: str = "patterns"
    protected_technical_tokens_preserved: int = 0


# Technical enterprise identifiers that stock NLP/Presidio PII models often misclassify
# as PHONE_NUMBER, US_SSN, US_DRIVER_LICENSE, or IP_ADDRESS.
_PROTECTED_TECHNICAL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bCVE-\d{4}-\d{3,7}\b", re.I),
    re.compile(r"\bINC-\d{3,8}\b", re.I),
    re.compile(r"\bCC-\d{2,5}(?:-[A-Za-z0-9]+)*\b", re.I),
    re.compile(r"\bPCI-DSS-\d+(?:\.\d+)*\b", re.I),
    re.compile(r"\bGDPR-Article-\d+(?:\.\d+)*\b", re.I),
    re.compile(r"\bISO-\d{4,5}(?:-\d+)?\b", re.I),
    re.compile(r"\bSOC2-Type-I{1,2}\b", re.I),
    re.compile(r"\bWAF-[A-Za-z0-9\-]+\b", re.I),
    re.compile(r"\bSLA-[A-Za-z0-9\-]+\b", re.I),
    re.compile(r"\b(?:us|eu|ap|sa|ca|me|af)-(?:east|west|central|north|south|northeast|southeast)-\d\b", re.I),
]

# Values with a fixed form. A group named `v` is the part to replace, when words around it must stay.
# A number is not taken out of a longer number, a decimal or a word.
_START, _STOP = r"(?<![\w.])", r"(?![\w]|\.\d)"
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("PRIVATE_KEY", re.compile(r"-{5}BEGIN [A-Z ]*PRIVATE" + r" KEY-{5}[\s\S]*?(?:-{5}END [A-Z ]*PRIVATE KEY-{5}|\Z)")),
    ("BEARER_JWT_TOKEN", re.compile(r"\bBearer\s+(?P<v>[A-Za-z0-9\-_.]{18,})")),
    ("AWS_ACCESS_KEY_ID", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    (
        "GENERIC_API_SECRET",
        re.compile(
            r"\b(?:api[_-]?key|client[_-]?secret|db[_-]?password|password|secret[_-]?token)[\"\']?\s*[:=]\s*[\"\']?"
            r"(?P<v>[A-Za-z0-9\-_./+]{10,})", re.I,
        ),
    ),
    ("US_SSN", re.compile(_START + r"(?!000|666|9\d\d)\d{3}([- ])(?!00)\d{2}\1(?!0000)\d{4}" + _STOP)),
    ("US_SSN", re.compile(r"\b(?:SSN|social security(?: number| no\.?)?)\W{1,5}(?:is\s+)?(?P<v>\d{9})\b", re.I)),
    # Visa, Mastercard, American Express, Discover, Diners Club and JCB, with or without spaces
    ("CREDIT_CARD", re.compile(_START + r"(?:4|5[1-5]|2[2-7]|3[04-9]|6[045])(?:[ -]?\d){11,17}")),
    ("IBAN_CODE", re.compile(_START + r"[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,30}")),
    ("US_BANK_NUMBER", re.compile(r"\bbank account(?: number| no\.?)?\W{1,5}(?:is\s+)?(?P<v>\d{6,17})\b", re.I)),
    ("EMAIL_ADDRESS", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("PHONE_NUMBER", re.compile(_START + r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}" + _STOP)),
    ("IP_ADDRESS", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b")),
]
_FIXED_FORM = frozenset(kind for kind, _ in _PATTERNS)
_SPACY_MODEL = "en_core_web_lg"  # what Presidio loads by default


def _luhn(value: str) -> bool:
    digits = [int(c) for c in value if c.isdigit()][::-1]
    return 13 <= len(digits) <= 19 and sum(d if i % 2 == 0 else sum(divmod(2 * d, 10)) for i, d in enumerate(digits)) % 10 == 0


def _iban(value: str) -> bool:
    v = value.replace(" ", "")
    return 15 <= len(v) <= 34 and int("".join(str(int(c, 36)) for c in v[4:] + v[:4])) % 97 == 1


_VALID = {"CREDIT_CARD": _luhn, "IBAN_CODE": _iban}


def _find(kind: str, pattern: re.Pattern[str], text: str) -> Iterator[tuple[int, int]]:
    valid = _VALID.get(kind)
    at = 0
    while m := pattern.search(text, at):
        start, end = m.span("v") if "v" in pattern.groupindex else m.span()
        at = m.end()
        if valid is not None:
            # What follows a number can look like more of it: "4111 1111 1111 1111 12/27"
            ends = (e for e in range(end, start + 12, -1) if text[e - 1].isalnum() and not text[e : e + 1].isalnum())
            end = next((e for e in ends if valid(text[start:e])), 0)
            at = end or m.start() + 1
            if not end:
                continue
        yield start, end


@cache
def _presidio_analyzer() -> Any:
    """One for the whole process: it holds a language model of 600 MB. That is never downloaded here."""
    try:
        import spacy
        from presidio_analyzer import AnalyzerEngine
    except ImportError:
        raise ValueError("PII_ENTITIES asks for data that only Presidio finds. Install the extra `pii`") from None
    if not spacy.util.is_package(_SPACY_MODEL):
        raise ValueError(f"PII_ENTITIES asks for data that only Presidio finds. Run: python -m spacy download {_SPACY_MODEL}")
    return AnalyzerEngine()


class Cover:
    """Replaces the values that one text was found to hold, in anything taken from it. False if there are none."""

    def __init__(self, tags: dict[str, str], tag_names_one: bool) -> None:
        self._tags = {v.lower(): t for v, t in tags.items()}
        self._one = tag_names_one
        longest_first = sorted(self._tags, key=len, reverse=True)
        self._any = re.compile(rf"(?<!\w)(?:{'|'.join(map(re.escape, longest_first))})(?!\w)", re.I) if tags else None

    def __bool__(self) -> bool:
        return self._any is not None

    def __call__(self, part: Any) -> Any:
        if self._any is None:
            return part
        if isinstance(part, str):
            return self._any.sub(lambda m: self._tags[m.group().lower()], part)
        if isinstance(part, dict):
            return {k: self(v) for k, v in part.items()}
        return [self(v) for v in part] if isinstance(part, (list, tuple)) else part

    def hides(self, name: str) -> bool:
        """The name holds a value, and its tag does not say which one: `<US_SSN>` is not a thing in a graph."""
        return not self._one and self(name) != name


class PresidioPIIRedactor:
    """
    Finds and replaces personal data and secrets in a text or in an answer.

    Values with a fixed form are found by the patterns above. Microsoft Presidio is used only when
    `entities` asks for something without one, such as names of people (`PERSON`). By default names,
    email addresses and phone numbers stay readable, because they say who owns or approved something.
    """

    DEFAULT_ENTITIES: list[str] = [
        "US_SSN",
        "CREDIT_CARD",
        "IBAN_CODE",
        "US_BANK_NUMBER",
        "BEARER_JWT_TOKEN",
        "AWS_ACCESS_KEY_ID",
        "PRIVATE_KEY",
        "GENERIC_API_SECRET",
    ]

    def __init__(
        self,
        mode: PIIRedactionMode = PIIRedactionMode.REPLACE_TAG,
        entities: list[str] | None = None,
        score_threshold: float = 0.70,
        hmac_secret_key: str | None = None,
        language: str = "en",
        custom_allow_list: list[str] | None = None,
    ):
        if mode == PIIRedactionMode.HMAC_PSEUDONYMIZE and not hmac_secret_key:
            raise ValueError("hmac_pseudonymize needs PII_HMAC_SECRET_KEY: with a known key, anyone can test who a pseudonym is")
        self.mode = mode
        self.entities = entities or list(self.DEFAULT_ENTITIES)
        self.score_threshold = score_threshold
        self.hmac_secret_key = (hmac_secret_key or "").encode("utf-8")
        self.language = language
        self.custom_allow_list = set(custom_allow_list or [])
        self.counts: Counter[str] = Counter()  # what was masked since the start, by kind
        self._free_form = [e for e in self.entities if e not in _FIXED_FORM]
        self._analyzer: Any = _presidio_analyzer() if self._free_form else None

    @property
    def engine_name(self) -> str:
        return "patterns" if self._analyzer is None else "patterns+presidio"

    def _find_protected_spans(self, text: str) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        for pat in _PROTECTED_TECHNICAL_PATTERNS:
            for m in pat.finditer(text):
                spans.append((m.start(), m.end()))
        for token in self.custom_allow_list:
            if not token:
                continue
            for m in re.finditer(re.escape(token), text, re.I):
                spans.append((m.start(), m.end()))
        return spans

    @staticmethod
    def _overlaps_any(start: int, end: int, protected_spans: list[tuple[int, int]]) -> bool:
        for p_start, p_end in protected_spans:
            if start < p_end and end > p_start:
                return True
        return False

    def _format_replacement(self, entity_type: str, raw_value: str) -> str:
        if self.mode == PIIRedactionMode.HMAC_PSEUDONYMIZE:
            digest = hmac.new(
                self.hmac_secret_key,
                f"{entity_type}:{raw_value.strip().lower()}".encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()[:8]
            return f"<{entity_type}_{digest}>"
        if self.mode == PIIRedactionMode.MASK:
            if len(raw_value) > 4:
                return ("*" * (len(raw_value) - 4)) + raw_value[-4:]
            return "****"
        return f"<{entity_type}>"

    def _find_spans(self, text: str, protected_spans: list[tuple[int, int]]) -> list[PIIDetectionSpan]:
        """What has to be replaced in the text, in order and without overlaps."""
        detected: list[PIIDetectionSpan] = []
        by_words: set[tuple[str, str]] = set()  # known only by the words before them
        for kind, pattern in _PATTERNS:
            if kind not in self.entities:
                continue
            for start, end in _find(kind, pattern, text):
                # Only a whole identifier is kept: `sla-team@bank.com` is an address, not an SLA
                if any(a <= start and end <= b for a, b in protected_spans):
                    continue
                detected.append(PIIDetectionSpan(entity_type=kind, start=start, end=end, score=1.0))
                if "v" in pattern.groupindex:
                    by_words.add((kind, text[start:end].rstrip(".-_/+")))
        for kind, value in by_words:  # the same value, further on in the text without these words
            for m in re.finditer(rf"(?<!\w){re.escape(value)}(?!\w)", text):
                detected.append(PIIDetectionSpan(entity_type=kind, start=m.start(), end=m.end(), score=1.0))
        if self._analyzer is not None:
            for res in self._analyzer.analyze(
                text=text, entities=self._free_form, language=self.language, score_threshold=self.score_threshold
            ):
                if not self._overlaps_any(res.start, res.end, protected_spans):
                    detected.append(
                        PIIDetectionSpan(entity_type=res.entity_type, start=res.start, end=res.end, score=float(res.score), engine="presidio")
                    )

        # Findings that overlap become one, so that no part of either stays in the text
        detected.sort(key=lambda d: (d.start, -d.score, -d.end))
        spans: list[PIIDetectionSpan] = []
        for span in detected:
            if not spans or span.start >= spans[-1].end:
                spans.append(span)
                continue
            last = spans[-1]
            best = span if span.score > last.score else last
            spans[-1] = best.model_copy(update={"start": last.start, "end": max(last.end, span.end)})
        return spans

    def analyze_and_redact(self, text: str) -> PIIRedactionResult:
        if not text:
            return PIIRedactionResult(scrubbed_text="", engine_used=self.engine_name)

        protected_spans = self._find_protected_spans(text)
        spans = self._find_spans(text, protected_spans)
        out, at = [], 0
        for span in spans:
            out += [text[at : span.start], self._format_replacement(span.entity_type, text[span.start : span.end])]
            at = span.end
        counts = Counter(span.entity_type for span in spans)
        self.counts.update(counts)
        return PIIRedactionResult(
            scrubbed_text="".join([*out, text[at:]]),
            redaction_counts=dict(counts),
            total_redactions=len(spans),
            engine_used=self.engine_name,
            protected_technical_tokens_preserved=len(protected_spans),
        )

    def scrub(self, text: str) -> str:
        return self.analyze_and_redact(text).scrubbed_text

    def _stays_out(self, kind: str, value: str) -> bool:
        """Not to be kept outside of its document: a secret, or data that nothing recognizes without its sentence."""
        if kind in self.DEFAULT_ENTITIES:
            return True
        return kind not in _FIXED_FORM and not self._find_spans(value, [])

    def cover(self, source: str) -> Cover:
        """For what is taken out of `source` and stored elsewhere: names, quotes and claims."""
        tags: dict[str, str] = {}
        for span in self._find_spans(source, self._find_protected_spans(source)) if source else []:
            value = source[span.start : span.end]
            if self._stays_out(span.entity_type, value):
                tag = self._format_replacement(span.entity_type, value)
                # A quote may hold one line of a long key
                tags |= {v: tag for part in (value, *value.split("\n")) if len(v := part.strip().rstrip(".")) > 5}
        return Cover(tags, self.mode == PIIRedactionMode.HMAC_PSEUDONYMIZE)

    def hide(self, *texts: str) -> tuple[list[str], Callable[..., str]]:
        """
        For a request to a model: the texts with a numbered tag such as `<US_SSN_1>` for each value, and a
        function that puts the values back into the reply. So the model never sees them, while quotes still
        match their source and two numbers stay two things. The same value has the same tag in all texts.

        With `secrets=False` the reply gets back only what may leave its document. Secrets stay tags.
        """
        tags: dict[tuple[str, str], str] = {}
        numbers: Counter[str] = Counter()
        hidden = []
        for text in texts:
            out, at = [], 0
            for span in self._find_spans(text, self._find_protected_spans(text)) if text else []:
                kind, value = span.entity_type, text[span.start : span.end]
                while (kind, value) not in tags:
                    numbers[kind] += 1
                    tag = f"<{kind}_{numbers[kind]}>"
                    if not any(tag in t for t in texts):  # a tag that a document already holds stays what it is
                        tags[kind, value] = tag
                out += [text[at : span.start], tags[kind, value]]
                at = span.end
            hidden.append("".join([*out, text[at:]]))
        values = {tag: value for (_, value), tag in tags.items()}
        kinds = {tag: kind for (kind, _), tag in tags.items()}

        def restore(reply: str, secrets: bool = True) -> str:
            if not values or not reply:
                return reply
            is_json = reply.lstrip()[:1] in ("{", "[")

            def original(m: re.Match[str]) -> str:
                value = values[m.group()]
                if not secrets and self._stays_out(kinds[m.group()], value):
                    return self._format_replacement(kinds[m.group()], value)
                if is_json:
                    return json.dumps(value, ensure_ascii=False)[1:-1]
                return m.group() if "\n" in value else value  # a key of many lines would break up the reply

            return re.sub("|".join(map(re.escape, values)), original, reply)

        return hidden, restore

    def mask(self, value: Any) -> Any:
        """The same answer with every text in it masked, keys and ids included. JSON inside a text stays valid JSON."""
        if isinstance(value, str):
            if value[:1] in ("{", "["):
                try:
                    inside = json.loads(value)
                except ValueError:
                    return self.scrub(value)
                masked = self.mask(inside)
                return value if masked == inside else json.dumps(masked, ensure_ascii=False)
            return self.scrub(value)
        if isinstance(value, dict):
            return {self.mask(k): self.mask(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.mask(v) for v in value]
        return value

    def mask_file(self, content: str | bytes) -> str | bytes:
        """An export: a text, or a zip archive of texts."""
        if isinstance(content, str):
            return self.mask(content)
        masked = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(content)) as old, zipfile.ZipFile(masked, "w", zipfile.ZIP_DEFLATED) as new:
            for item in old.infolist():
                new.writestr(self.scrub(item.filename), self.mask(old.read(item).decode("utf-8")))
        return masked.getvalue()
