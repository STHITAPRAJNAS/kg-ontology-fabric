"""
The ontology written as OKF files: one file per class (`type: Ontology Class`) or relation
(`type: Ontology Relation`), reviewed in Git and compiled into the schema (TBox).

OKF itself has no typed relations, so everything the format does not define sits under `x-kgfabric-`
keys, which OKF reserves for producers. The same keys without the prefix are accepted too.
OKF tolerates broken links and unknown keys. An ontology cannot, so `check_ontology_files` is stricter.
"""
from __future__ import annotations

import os
import posixpath
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Collection, Iterable, Mapping

import yaml

from .catalog_ingestor import DataPlatformCatalogIngestor
from .models import (
    EnterpriseCompiledTBox,
    OntologyClassDef,
    OntologyPropertyRule,
    OntologyRelationDef,
    OntologyRelationRule,
    OntologyStatus,
    utc_now_iso,
)
from .okf_bundles import (
    _is_reserved_okf_file,
    _normalize_okf_type_name,
    _normalize_predicate_name,
    _parse_okf_utc_timestamp,
    _resolve_upper_category,
    _split_frontmatter,
)
from .ontology_governance import CORE_META_CLASSES

PREFIX = "x-kgfabric-"
CLASS_TYPE = "OntologyClass"
RELATION_TYPE = "OntologyRelation"
SOURCE_ENV = "KG_FABRIC_ONTOLOGY_SOURCE"

_COMMON_KEYS = {"synonyms", "domain-path", "support"}
_CLASS_KEYS = _COMMON_KEYS | {
    "class", "parent", "category", "disjoint-with", "policies", "properties", "relations",
}
_RELATION_KEYS = _COMMON_KEYS | {"predicate", "domain", "range", "inverse", "functional", "transitive"}
_RELATION_RULE_KEYS = {"predicate", "target", "min", "max", "differs-from"}
_PROPERTY_RULE_KEYS = {"name", "required", "pattern"}


def files_are_the_source() -> bool:
    """True when a class that a build finds must wait until its file is approved."""
    raw = os.getenv(SOURCE_ENV, "builds").strip().lower() or "builds"
    if raw not in {"builds", "files"}:
        raise ValueError(f"{SOURCE_ENV} must be 'builds' or 'files', not '{raw}'.")
    return raw == "files"


def _class_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


@dataclass
class _File:
    path: str
    fm: dict[str, Any]
    is_class: bool
    name: str

    def get(self, key: str) -> Any:
        return self.fm.get(PREFIX + key, self.fm.get(key))

    def names(self, key: str) -> list[str]:
        raw = self.get(key)
        items = raw if isinstance(raw, list) else [] if raw is None else [raw]
        return [str(x).strip() for x in items if str(x).strip()]


@dataclass
class _Parsed:
    classes: dict[str, _File] = field(default_factory=dict)
    relations: dict[str, _File] = field(default_factory=dict)
    others: dict[str, str] = field(default_factory=dict)  # path -> title of any other OKF file
    problems: list[str] = field(default_factory=list)


@dataclass
class OntologyFiles:
    """The definitions compiled from the files, and the paths they came from."""

    classes: dict[str, OntologyClassDef]
    relations: dict[str, OntologyRelationDef]
    paths: dict[str, str]  # path -> class name or predicate


def ontology_file_type(fm: Mapping[str, Any] | None) -> str | None:
    raw = fm.get("type") if fm else None
    if not isinstance(raw, str) or not raw.strip():
        return None
    name = _normalize_okf_type_name(raw)
    return name if name in {CLASS_TYPE, RELATION_TYPE} else None


def _parse(files: Mapping[str, str]) -> _Parsed:
    out = _Parsed()
    for path in sorted(files):
        if not path.lower().endswith(".md") or _is_reserved_okf_file(path):
            continue
        try:
            fm, _ = _split_frontmatter(files[path], path)
            kind = ontology_file_type(fm)
        except ValueError as exc:
            out.problems.append(f"{path}: {exc}")
            continue
        if not fm or not isinstance(fm.get("type"), str):
            continue
        title = str(fm.get("title") or posixpath.basename(path)[:-3]).strip()
        if kind is None:
            out.others[path] = title
            continue
        is_class = kind == CLASS_TYPE
        f = _File(path, fm, is_class, "")
        raw_name = str(f.get("class" if is_class else "predicate") or title)
        try:
            f.name = _normalize_okf_type_name(raw_name) if is_class else _normalize_predicate_name(raw_name)
        except ValueError as exc:
            out.problems.append(f"{path}: {exc}")
            continue
        group = out.classes if is_class else out.relations
        if f.name in group:
            out.problems.append(f"{path}: '{f.name}' is already defined in {group[f.name].path}.")
            continue
        group[f.name] = f
    return out


class _Resolver:
    """Finds what a reference points at: a path from the bundle root or from the file, or a class name."""

    def __init__(self, parsed: _Parsed, known_classes: Collection[str]) -> None:
        self.class_by_path = {f.path: f.name for f in parsed.classes.values()}
        self.others = parsed.others
        self.class_by_key = {_class_key(n): n for n in known_classes}
        self.class_by_key.update({_class_key(n): n for n in parsed.classes})

    @staticmethod
    def _path(source: str, ref: str) -> str:
        ref = ref.split("#", 1)[0]
        base = "" if ref.startswith("/") else posixpath.dirname(source)
        return posixpath.normpath(posixpath.join(base, ref.lstrip("/")))

    def cls(self, source: str, ref: str) -> str | None:
        if ref.lower().endswith(".md") or "/" in ref:
            path = self._path(source, ref)
            return self.class_by_path.get(path) or self.class_by_path.get(f"{path}.md")
        return self.class_by_key.get(_class_key(ref))

    def policy(self, source: str, ref: str) -> str | None:
        path = self._path(source, ref)
        return self.others.get(path) or self.others.get(f"{path}.md")


def _ancestors(name: str, parent_of: Mapping[str, str | None]) -> list[str]:
    seen: list[str] = []
    cur = parent_of.get(name)
    while cur and cur != name and cur not in seen:
        seen.append(cur)
        cur = parent_of.get(cur)
    return seen


def _events(raw: Any) -> list[Any]:
    return raw if isinstance(raw, list) else [] if raw is None else [raw]


def _person_verified(fm: Mapping[str, Any]) -> bool:
    """A person checked the file after its last machine edit."""
    gen = fm.get("generated")
    gen_at = _parse_okf_utc_timestamp(gen.get("at")) if isinstance(gen, dict) else None
    for ev in _events(fm.get("verified")):
        if isinstance(ev, dict) and str(ev.get("by") or "").startswith("human:"):
            at = _parse_okf_utc_timestamp(ev.get("at"))
            if at is not None and (gen_at is None or at >= gen_at):
                return True
    return False


def _status(fm: Mapping[str, Any]) -> OntologyStatus:
    raw = str(fm.get("status") or "stable").strip().lower()
    if raw == "deprecated":
        return OntologyStatus.DEPRECATED
    if raw != "stable" or (fm.get("generated") and not _person_verified(fm)):
        return OntologyStatus.QUARANTINED_CANDIDATE
    return OntologyStatus.APPROVED


def _count(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"must be a whole number, not '{raw}'")
    return raw


def _compile(
    files: Mapping[str, str], tbox: EnterpriseCompiledTBox | None, kb_id: str, bundle_id: str
) -> tuple[OntologyFiles, list[str]]:
    parsed = _parse(files)
    problems = parsed.problems
    base_classes = tbox.classes if tbox is not None else {}
    base_relations = tbox.relations if tbox is not None else {}
    core_classes, core_relations = DataPlatformCatalogIngestor.get_catalog_tbox_definitions()
    refs = _Resolver(parsed, {*base_classes, *core_classes, *CORE_META_CLASSES})
    prefix = f"okf://{bundle_id}/"

    def say(f: _File, text: str) -> None:
        problems.append(f"{f.path}: {text}")

    def flag(f: _File, key: str) -> bool:
        raw = f.get(key)
        if raw is not None and not isinstance(raw, bool):
            say(f, f"'{key}' must be true or false.")
        return raw is True

    def classes_of(f: _File, key: str, raw: Any) -> list[str]:
        found: list[str] = []
        for ref in [str(x).strip() for x in _events(raw) if str(x).strip()]:
            name = refs.cls(f.path, ref)
            if name is None:
                say(f, f"'{key}' points at '{ref}', which is not a class file or a known class.")
            elif name not in found:
                found.append(name)
        return found

    for f in [*parsed.classes.values(), *parsed.relations.values()]:
        allowed = _CLASS_KEYS if f.is_class else _RELATION_KEYS
        for key in f.fm:
            if str(key).startswith(PREFIX) and str(key)[len(PREFIX):] not in allowed:
                say(f, f"unknown key '{key}'.")
        if not str(f.fm.get("description") or "").strip():
            say(f, "a description is required.")
        if str(f.fm.get("status") or "stable").strip().lower() not in {"draft", "stable", "deprecated"}:
            say(f, "status must be draft, stable or deprecated.")
        if f.fm.get("acl_groups"):
            say(f, "'acl_groups' has no effect here: everyone in the tenant can read the schema. Keep restricted wording out.")
        for ev in _events(f.fm.get("verified")):
            if not (isinstance(ev, dict) and ev.get("by") and _parse_okf_utc_timestamp(ev.get("at")) is not None):
                say(f, "'verified' needs who and when: `- {by: human:<id>, at: <time>}`.")
        if f.fm.get("generated") and str(f.fm.get("status") or "stable") == "stable" and not _person_verified(f.fm):
            say(f, "status is stable, but no person has verified it since it was generated.")
        old = (base_classes if f.is_class else base_relations).get(f.name)
        if old is not None and old.defined_in and not old.defined_in.startswith(prefix):
            say(f, f"'{f.name}' is already defined in {old.defined_in}.")
        if f.name in ({*core_classes, *CORE_META_CLASSES} if f.is_class else core_relations):
            say(f, f"'{f.name}' is built in and cannot be redefined.")

    # 1. Names: a synonym must not point at two classes or two relations.
    for group in (parsed.classes, parsed.relations):
        owner = {_class_key(n): n for n in group}
        for f in group.values():
            for syn in f.names("synonyms"):
                other = owner.setdefault(_class_key(syn), f.name)
                if other != f.name:
                    say(f, f"synonym '{syn}' already means '{other}' ({group[other].path}).")

    # 2. Hierarchy.
    parent_of: dict[str, str | None] = {n: c.parent_class for n, c in base_classes.items()}
    for f in parsed.classes.values():
        found = classes_of(f, "parent", f.get("parent"))
        if len(found) > 1:
            say(f, "a class can have one parent.")
        parent_of[f.name] = found[0] if found else None
    in_loop: set[str] = set()
    for f in parsed.classes.values():
        chain = _ancestors(f.name, parent_of)
        if parent_of.get(f.name) and parent_of.get(chain[-1]) == f.name or parent_of.get(f.name) == f.name:
            in_loop.add(f.name)
            say(f, f"the parents form a loop: {' > '.join([f.name, *chain, f.name])}.")

    def lineage(name: str) -> list[str]:
        return [name, *_ancestors(name, parent_of)]

    # 3. Relations that have their own file.
    relations: dict[str, OntologyRelationDef] = {}
    for f in parsed.relations.values():
        inverse = str(f.get("inverse") or "").strip()
        relations[f.name] = OntologyRelationDef(
            predicate=f.name,
            domain_path=str(f.get("domain-path") or ""),
            domain_classes=classes_of(f, "domain", f.get("domain")),
            range_classes=classes_of(f, "range", f.get("range")),
            description=str(f.fm.get("description") or "").strip(),
            synonyms=f.names("synonyms"),
            is_functional=flag(f, "functional"),
            is_transitive=flag(f, "transitive"),
            inverse_predicate=_normalize_predicate_name(inverse) if inverse else None,
            defined_in=prefix + f.path,
            source_kb_ids=[kb_id],
            confidence=0.98,
            status=_status(f.fm),
        )

    # 4. Classes and their rules.
    classes: dict[str, OntologyClassDef] = {}
    used: dict[str, OntologyRelationDef] = {}  # relations without a file
    for f in parsed.classes.values():
        rules: list[OntologyRelationRule] = []
        for item in _events(f.get("relations")):
            if not isinstance(item, dict) or not str(item.get("predicate") or "").strip():
                say(f, "each relation needs a 'predicate' and a 'target'.")
                continue
            pred = _normalize_predicate_name(str(item["predicate"]))
            for key in set(item) - _RELATION_RULE_KEYS:
                say(f, f"unknown key '{key}' in relation {pred}.")
            targets = classes_of(f, f"relation {pred}", item.get("target"))
            if not _events(item.get("target")):
                say(f, f"relation {pred} needs a 'target'.")
            if pred in {r.predicate for r in rules}:
                say(f, f"relation {pred} is listed twice. Give 'target' a list instead.")
                continue
            low = high = None
            for key in ("min", "max"):
                try:
                    n = _count(item.get(key))
                except ValueError as exc:
                    say(f, f"'{key}' of relation {pred} {exc}.")
                    continue
                low, high = (n, high) if key == "min" else (low, n)
            if low is not None and high is not None and low > high:
                say(f, f"'min' is larger than 'max' in relation {pred}.")
            other = str(item.get("differs-from") or "").strip()
            rules.append(
                OntologyRelationRule(
                    predicate=pred, target_classes=targets, min_count=low, max_count=high,
                    differs_from=_normalize_predicate_name(other) if other else None,
                )
            )
            own = relations.get(pred)
            if own is not None:
                if own.domain_classes and not set(lineage(f.name)) & set(own.domain_classes):
                    say(f, f"relation {pred} does not start at this class (see {parsed.relations[pred].path}).")
                if own.range_classes and not all(set(lineage(t)) & set(own.range_classes) for t in targets):
                    say(f, f"relation {pred} does not point at {targets} (see {parsed.relations[pred].path}).")
                continue
            rel = used.setdefault(
                pred,
                OntologyRelationDef(
                    predicate=pred, description=f"Used by {f.name} (see {f.path}).",
                    source_kb_ids=[kb_id], confidence=0.98, status=OntologyStatus.QUARANTINED_CANDIDATE,
                ),
            )
            rel.domain_classes = list(dict.fromkeys([*rel.domain_classes, f.name]))
            rel.range_classes = list(dict.fromkeys([*rel.range_classes, *targets]))
            if _status(f.fm) == OntologyStatus.APPROVED:
                rel.status = OntologyStatus.APPROVED

        props: list[OntologyPropertyRule] = []
        for item in _events(f.get("properties")):
            name = str(item.get("name") or "").strip() if isinstance(item, dict) else ""
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
                say(f, "each property needs a 'name' of letters, digits and '_'.")
                continue
            for key in set(item) - _PROPERTY_RULE_KEYS:
                say(f, f"unknown key '{key}' in property {name}.")
            if name in {p.name for p in props}:
                say(f, f"property {name} is listed twice.")
            pattern = str(item.get("pattern") or "")
            try:
                re.compile(pattern)
            except re.error as exc:
                say(f, f"the pattern of property {name} is not valid: {exc}.")
            if item.get("required") not in (None, True, False):
                say(f, f"'required' of property {name} must be true or false.")
            props.append(OntologyPropertyRule(name=name, required=item.get("required") is True, pattern=pattern))

        policies: list[str] = []
        for ref in f.names("policies"):
            title = refs.policy(f.path, ref)
            if title is None:
                say(f, f"'policies' points at '{ref}', which is not a file in the bundle.")
            else:
                policies.append(title)
        disjoint = classes_of(f, "disjoint-with", f.get("disjoint-with"))
        for d in disjoint:
            if d in lineage(f.name) or f.name in lineage(d):
                say(f, f"{f.name} cannot be disjoint with {d}: one is a kind of the other.")
        old_c = base_classes.get(f.name)
        root = lineage(f.name)[-1]
        raw_cat = f.get("category") or (parsed.classes[root].get("category") if root in parsed.classes else None)
        root_cat = base_classes[root].upper_category if root not in parsed.classes and root in base_classes else None
        classes[f.name] = OntologyClassDef(
            class_name=f.name,
            upper_category=root_cat if root_cat and not raw_cat else _resolve_upper_category(raw_cat, root),
            domain_path=str(f.get("domain-path") or ""),
            parent_class=None if f.name in in_loop else parent_of.get(f.name),
            description=str(f.fm.get("description") or "").strip(),
            synonyms=f.names("synonyms"),
            required_properties=[p.name for p in props if p.required],
            property_rules=props,
            relation_rules=rules,
            disjoint_with=disjoint,
            policies=policies,
            defined_in=prefix + f.path,
            source_kb_ids=sorted({kb_id, *(old_c.source_kb_ids if old_c else [])}),
            support_chunk_count=old_c.support_chunk_count if old_c else 1,
            confidence=0.98,
            status=_status(f.fm),
        )

    inherited = {n: {r.predicate for a in lineage(n) if a in classes for r in classes[a].relation_rules} for n in classes}
    for name, cdef in classes.items():
        for rule in cdef.relation_rules:
            if rule.differs_from and rule.differs_from not in inherited[name]:
                say(parsed.classes[name], f"'differs-from' of {rule.predicate} names {rule.differs_from}, which this class does not have.")

    for pred, rel in used.items():
        old_r = base_relations.get(pred)
        if old_r is None:
            relations[pred] = rel
        elif old_r.defined_in:
            continue  # another bundle's file defines it
        else:  # only widen a relation that builds or the catalog already use
            relations[pred] = old_r.model_copy(
                deep=True,
                update={
                    "domain_classes": list(dict.fromkeys([*old_r.domain_classes, *rel.domain_classes])) if old_r.domain_classes else [],
                    "range_classes": list(dict.fromkeys([*old_r.range_classes, *rel.range_classes])) if old_r.range_classes else [],
                    "status": OntologyStatus.APPROVED if rel.status == OntologyStatus.APPROVED else old_r.status,
                },
            )
    paths = {f.path: f.name for f in [*parsed.classes.values(), *parsed.relations.values()]}
    return OntologyFiles(classes, relations, paths), problems


def check_ontology_files(files: Mapping[str, str], tbox: EnterpriseCompiledTBox | None = None) -> list[str]:
    """Every mistake in the ontology files, as `path: what is wrong`. An empty list means they compile."""
    return _compile(files, tbox, "check", "check")[1] if tbox is None else _compile(files, tbox, "check", _bundle_of(files, tbox))[1]


def _bundle_of(files: Mapping[str, str], tbox: EnterpriseCompiledTBox) -> str:
    """The bundle these files were last sent as, so that a file is not reported as a second definition."""
    votes: Counter[str] = Counter()
    for d in [*tbox.classes.values(), *tbox.relations.values()]:
        bundle, _, path = d.defined_in.removeprefix("okf://").partition("/")
        if path in files:
            votes[bundle] += 1
    return votes.most_common(1)[0][0] if votes else "check"


def has_ontology_files(files: Mapping[str, str]) -> bool:
    p = _parse(files)
    return bool(p.classes or p.relations)


def compile_ontology_files(
    files: Mapping[str, str], tbox: EnterpriseCompiledTBox, kb_id: str, bundle_id: str
) -> OntologyFiles:
    """Puts the definitions into `tbox`. Raises `ValueError` naming every mistake, and then changes nothing."""
    if not has_ontology_files(files):
        return OntologyFiles({}, {}, {})
    out, problems = _compile(files, tbox, kb_id, bundle_id)
    if problems:
        raise ValueError("The ontology files have mistakes:\n" + "\n".join(problems))
    for name, cdef in out.classes.items():
        for syn in tbox.classes[name].synonyms if name in tbox.classes and tbox.classes[name].defined_in else []:
            tbox.class_alias_to_canonical.pop(_class_key(syn), None)
        tbox.classes[name] = cdef
        for syn in [name, *cdef.synonyms]:
            tbox.class_alias_to_canonical[_class_key(syn)] = name
    for name, rdef in out.relations.items():
        for syn in tbox.relations[name].synonyms if name in tbox.relations and tbox.relations[name].defined_in else []:
            tbox.relation_alias_to_canonical.pop(_normalize_predicate_name(syn), None)
        tbox.relations[name] = rdef
        for syn in [name, *rdef.synonyms]:
            tbox.relation_alias_to_canonical[_normalize_predicate_name(syn)] = name
    return out


def definitions_without_a_file(tbox: EnterpriseCompiledTBox, bundle_id: str, sent: Collection[str]) -> list[tuple[str, str, str]]:
    """`(kind, name, path)` of live definitions from this bundle whose class or relation was not sent again."""
    prefix = f"okf://{bundle_id}/"
    return [
        (kind, name, d.defined_in[len(prefix):])
        for kind, group in (("CLASS", tbox.classes), ("RELATION", tbox.relations))
        for name, d in group.items()
        if d.defined_in.startswith(prefix) and name not in sent and d.status != OntologyStatus.DEPRECATED
    ]


def keep_file_definitions(new: EnterpriseCompiledTBox, prior: EnterpriseCompiledTBox) -> None:
    """
    A build may count more support for a class that a file defines, but may not reword, merge or retire it.
    With `KG_FABRIC_ONTOLOGY_SOURCE=files`, whatever else the build found waits as a candidate.
    """
    core_classes, core_relations = DataPlatformCatalogIngestor.get_catalog_tbox_definitions()
    wait = files_are_the_source()
    for fresh, old, core in (
        (new.classes, prior.classes, {*core_classes, *CORE_META_CLASSES}),
        (new.relations, prior.relations, set(core_relations)),
    ):
        for name, d in old.items():
            if d.defined_in:
                kept = d.model_copy(deep=True)
                if name in fresh:
                    kept.source_kb_ids = list(dict.fromkeys([*d.source_kb_ids, *fresh[name].source_kb_ids]))
                    kept.support_chunk_count = max(d.support_chunk_count, fresh[name].support_chunk_count)
                fresh[name] = kept  # type: ignore[index]
        if not wait:
            continue
        for name, d in fresh.items():
            was = old.get(name)
            if (
                name not in core
                and d.status == OntologyStatus.APPROVED
                and (was is None or was.status == OntologyStatus.QUARANTINED_CANDIDATE)
            ):
                d.status = OntologyStatus.QUARANTINED_CANDIDATE
    for aliases, old_aliases, old in (
        (new.class_alias_to_canonical, prior.class_alias_to_canonical, prior.classes),
        (new.relation_alias_to_canonical, prior.relation_alias_to_canonical, prior.relations),
    ):
        for alias, name in old_aliases.items():
            if name in old and old[name].defined_in:
                aliases[alias] = name


def refuse_change_to_file_definition(
    tbox: EnterpriseCompiledTBox, classes: Iterable[str] = (), relations: Iterable[str] = ()
) -> None:
    for group, names in ((tbox.classes, classes), (tbox.relations, relations)):
        for name in names:
            d = group.get(name)
            if d is not None and d.defined_in:
                raise ValueError(f"'{name}' is defined in {d.defined_in}. Change that file and send the bundle again.")


def _slug(name: str) -> str:
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)
    return re.sub(r"[^a-z0-9]+", "_", words.lower()).strip("_")


def _folder(paths: list[str], default: str) -> str:
    return Counter(posixpath.dirname(p) for p in paths).most_common(1)[0][0] if paths else default


def propose_ontology_files(
    tbox: EnterpriseCompiledTBox, files: Mapping[str, str], generator: str = "kg-fabric"
) -> tuple[dict[str, str], list[str]]:
    """
    `(new files, notes)` for what the live schema has and the files do not. New files are drafts: sending
    them changes nothing until a person marks them stable and verified. Existing files are never
    rewritten; a note says what a person could add to them.
    """
    parsed = _parse(files)
    core_classes, core_relations = DataPlatformCatalogIngestor.get_catalog_tbox_definitions()
    known = {_class_key(n) for f in parsed.classes.values() for n in [f.name, *f.names("synonyms")]}
    known_rel = {_class_key(n) for f in parsed.relations.values() for n in [f.name, *f.names("synonyms")]}
    known_rel |= {
        _class_key(str(i.get("predicate") or ""))
        for f in parsed.classes.values() for i in _events(f.get("relations")) if isinstance(i, dict)
    }
    builtin = {*core_classes, *CORE_META_CLASSES}
    out: dict[str, str] = {}
    notes: list[str] = []
    now = utc_now_iso()

    def wanted(name: str, d: Any, seen: set[str], core: Collection[str]) -> bool:
        return name not in core and not d.defined_in and d.status != OntologyStatus.DEPRECATED and _class_key(name) not in seen

    new_classes = {n: c for n, c in sorted(tbox.classes.items()) if wanted(n, c, known, builtin)}
    path_of = {f.name: "/" + f.path for f in parsed.classes.values()}

    def place(folder: str, name: str) -> str:
        path, n = posixpath.join(folder, f"{_slug(name)}.md"), 2
        while path in files or path in out:
            path, n = posixpath.join(folder, f"{_slug(name)}_{n}.md"), n + 1
        return path

    def write(path: str, title: str, d: Any, extra: dict[str, Any], kind: str) -> None:
        text = " ".join(str(d.description or "").split()) or f"{title} (write a definition)."
        taken = known if kind == "Ontology Class" else known_rel
        fm = {
            "type": kind, "title": title, "description": text, "status": "draft",
            "generated": {"by": generator, "at": now},
            **{PREFIX + k: v for k, v in extra.items() if v},
            PREFIX + "support": {"chunks": d.support_chunk_count, "confidence": round(d.confidence, 2), "sources": sorted(d.source_kb_ids)},
        }
        syns = [s for s in dict.fromkeys(d.synonyms) if _class_key(s) and _class_key(s) not in taken and _class_key(s) != _class_key(title)]
        taken.update(_class_key(s) for s in [title, *syns])
        if syns:
            fm[PREFIX + "synonyms"] = syns
        out[path] = f"---\n{yaml.safe_dump(fm, sort_keys=False, allow_unicode=True, width=100)}---\n\n# {title}\n\n{text}\n"

    folder = _folder([f.path for f in parsed.classes.values()], "ontology/classes")
    known |= {_class_key(n) for n in new_classes}
    for name in new_classes:
        path_of[name] = "/" + place(folder, name)
        out[path_of[name][1:]] = ""  # reserve the path

    def ref(name: str | None) -> str | None:
        return path_of.get(name) or (name if name in builtin else None) if name else None

    for name, c in new_classes.items():
        extra = {"class": name, "parent": ref(c.parent_class), "category": c.upper_category.value}
        write(path_of[name][1:], name, c, extra, "Ontology Class")

    rel_folder = _folder([f.path for f in parsed.relations.values()], posixpath.join(posixpath.dirname(folder), "relations"))
    for name, r in sorted(tbox.relations.items()):
        if not wanted(name, r, known_rel, core_relations) or name == "SUBCLASS_OF":
            continue
        ends = {k: [ref(tbox.resolve_class(c)) for c in v] for k, v in (("domain", r.domain_classes), ("range", r.range_classes))}
        if any(e is None for v in ends.values() for e in v):
            continue  # an end was retired or rejected
        extra = {"predicate": name, **ends, "functional": r.is_functional, "transitive": r.is_transitive, "inverse": r.inverse_predicate}
        write(place(rel_folder, name), name.replace("_", " ").lower(), r, extra, "Ontology Relation")

    for group, live in ((parsed.classes, tbox.classes), (parsed.relations, tbox.relations)):
        for name, f in group.items():
            have = {_class_key(s) for s in [name, *f.names("synonyms")]}
            more = [s for s in (live[name].synonyms if name in live else []) if _class_key(s) not in have]
            if more:
                notes.append(f"{f.path}: also seen as {', '.join(sorted(more))}. Add to '{PREFIX}synonyms' if right.")
    return out, notes
