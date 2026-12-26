"""
A small set of relations and classes that company documents of any kind use.

Induction finds many relations in real pages, and most of them say the same thing in other words
(IS_LOCATED_IN, HOSTED_IN) or fit one page only. Each core relation has one name, one direction and one
sentence that says how to read it, so a model can choose between them. Relations found in the pages are
kept next to them when they say something else. A steward can deprecate a core relation like any other.

Another name is listed only when "X other Y" always means that "X core Y" is true too. A wish is not a
request, a target is not a value and a due date has not happened, so those are never folded together.

Names and meanings follow published vocabularies where one fits:
  W3C ORG        MEMBER_OF (org:memberOf), HAS_ROLE (org:role)
  PROV-O         USES (prov:used), CARRIED_OUT (prov:wasAssociatedWith, turned), HAPPENED_ON (prov:atTime)
  Dublin Core    PART_OF, REQUIRES, REPLACES (dcterms:isPartOf, dcterms:requires, dcterms:replaces)
  SKOS           KIND_OF (skos:broader)
  schema.org     LOCATED_IN (location), HAS_DURATION (duration), HAS_STATUS (status), HAS_VALUE (value)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .models import (
    EnterpriseCompiledTBox,
    OntologyClassDef,
    OntologyRelationDef,
    OntologyStatus,
    UpperOntologyCategory as Upper,
)


@dataclass(frozen=True)
class CoreRelation:
    name: str
    reads: str
    same: tuple[str, ...] = ()
    turned: tuple[str, ...] = ()  # the same fact said from the other end
    from_classes: tuple[str, ...] = ()  # core classes X can have; empty = any
    to_classes: tuple[str, ...] = ()


_ACTOR = ("Person", "Team", "Organization")
_NO_ACTOR = ("System", "Product", "Document", "DataItem", "Policy", "Process", "Event", "Metric", "Value", "Location")

CORE_RELATIONS: tuple[CoreRelation, ...] = (
    CoreRelation("RESPONSIBLE_FOR", "person or team X owns or is in charge of Y", ("IS_RESPONSIBLE_FOR", "OWNS", "MANAGES", "LEADS"), ("OWNED_BY", "IS_OWNED_BY", "HAS_OWNER", "MANAGED_BY", "IS_MANAGED_BY", "LED_BY"), from_classes=_ACTOR),
    CoreRelation("HAS_ROLE", "person X has the job or role Y", ("HAS_JOB_TITLE",), from_classes=("Person",)),
    CoreRelation("MEMBER_OF", "person or team X works in or belongs to the team or company Y", ("IS_MEMBER_OF", "WORKS_FOR", "WORKS_IN"), ("HAS_MEMBER",), from_classes=("Person", "Team"), to_classes=("Team", "Organization")),
    CoreRelation("PART_OF", "X is a part, step or item of Y", ("IS_PART_OF", "INCLUDED_IN", "IS_INCLUDED_IN"), ("CONTAINS", "INCLUDES", "HAS_PART", "CONSISTS_OF")),
    CoreRelation("KIND_OF", "X is a kind or an example of Y", ("IS_A", "TYPE_OF", "IS_TYPE_OF", "INSTANCE_OF")),
    CoreRelation("USES", "X uses Y", ("UTILIZES",), ("USED_BY", "IS_USED_BY")),
    CoreRelation("REQUIRES", "X needs Y and cannot work or go on without it", ("NEEDS",), ("REQUIRED_BY", "IS_REQUIRED_BY")),
    CoreRelation("PROVIDES", "X offers or supplies Y", ("OFFERS", "SUPPLIES"), ("PROVIDED_BY", "IS_PROVIDED_BY", "OFFERED_BY")),
    CoreRelation("PRODUCES", "system or process X puts out, emits or returns Y", ("GENERATES", "EMITS", "OUTPUTS", "RETURNS"), ("PRODUCED_BY", "GENERATED_BY", "IS_GENERATED_BY")),
    CoreRelation("CARRIED_OUT", "person or team X did, made, wrote or changed Y", ("PERFORMED", "CREATED", "WROTE"), ("PERFORMED_BY", "CREATED_BY", "IS_CREATED_BY", "WRITTEN_BY", "AUTHORED_BY"), from_classes=_ACTOR),
    CoreRelation("REQUESTED", "X asked for Y", ("ASKED_FOR",), ("REQUESTED_BY",), from_classes=_ACTOR),
    CoreRelation("PROPOSED", "X suggested or recommended Y", ("SUGGESTED", "RECOMMENDED"), ("PROPOSED_BY", "SUGGESTED_BY", "RECOMMENDED_BY"), from_classes=_ACTOR),
    CoreRelation("APPROVED", "X has approved Y", ("SIGNED_OFF",), ("APPROVED_BY", "SIGNED_OFF_BY"), from_classes=_ACTOR),
    CoreRelation("REVIEWED", "X has reviewed Y", (), ("REVIEWED_BY",), from_classes=_ACTOR),
    CoreRelation("SENDS_TO", "X sends data, work or messages to Y", ("EXPORTS_TO", "WRITES_TO", "PUBLISHES_TO"), ("RECEIVES_FROM",)),
    CoreRelation("CAUSES", "X makes Y happen or starts it", ("CAUSED", "RESULTS_IN", "TRIGGERS"), ("CAUSED_BY", "IS_CAUSED_BY", "HAS_CAUSE", "TRIGGERED_BY", "IS_TRIGGERED_BY")),
    CoreRelation("AFFECTS", "X has an effect on Y", ("IMPACTS",), ("AFFECTED_BY", "IS_AFFECTED_BY")),
    CoreRelation("PREVENTS", "X keeps the problem Y from happening or makes it smaller", ("MITIGATES",), ("PREVENTED_BY", "MITIGATED_BY")),
    CoreRelation("REPLACES", "X took the place of Y", ("SUPERSEDES",), ("REPLACED_BY", "IS_REPLACED_BY", "SUPERSEDED_BY")),
    CoreRelation("APPLIES_TO", "the rule, setting or offer X holds for Y", ("GOVERNS",), ("GOVERNED_BY", "IS_GOVERNED_BY")),
    CoreRelation("CHECKS", "X tests, measures or watches Y", ("VALIDATES", "VERIFIES", "MONITORS", "MEASURES"), ("VALIDATED_BY", "VERIFIED_BY", "MONITORED_BY", "MEASURED_BY")),
    CoreRelation("LOCATED_IN", "X is, runs or is stored in or on Y", ("IS_LOCATED_IN", "HOSTED_IN", "STORED_IN", "DEPLOYED_IN", "IS_DEPLOYED_IN", "RUNS_IN", "RUNS_ON")),
    CoreRelation("DOCUMENTED_IN", "X is described or tracked in the document or ticket Y", ("IS_DOCUMENTED_IN", "DESCRIBED_IN", "TRACKED_IN"), ("DOCUMENTS", "DESCRIBES"), from_classes=_NO_ACTOR, to_classes=_NO_ACTOR),  # who wrote it is CARRIED_OUT
    CoreRelation("HAS_VALUE", "X was measured as Y or is set to Y", ("SET_TO",)),
    CoreRelation("HAS_TARGET_OR_LIMIT", "Y is the target, limit or threshold for X", ("HAS_TARGET", "HAS_LIMIT", "HAS_THRESHOLD")),
    CoreRelation("HAS_DURATION", "X takes or lasts Y", ("LASTS",)),
    CoreRelation("HAS_STATUS", "X is in the state Y now", ("HAS_STATE", "IS_IN_STATE")),
    CoreRelation("HAPPENED_ON", "X happened or started at the date or time Y", ("OCCURRED_ON", "STARTED_ON"), to_classes=("Value",)),
)

# Kinds of things, for passages whose own classes are not in the ontology
CORE_CLASSES: tuple[tuple[str, Upper, str], ...] = (
    ("Person", Upper.ACTOR_OR_ORG, "One human, by name or by job"),
    ("Team", Upper.ACTOR_OR_ORG, "Group, department or role inside a company"),
    ("Organization", Upper.ACTOR_OR_ORG, "Company, customer, vendor or public body"),
    ("System", Upper.SYSTEM_OR_ASSET, "Software, service, tool, component or machine"),
    ("Product", Upper.SYSTEM_OR_ASSET, "Something a company sells or offers"),
    ("Document", Upper.DATA_OR_ARTIFACT, "Page, ticket, file, report or link"),
    ("DataItem", Upper.DATA_OR_ARTIFACT, "Data set, record, field, message or signal"),
    ("Policy", Upper.POLICY_OR_STANDARD, "Rule, standard, contract or requirement"),
    ("Process", Upper.PROCESS_OR_EVENT, "Procedure, project, task or way of working"),
    ("Event", Upper.PROCESS_OR_EVENT, "Something that happened: incident, change, meeting"),
    ("Metric", Upper.METRIC_OR_FINANCIAL, "Something measured or counted"),
    ("Value", Upper.METRIC_OR_FINANCIAL, "Number, amount, date, state or setting"),
    ("Location", Upper.LOCATION_OR_REGION, "Place, region or environment"),
)

CORE_CLASS_NAMES = frozenset(name for name, _, _ in CORE_CLASSES)

# These names join two things without saying how, so a fact with them says nothing
VAGUE_RELATIONS = frozenset(
    "HAS RELATED_TO IS_RELATED_TO ASSOCIATED_WITH IS_ASSOCIATED_WITH INVOLVES IS_USED_FOR HANDLES IS_BASED_ON".split()
)

_BY_NAME = {r.name: r for r in CORE_RELATIONS}
COVERED_BY_CORE: dict[str, str] = {
    other: r.name for r in CORE_RELATIONS for other in (*r.same, *r.turned)
}


# Their object is the value: "p95 latency HAS_VALUE 170ms"
_ABOUT_A_VALUE = frozenset({"HAS_VALUE", "HAS_TARGET_OR_LIMIT"})
_VALUE = re.compile(r"[<>\u2264\u2265~\u2248$\u20ac\u00a3]?=?\s?\d[\d.,:/\u2013-]*\s?(?:%|[a-z\u00b5\u00b0/]{1,12})?|\d{4}-\d\d-\d\d\b.*", re.I)


def has_ends_swapped(predicate: str, subject: str, obj: str) -> bool:
    """A small model often writes the number first. That a number has a thing as its value is never meant."""
    return predicate in _ABOUT_A_VALUE and bool(_VALUE.fullmatch(subject.strip())) and not _VALUE.fullmatch(obj.strip())


def is_core(name: str) -> bool:
    return name in _BY_NAME


def has_core_relations(tbox: EnterpriseCompiledTBox) -> bool:
    return sum(r.name in tbox.relations for r in CORE_RELATIONS) > len(CORE_RELATIONS) // 2


def add_core_relations(tbox: EnterpriseCompiledTBox) -> list[str]:
    """
    Adds the core relations and classes this ontology lacks, and returns their names. A relation that
    induction found under the name of a core one gets the core meaning: its own description is about one
    page. What people decided stays, also a deprecation. An ontology that people wrote in files is complete
    as they wrote it, so nothing is added to it.
    """
    if any(r.defined_in for r in tbox.relations.values()):
        return []
    added: list[str] = []
    for core in CORE_RELATIONS:
        found = tbox.relations.get(core.name)
        if found is not None and found.source_kb_ids and found.description != core.reads and found.status != OntologyStatus.DEPRECATED:
            found.description, found.status = core.reads, OntologyStatus.APPROVED
            found.domain_classes, found.range_classes = list(core.from_classes), list(core.to_classes)
            added.append(core.name)
        if found is None:
            tbox.relations[core.name] = OntologyRelationDef(
                predicate=core.name, description=core.reads, synonyms=list(core.same), confidence=1.0,
                domain_classes=list(core.from_classes), range_classes=list(core.to_classes), status=OntologyStatus.APPROVED,
            )
            added.append(core.name)
        tbox.relation_alias_to_canonical.setdefault(core.name, core.name)
        for other in core.same:
            if other not in tbox.relations:
                tbox.relation_alias_to_canonical.setdefault(other, core.name)
    for name, upper, description in CORE_CLASSES:
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        if name in tbox.classes or key in tbox.class_alias_to_canonical:
            continue
        tbox.classes[name] = OntologyClassDef(
            class_name=name, upper_category=upper, description=description, confidence=1.0, status=OntologyStatus.APPROVED,
        )
        tbox.class_alias_to_canonical[key] = name
        added.append(name)
    return added
