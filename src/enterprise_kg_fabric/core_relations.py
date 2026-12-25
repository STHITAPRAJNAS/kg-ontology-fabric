"""
A small set of relations and classes that company documents of any kind use.

Induction finds many relations in real pages, and most of them say the same thing in other words
(IS_OWNED_BY, HAS_OWNER) or fit one page only. Each core relation has one name, one direction and one
sentence that says how to read it, so a model can choose between them. Relations found in the pages are
kept next to them when they say something else. A steward can deprecate a core relation like any other.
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


CORE_RELATIONS: tuple[CoreRelation, ...] = (
    CoreRelation("OWNS", "X owns, leads or maintains Y", ("MAINTAINS", "MANAGES", "LEADS"), ("OWNED_BY", "IS_OWNED_BY", "HAS_OWNER", "MAINTAINED_BY", "IS_MAINTAINED_BY", "MANAGED_BY", "IS_MANAGED_BY", "LED_BY")),
    CoreRelation("RESPONSIBLE_FOR", "person or team X does or answers for the work Y", ("IS_RESPONSIBLE_FOR", "ASSIGNED_TO_TASK"), ("ASSIGNED_TO", "IS_ASSIGNED_TO")),
    CoreRelation("HAS_ROLE", "person X has the job or role Y", ("HAS_TITLE", "ACTS_AS")),
    CoreRelation("MEMBER_OF", "person or team X works for or belongs to Y", ("WORKS_FOR", "BELONGS_TO", "IS_MEMBER_OF"), ("HAS_MEMBER", "HAS_TEAM", "EMPLOYS")),
    CoreRelation("PART_OF", "X is a part, step or item of Y", ("IS_PART_OF", "INCLUDED_IN", "IS_INCLUDED_IN"), ("CONTAINS", "INCLUDES", "HAS_PART", "CONSISTS_OF")),
    CoreRelation("KIND_OF", "X is a kind or an example of Y", ("IS_A", "TYPE_OF", "IS_TYPE_OF", "INSTANCE_OF")),
    CoreRelation("USES", "X uses Y", ("UTILIZES", "RUNS_WITH", "EMPLOYS_TOOL"), ("USED_BY", "IS_USED_BY", "IS_USED_IN")),
    CoreRelation("DEPENDS_ON", "X cannot work without Y", ("RELIES_ON", "IS_DEPENDENT_ON")),
    CoreRelation("REQUIRES", "X demands Y, as a rule or a condition", ("NEEDS", "MANDATES"), ("REQUIRED_BY", "IS_REQUIRED_BY", "REQUIRED_FOR")),
    CoreRelation("PROVIDES", "X offers, supports or makes possible Y", ("SUPPORTS", "ENABLES", "OFFERS"), ("PROVIDED_BY", "IS_PROVIDED_BY", "SUPPORTED_BY", "IS_SUPPORTED_BY")),
    CoreRelation("PRODUCES", "X makes, emits or returns Y", ("GENERATES", "EMITS", "OUTPUTS", "CREATES", "RETURNS"), ("PRODUCED_BY", "GENERATED_BY", "IS_GENERATED_BY")),
    CoreRelation("CARRIED_OUT", "person, team or tool X made, wrote, changed or did Y", ("CREATED", "WROTE", "ADDED", "PERFORMED", "EXECUTES"), ("DONE_BY", "CREATED_BY", "WRITTEN_BY", "PERFORMED_BY", "ADDED_BY", "AUTHORED_BY", "IS_CREATED_BY")),
    CoreRelation("REQUESTED", "X asked for, proposed, prefers or reported Y", ("PROPOSED", "SUGGESTED", "REPORTED", "PREFERS"), ("REPORTED_BY", "REQUESTED_BY", "SUBMITTED_BY", "IS_SUBMITTED_BY", "PROPOSED_BY")),
    CoreRelation("APPROVED", "X approved or reviewed Y", ("APPROVES", "REVIEWED", "REVIEWS", "SIGNED_OFF"), ("APPROVED_BY", "IS_APPROVED_BY", "REVIEWED_BY", "SIGNED_OFF_BY")),
    CoreRelation("SENDS_TO", "X sends data, work or messages to Y", ("FEEDS", "EXPORTS_TO", "WRITES_TO", "ROUTES_TO", "PUBLISHES_TO"), ("RECEIVES_FROM", "READS_FROM", "CONSUMES_FROM")),
    CoreRelation("ESCALATES_TO", "X goes to Y when it cannot be solved", ("IS_ESCALATED_TO", "REPORTS_TO")),
    CoreRelation("CONNECTS_TO", "X works together with Y", ("INTEGRATES_WITH", "INTEGRATES", "IS_INTEGRATED_WITH")),
    CoreRelation("CAUSES", "X made Y happen", ("CAUSED", "LEADS_TO", "RESULTS_IN"), ("CAUSED_BY", "IS_CAUSED_BY", "HAS_CAUSE", "RESULTS_FROM")),
    CoreRelation("AFFECTS", "X changes or harms Y", ("IMPACTS", "INFLUENCES"), ("AFFECTED_BY", "IS_AFFECTED_BY")),
    CoreRelation("TRIGGERS", "X starts Y", ("INITIATES", "STARTS"), ("TRIGGERED_BY", "IS_TRIGGERED_BY")),
    CoreRelation("PREVENTS", "X stops, limits or fixes Y", ("MITIGATES", "LIMITS", "BLOCKS", "FIXES", "RESOLVES"), ("PREVENTED_BY", "MITIGATED_BY")),
    CoreRelation("REPLACES", "X took the place of Y", ("SUPERSEDES", "MIGRATED_FROM"), ("REPLACED_BY", "IS_REPLACED_BY", "MIGRATED_TO")),
    CoreRelation("APPLIES_TO", "the rule, setting or offer X holds for Y", ("GOVERNS", "COVERS", "TARGETS"), ("GOVERNED_BY", "IS_GOVERNED_BY", "SUBJECT_TO")),
    CoreRelation("CHECKS", "X tests, measures or watches Y", ("VALIDATES", "VERIFIES", "MONITORS", "MEASURES", "EVALUATES", "DETECTS"), ("MONITORED_BY", "MEASURED_BY", "VALIDATED_BY")),
    CoreRelation("LOCATED_IN", "X is, runs or is stored in Y", ("IS_LOCATED_IN", "RUNS_ON", "RUNS_IN", "HOSTED_IN", "STORED_IN", "DEPLOYED_IN", "IS_DEPLOYED_IN")),
    CoreRelation("DOCUMENTED_IN", "X is described or tracked in the document, ticket or link Y", ("DESCRIBED_IN", "TRACKED_IN", "IS_DOCUMENTED_IN"), ("DOCUMENTS", "DESCRIBES")),
    CoreRelation("HAS_VALUE", "the metric, setting, limit, target, duration or price X is Y", ("EQUALS", "SET_TO", "HAS_LIMIT", "HAS_THRESHOLD", "HAS_TARGET", "HAS_DURATION")),
    CoreRelation("HAS_STATUS", "X is in the state Y", ("IS_IN_STATE", "HAS_STATE")),
    CoreRelation("HAPPENED_ON", "X happened at the date or time Y", ("OCCURRED_ON", "HAS_DATE", "STARTED_ON", "DUE_ON")),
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


def is_core(name: str) -> bool:
    return name in _BY_NAME


def has_core_relations(tbox: EnterpriseCompiledTBox) -> bool:
    return sum(r.name in tbox.relations for r in CORE_RELATIONS) > len(CORE_RELATIONS) // 2


def add_core_relations(tbox: EnterpriseCompiledTBox) -> list[str]:
    """
    Adds the core relations and classes this ontology lacks, and returns their names. What is there
    stays as it is, also when a steward deprecated it. An ontology that people wrote in files is
    complete as they wrote it, so nothing is added to it.
    """
    if any(r.defined_in for r in tbox.relations.values()):
        return []
    added: list[str] = []
    for core in CORE_RELATIONS:
        if core.name not in tbox.relations:
            tbox.relations[core.name] = OntologyRelationDef(
                predicate=core.name, description=core.reads, synonyms=list(core.same), confidence=1.0,
                status=OntologyStatus.APPROVED,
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
