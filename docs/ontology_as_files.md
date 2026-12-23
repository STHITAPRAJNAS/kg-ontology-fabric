# Writing the ontology as OKF files

The ontology can live in Git as Markdown files, one per class or relation. People review changes in pull requests. The app compiles the files into its schema, and from there into OWL, SHACL and SKOS.

A complete example is in [`examples/ontology_payments`](../examples/ontology_payments).

## Two kinds of bundle

| Bundle | Direction | Who edits it |
|---|---|---|
| **Ontology bundle** | Input: files → schema | People, in Git. This is the source of truth |
| **Knowledge bundle** | Output: graph and concepts → files | Nobody. Export it again instead |

## A class file

```yaml
---
type: Ontology Class
title: Payment Instruction
description: A directive to transfer funds between two accounts.
status: stable
verified:
  - by: human:jane.doe
    at: 2026-12-01T15:00:00Z
x-kgfabric-class: PaymentInstruction
x-kgfabric-parent: /ontology/classes/financial_event.md
x-kgfabric-synonyms: [Payment Order]
x-kgfabric-disjoint-with: [/ontology/classes/settlement_record.md]
x-kgfabric-policies: [/ontology/policies/nacha_compliance.md]
x-kgfabric-properties:
  - name: currency
    required: true
    pattern: "^[A-Z]{3}$"
x-kgfabric-relations:
  - predicate: initiated_by
    target: /ontology/classes/account_holder.md
    min: 1
    max: 1
  - predicate: approved_by
    target: /ontology/classes/employee.md
    differs-from: created_by
---
```

OKF v0.3 has no typed relations and reserves keys that start with `x-` for producers, so the app's own keys start with `x-kgfabric-`. In these files the short names (`parent`, `relations`) work too.

| Key | Meaning | Compiles to |
|---|---|---|
| `class` | Class name. Default: the title | `owl:Class` |
| `parent` | One parent class | `rdfs:subClassOf` |
| `synonyms` | Other words for the class | `skos:altLabel` |
| `disjoint-with` | Nothing can be both | `owl:disjointWith` |
| `policies` | Policy files that govern the class | `ent:governedBy` note |
| `properties` | `name`, `required`, `pattern` | SHACL |
| `relations` | `predicate`, `target` (one or a list), `min`, `max`, `differs-from` | SHACL |
| `category` | Upper category. Default: from the parent or the name | `rdfs:subClassOf` |

Rules hold for subclasses too. A rule has to be a key: a sentence in the text is not enforced.

A **relation file** (`type: Ontology Relation`) sets `predicate`, `domain`, `range`, `inverse`, `functional`, `transitive` and `synonyms`. It is optional. Without one, the relation is made from the class files that use it, and builds may widen it.

## Check it in CI

```yaml
- run: pip install 'enterprise-kg-ontology-fabric>=0.3'
- run: kg-fabric check-ontology ./my-ontology
```

No database is needed. The command stops the build for a missing parent, target or policy, a loop, a duplicate name or synonym, an unknown key, impossible rules, a missing description, a malformed `verified`, or a stable file that a machine wrote and no person has verified since. Add `--turtle out.ttl` to write the compiled OWL, SHACL and SKOS.

OKF itself allows broken links and unknown keys. This check does not.

## Make it live

Send the folder to `POST /v1/okf/ingest`. It is checked again and refused whole if anything is wrong. By default it becomes a proposal, which shows what changes before an admin merges it.

- `status: draft` files are loaded as candidates. Their rules are not enforced.
- A class whose file is gone is reported. It is retired only with `remove_missing: true`.
- A build cannot reword, merge or retire a class that a file defines. Neither can the review screen: change the file.
- One class has one file. A second bundle that defines it is refused.
- Everyone in the tenant can read the schema, so `acl_groups` is refused in these files.

## New classes that builds find

```bash
kg-fabric propose-ontology ./my-ontology --tenant acme           # list
kg-fabric propose-ontology ./my-ontology --tenant acme --write   # write draft files
```

The command never changes the live schema or an existing file. It writes drafts for classes and relations that the folder does not define, and notes synonyms worth adding. Commit the drafts and open a pull request. To approve one, a person sets `status: stable` and adds a `verified` entry.

By default, builds can still approve new classes by themselves, as before. Set `KG_FABRIC_ONTOLOGY_SOURCE=files` to make every new class wait for its file. This changes what gets into the graph: start with it only when the main classes have files.

## Where rules are checked

- **After a build:** formats, targets and maximums, on the changed part of the graph. Missing facts are not reported, because a build sees only the pages that changed. The result is in the build report and does not block the build.
- **In the quality report** (`GET /v1/quality/report`): every rule, on the whole graph. The message names the broken rules.

A required property or relation means "required in the graph". Facts read from prose are often incomplete, so expect `min` and `required` to fail there. They fit classes filled from tables and contracts.

Neither Neo4j nor Neptune runs OWL reasoning or SHACL. The app uses the class hierarchy itself and checks SHACL with `pyshacl`. The exported OWL is for tools that do reason.

## Tried with a real model

`examples/run_ontology_files_live.py` loads the payments example and six short wiki pages, with qwen3:8b and `KG_FABRIC_ONTOLOGY_SOURCE=files`. One run on 2026-12-23:

- 8 of the 9 stated facts about three wires reached the graph, and no wrong ones. The ninth was held, because the model misspelled the name of the wire.
- The files' definitions were unchanged. Eight new classes, `ReturnCode` among them, waited as candidates and were offered as draft files. Some, such as `Treasury`, are a single team and not a class: this is what the review is for.
- The quality report found the one wire that was created and approved by the same person. It also reported the missing `currency` on all three, which the pages never state.

This shows that the parts work together. It is far too small to measure accuracy.
