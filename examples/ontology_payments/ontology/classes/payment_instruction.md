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
  - predicate: created_by
    target: /ontology/classes/employee.md
  - predicate: approved_by
    target: /ontology/classes/employee.md
    differs-from: created_by
---

# Payment Instruction

A directive to transfer funds between two accounts.

## Semantic Boundaries

- Distinct from a [Settlement Record](/ontology/classes/settlement_record.md), which represents final clearing.
