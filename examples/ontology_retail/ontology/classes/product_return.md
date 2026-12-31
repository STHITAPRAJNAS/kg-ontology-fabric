---
type: Ontology Class
title: Return
description: A product that a customer brings or sends back.
status: stable
verified:
  - by: human:sam.lee
    at: 2026-12-30T15:00:00Z
x-kgfabric-class: ProductReturn
x-kgfabric-synonyms: [RMA, Refund Request]
x-kgfabric-policies: [/ontology/policies/return_policy.md]
x-kgfabric-relations:
  - predicate: belongs_to_order
    target: /ontology/classes/order.md
    min: 1
    max: 1
  - predicate: handled_at
    target: /ontology/classes/store.md
  - predicate: created_by
    target: /ontology/classes/employee.md
  - predicate: approved_by
    target: /ontology/classes/employee.md
    differs-from: created_by
---

# Return

A product that a customer brings or sends back.
