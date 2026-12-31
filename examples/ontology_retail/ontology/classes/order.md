---
type: Ontology Class
title: Order
description: What a customer bought at one time.
status: stable
verified:
  - by: human:sam.lee
    at: 2026-12-30T15:00:00Z
x-kgfabric-synonyms: [Purchase]
x-kgfabric-relations:
  - predicate: placed_by
    target: /ontology/classes/customer.md
    min: 1
    max: 1
  - predicate: contains
    target: /ontology/classes/product.md
---

# Order

What a customer bought at one time.
