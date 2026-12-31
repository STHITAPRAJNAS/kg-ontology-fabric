---
type: Ontology Class
title: Product
description: Something the shop sells.
status: stable
verified:
  - by: human:sam.lee
    at: 2026-12-30T15:00:00Z
x-kgfabric-synonyms: [Item, Article]
x-kgfabric-properties:
  - name: sku
    required: true
    pattern: "^[A-Z]{2}-[0-9]{4}$"
x-kgfabric-relations:
  - predicate: supplied_by
    target: /ontology/classes/supplier.md
    min: 1
---

# Product

Something the shop sells.
