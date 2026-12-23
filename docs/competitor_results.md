# Comparison With Other Tools

Written on 2026-12-23. One comparison was **measured** (ontology-anything). The rest come from **published documents**, because the products need an AWS account or read other kinds of data. No row supports a claim that this project beats another product.

## ontology-anything: measured

Same sentences, same local model (qwen3:8b), one relation at a time. Each system used its own prompts and checks. `examples/competitors/run_comparison.py`.

| Sentences | System | True facts found | Sentences with a false fact |
|---|---|---|---|
| **Third set (60)**, written before the last change | This project, before the change (two runs) | 25 of 32 (78%) | 0 of 60 |
| | This project, now (two runs) | **28 of 32 (88%)** | **0 of 60** |
| | ontology-anything, one run | 29 of 32 (91%) | 10 of 60 (17%) |
| Second set (60), used to find that change | This project, earlier (seven runs) | 19 or 20 of 30 | 0 or 1 of 60 |
| | This project, now (one run) | 23 of 30 (77%) | 0 of 60 |
| | ontology-anything, one run | 29 of 30 (97%) | 9 of 60 (15%) |
| First set (120), used to improve this project earlier | This project | 22 of 30 | 1 of 120 |
| | ontology-anything | 26 of 30 | 32 of 120 |

**Fewer false facts, slightly fewer true ones.** The bar set in advance was fewer false facts *and* no more than 5 points behind on true ones. The third set meets it (3 points behind). The second set does not (20 points behind). So this is not yet a win. This project keeps out "might", "planned" and "no longer" statements, which make up nearly all of the other tool's errors.

**Read the third set with care.** The author of this project wrote it after seeing which kinds of sentences failed. Four of them carry a "not" that belongs to something else, the very thing the change repairs. Sentences from your own pages are the fair test.

**What the change was.** The model itself had read 27 of the 30 facts in the second set. Later steps lost them: a rule refused "A cannot start until B answers", and names came with extra words ("Every Friday spread-monitor"). What is still lost is mostly refused by the second model question, about direction. Those facts are in the held list, where a person can approve them.

Limits of this test: ontology-anything `83b10846` ran `grounded_v17` with its exact evidence check and `--check-direction`. Its authors use hosted models (Gemini 3 Flash and a decision model), not an 8B local one, so this says nothing about its published scores. The sentences are short, and the author of this project wrote them all. Test C1 (its own benchmark and scorer) was not run.

## AWS Context: from its documentation

[AWS Context](https://aws.amazon.com/data/context/) has been generally available since December 1, 2026. It is a managed service: it connects to sources, builds a "context graph" and serves it to agents over MCP.

| | AWS Context | This project |
|---|---|---|
| Runs as | Managed service in three Regions (N. Virginia, Oregon, Ireland) | You run it, anywhere |
| Connectors | Glue, Redshift, S3, DynamoDB, Aurora, and Confluence, SharePoint, Google Drive, Salesforce and more through Bedrock knowledge bases. Databricks and Snowflake in preview | Existing pgvector tables, Databricks, Snowflake, Postgres, SQLite, files, and Confluence and SharePoint with page permissions (tested on simulated servers only) |
| Live data | Runs a read-only SQL query for the answer | Returns the definition and the table. The calling agent runs the query. This is a design choice |
| Ontology in Git | Not described in the pages read here | One file per class or relation, checked in CI, with proposed files for new classes ([guide](./ontology_as_files.md)) |
| Review | Every change is a changeset. A policy applies, holds or drops it. Console with review queue | Drafts, and stewards per domain. A plain web page lists what waits for a decision |
| Learns from use | Reads agent traces and proposes changes (preview) | Raises the priority of pages that answered questions no concept could |
| Evaluation | Test sets with baselines in the console | A command that scores your own questions |
| Entity found in two documents with different readers | Keeps the first document's readers. What the second document says about it is [left out, without an error](https://docs.aws.amazon.com/context/latest/userguide/source-acls-unstructured-multiple-documents.html) | A concept is shown only to people who can read all its sources. If two pages share no readers, each gets its own concept |
| Source without permission data | [Treated as public](https://docs.aws.amazon.com/bedrock/latest/userguide/integrate-managed-kb-context.html) | Refused |
| Catalog metadata | [Not filtered per user](https://docs.aws.amazon.com/context/latest/userguide/source-acls-limitations.html) | Filtered by group |
| Two teams define a term differently | Background jobs detect contradictions. The guide pages read here do not say how both versions are shown | Both kept, both shown, both teams' stewards must agree |
| Choosing what the LLM reads | Not described in the pages read here | About 10% of pages, within a call budget |
| Take it with you | Ontologies are uploaded as OWL/RDF. No export is listed on the features page | OKF, Turtle, JSON-LD, GraphML, OSI |
| Cost | Free for catalog metadata. $0.04 per agent-unit, and $5 per GB-month for graphs built from documents | Your servers and your model |
| Scale shown | AWS reports an internal graph of 9 million nodes | 20,000 generated pages, with a stand-in model |

**How far behind.** For a finished product: far. The largest gaps, in the order worth closing:

1. **Proof on real data.** AWS has named customers. This project has generated pages.
2. **Connectors used on real sites.** The Confluence and SharePoint ones here have only met simulated servers.
3. **An evaluation screen**, and learning from agent traces.

**Where this project is ahead on paper:** permissions on text from several sources, disagreements between teams, choosing what to read, export, and running outside AWS. These are design differences found in the documents. They were not tested side by side.

## Context Ontology Accelerator: from its repository

[This AWS project](https://github.com/aws/context-ontology-accelerator) (Apache 2.0, read at `5d3d4a9`, version 0.4.1) is the closest match in purpose. It drafts an ontology from tables and documents, a steward approves it, and agents use it over MCP.

- **Ahead of this project:** formal reasoning (HermiT). This project now checks SHACL rules for relations and properties and uses the class hierarchy, but runs no OWL reasoner. Also ahead: SQL answers through ontology mappings, governed metrics, a web interface, and an installer.
- **Behind, or different:** access is granted per workspace. Its documentation describes no permissions per document. It runs entity extraction over the chunks of every ingested document. It needs an AWS account with Neptune, OpenSearch and Bedrock.

## NVIDIA Auto Ontology: not comparable

It drafts an ontology from database schemas and query history, and answers with SQL. It does not read wiki pages. A fair test needs a question set that mixes tables and documents, and none was run.
