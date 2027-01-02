# Comparison With Other Tools

Short version, with how each test was made fair: [Benchmarks](./benchmarks.md).

Last changed on 2027-01-02. Two comparisons on this page were **measured** (Cognee, ontology-anything). The rest come from **published documents**, because the products need an AWS account or read other kinds of data. They support no claim that this project beats those products.

## Cognee: a tie on permissions and joined answers

Measured on 2027-01-02 with `qwen3:8b` for both, by a rule that was committed before the run. Twelve cases in which two pages with different readers speak about one thing, eight people, 57 questions each. Cognee 1.6.21 got one dataset for each set of readers. This project keeps one graph and the readers of each page.

| | This project | Cognee |
|---|---|---|
| Leaks | 0 | 0 |
| Permitted facts returned | 104 of 104 | 104 of 104 |
| Questions that need two pages, both facts returned | 6 of 6 | 6 of 6 |

A win needed at least two more joined answers than Cognee. Cognee gave all of them, so **this supports no claim that this project is safer or connects more**. The questions name the thing they ask about, which makes them easy for both. Rule, limits and raw answers: [scenario 20 with Cognee](../examples/enterprise_rehearsal/README.md#scenario-20-with-cognee).

## ontology-anything: measured on company pages

**With the same small local model (qwen3:8b), this project found six to seven times as many true facts and let fewer than half as many wrong ones through.** 30 passages that nobody had used for tuning, qwen3:8b for both, the same 28 relations for both, 2026-12-26.

| | This project | ontology-anything |
|---|---|---|
| Facts given | 265 | 212 |
| True, judge A | **180 (68%)** | 26 (12%) |
| True, judge B | **188 (71%)** | 29 (14%) |
| Wrong, judge A / B | **85 / 77** | 186 / 183 |
| Facts of the answer key found, of 306 | **74** | 25 |
| Traps let through, of 91 | 4 | **1** |
| Time for all passages | **455 s** | 1,521 s |

- **The rule was set before the run:** a win needs at least as many true facts and fewer wrong ones, for each judge. The code was committed before the run (`95669f5`), the passages were run once per setting, and nothing was changed afterwards.
- **Judges:** two separate runs of a hosted language model, not people. They saw one shuffled list and did not know which tool a fact came from. They agreed on true or not true for 468 of 481 facts.
- **Not luck of a few passages:** this project had more true facts in 26 of 30 passages and never fewer (judge A). Drawn again at random by passage, the lead is 100 to 215 true facts and 17 to 191 fewer wrong ones (95%).
- **Wrong facts are not spread evenly:** in 9 of 30 passages this project had more wrong facts than the other tool, because it gives more facts there.
- **Second run of each:** this project 267 facts with the same number of true ones, ontology-anything the same 212.

**What is still weak here.** Three of ten facts are wrong: a wrong value, a person credited with something they only mentioned, or a job title taken for a team. Three of four facts in the key are missed. A trap is a planned, possible or denied statement, and this project let more of them through.

**Limits.** The pages come from EnterpriseRAG-Bench, a public test with the documents of an invented company, so your own pages can give other numbers. ontology-anything `83b10846` ran its default strategy with `--check-direction` and thinking off. Its authors use hosted models, so this says nothing about its published scores. This project was developed with qwen3:8b on 30 other pages of the same company, and the other tool was not. The result says nothing about Claude on Bedrock.

**Its thinking mode.** ontology-anything ran once more on the same passages with thinking on. Two new judges, one list with the first run of this project:

| | This project | ontology-anything, thinking |
|---|---|---|
| Facts given | 265 | 233 |
| True, judge C / D | **185 / 185** | 60 / 57 |
| Wrong, judge C / D | **80 / 80** | 173 / 176 |
| Facts of the answer key found, of 306 | **74** | 35 |
| Traps let through, of 91 | 4 | **3** |
| Time | **455 s** | 3,000 s |

Passages, answers and verdicts: [`examples/competitors/results`](../examples/competitors/results/README.md).

### The same passages with a larger model (2026-12-30)

| 30 passages, `qwen3.8:27b` for both | This project | ontology-anything |
|---|---|---|
| Facts given | 306 | 671 |
| True, judge A / B | 287 / 287 | **393 / 381** |
| Wrong, judge A / B | **19 / 19** | 278 / 290 |
| Share of its facts that is right | **94%** | 57 to 59% |
| Facts of the answer key found, of 306 | 114 | **146** |
| Traps let through, of 91 | **1** | 20 |
| Time | 147 minutes | **67 minutes** |

- **By the rule of the first test this is not a win:** this project has 15 times fewer wrong facts, but also fewer true ones. The lead of ontology-anything in true facts is 2 to 211 for judge A and -8 to 195 for judge B, when passages are drawn again at random (95%).
- **What fits which use:** where a wrong fact does harm, 94% against 57 to 59% matters more. Where a person checks the facts anyway, the other tool brings more to check.
- **Most wrong facts of ontology-anything** connect two things that do belong together, with the wrong relation or the wrong way round (201 to 229 of 278 to 290).
- **Judges:** two separate runs of a hosted language model, blind as before. They agreed on true or not true for 907 of 922 facts.
- **Not equal to the first test:** these 30 passages had been seen in the first test, and this project changed after it. Nothing was tuned on them for this run. Both tools ran once. ontology-anything ran without thinking.
- **A failed first try:** on 2026-12-29 the wrong Docker image was started and ontology-anything gave no answers. That run was thrown away.

### New pages, after the change (2026-12-30)

| 30 new passages, `qwen3.8:27b` for both | This project | ontology-anything |
|---|---|---|
| Facts given | 490 | 782 |
| True, judge A / B | 444 / **457** | **450** / 437 |
| Wrong, judge A / B | **46 / 33** | 332 / 345 |
| Share of its facts that is right | **91 to 93%** | 56 to 58% |
| Time | **50 minutes** | 77 minutes |

- **Unread passages:** one from each of 30 knowledge bases, drawn at random before the run. None was used in an earlier test or for development. Code `a8277ac`, one run per tool, nothing changed afterwards. There is no answer key for these pages.
- **Judges:** blind as before. They agreed on true or not true for 1,166 of 1,214 facts.
- **The tools find different things:** only 58 facts were given by both. ontology-anything gives more facts about parts of things and about what a rule applies to, this project more about who asked for, proposed or did something.

### Sixty more new pages (2026-12-30)

| 60 new passages, `qwen3.8:27b` for both | This project | ontology-anything |
|---|---|---|
| Facts given | 1,036 | 1,536 |
| True, judge A / B | **1,004 / 1,003** | 906 / 908 |
| Wrong, judge A / B | **32 / 33** | 630 / 628 |
| Share of its facts that is right | **97%** | 59% |
| Time | 182 minutes | **172 minutes** |

- **The third test with this model.** The first was lost and the second was level, both are above. Between the second and this one, the project got the turning of reversed facts. Nothing was tuned on these 60 pages, and nothing was changed after the run. Code `e7fbdc7`, one run per tool.
- **Judges:** blind as before, two for each of 8 parts. They agreed on true or not true for 2,335 of 2,384 facts. They are the same kind of model, so they can share a mistake. No person has checked the verdicts yet.
- **Where the wrong facts of ontology-anything come from:** mostly a real connection with the wrong relation or direction (446 to 458 of about 630). This project holds such facts back for a person to look at: 439 on these pages.
- **Different things again:** only 188 facts were given by both.
- **On the 30 pages of the first test,** which have an answer key, the version before this one found 144 of 306 key facts and stepped into 9 of 91 traps. ontology-anything found 146 and stepped into 20. These pages were known by then, so this is no new test.

## ontology-anything: measured on its own public benchmark

**First run.** 160 texts of the held-out set of ontology-anything, its labels, its schema of 3 classes and 9 relations, and its scoring rules. qwen3:8b for both, code `95669f5`, 2026-12-26.

| | Names, F1 | Facts, F1 | 95% interval of the difference (this project minus the other): names, facts |
|---|---|---|---|
| Re-DocRED, 60 texts | 0.430 against **0.585** | 0.064 against 0.110 | -0.238 to -0.079, -0.108 to +0.004 |
| CrossRE, 50 texts | 0.377 against **0.553** | **0.085** against 0.017 | -0.284 to -0.064, +0.009 to +0.142 |
| RED-FM, 50 texts in other languages | 0.353 against 0.453 | 0.000 against 0.000 | -0.245 to +0.036, 0 |

**This project lost on names.** It kept a name only as part of a fact, and gave no name at all for 53 texts. For facts it is more careful: on Re-DocRED 36% of its facts match a label, and it finds 3.5% of the labels. The other tool has 7% and 34%. It needed 16 minutes, the other tool 113. 23 of its 815 answers were not found word by word in the text, and none of the other tool's.

**Second run, after a fix.** The project now asks for names in a step of their own. That was tuned on the development texts of `datasets/open`, and run once on its test texts, which it had not read before. Code `965c4fb`, qwen3:8b for both, 2026-12-26.

| | Names, F1 | Facts, F1 | 95% interval of the difference (this project minus the other): names, facts |
|---|---|---|---|
| Re-DocRED, 60 texts | **0.675** against 0.607 | 0.184 against 0.126 | +0.018 to +0.119, -0.005 to +0.123 |
| CrossRE, 50 texts | **0.670** against 0.516 | **0.193** against 0.024 | +0.065 to +0.245, +0.054 to +0.291 |

| Precision / recall | Names: this project | Names: ontology-anything | Facts: this project | Facts: ontology-anything |
|---|---|---|---|---|
| Re-DocRED | 0.606 / 0.761 | 0.549 / 0.679 | 0.503 / 0.112 | 0.073 / 0.473 |
| CrossRE | 0.590 / 0.776 | 0.440 / 0.625 | 0.231 / 0.166 | 0.012 / 0.483 |

It took this project 1,512 seconds and the other tool 6,441. 20 of its 2,123 answers were not found word by word in the text, and none of the other tool's. The set in other languages was not run again. Scores for each text: [`public_texts_run2`](../examples/competitors/results/README.md).

## ontology-anything: measured on short sentences

These numbers are from 2026-12-23. The extractor changed after that, for real pages. On 2026-12-26 this project found 25 of 32 facts of the third set with 0 false, and 20 of 30 of the second set with 1 false. **So on short sentences ontology-anything finds more true facts, and this project lets fewer false ones through.**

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

Limits of this test: ontology-anything `83b10846` ran `grounded_v17` with its exact evidence check and `--check-direction`. Its authors use hosted models (Gemini 3 Flash and a decision model), not an 8B local one, so this says nothing about its published scores. The sentences are short, and the author of this project wrote them all. Its own benchmark is in the section above.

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

## NVIDIA Auto Ontology: test planned

[It](https://github.com/NVIDIA/auto-ontology) drafts an ontology from database schemas and query history, and its agent answers with SQL. It also takes uploaded documents now (read at `cd83e8c`, 2026-12-31). The plan and the rules of a test on one computer with one model: [`examples/ontology_products`](../examples/ontology_products/README.md). No results yet.
