# The First Build, Step by Step

What happens between "the documents are loaded" and "agents get definitions and facts", with one example followed all the way through. The example company, Acme Pay, is invented. The scores are what the code really gives these pages.

## The whole sequence

| | Step | LLM? | What agents can do after it |
|---|---|---|---|
| 1 | Connect sources and load them | No | **Search passages and tables, with sources** |
| 2 | Pick the pages worth reading | No | |
| 3 | Ontology: which kinds of things exist | Yes | |
| 4 | OKF concepts: what a term means | Yes | Get cited definitions |
| 5 | Graph facts: what is connected to what | Yes | Ask about dependencies and effects |
| 6 | Stewards review | People | Ask for approved definitions only |
| 7 | Later builds | Only for changes | |

The first build starts by itself when a load has brought new pages. Search works before it, during it and without it.

## Step 1. Load

Acme Pay connects a Confluence space. Each page is stored with its title, labels, space, author, date, views, links **and readers**. Its text is cut into passages, and those are indexed for search by meaning and by words. A page without information about its readers is left out.

## Step 2. Pick pages

**Why not read everything?** Most of a company's pages are notes, news and old plans. Reading them with an LLM costs a lot and fills the graph with noise. All pages stay searchable. The LLM reads only the ones that are likely to explain something.

### 2a. What kind of page is it?

Rules look at the labels, the title and a few phrases in the text, in this order:

| Kind | Typical signs |
|---|---|
| Skipped | archived, templates, meeting and standup notes, fewer than 40 words (12 with a clear title such as "Glossary") |
| Metric | label `kpi`, "rate" or "volume" in the title, "is calculated as" in the text |
| Runbook | label `runbook`, "failover" in the title, numbered steps with "verify" or "restart" |
| Policy | label `policy`, "must not", "approval threshold" |
| Decision | label `adr`, "decision record" in the title |
| System | "service" or "API" in the title, "depends on" in the text |
| Definition | label `glossary`, "is defined as" |
| Other | none of these. If such a page is picked, the LLM sorts it later |

### 2b. How promising is it?

Each page gets a score from 0 to 1:

| Signal | Weight | Full marks for |
|---|---|---|
| Demand | 0.25 | Three or more people asked something that no concept could answer, and this page did |
| Explains something | 0.25 | A label or title such as policy, metric, glossary or runbook. Less for a heading or phrase in the text |
| Authority | 0.20 | An "approved" or "policy" label. 0.8 for a normal space, 0 for a personal space or sandbox |
| Links | 0.15 | As many pages link to it as to the most linked ones |
| Views | 0.15 | As many views as the most read ones |
| Old | up to −0.20 | Starts after one year, full after four |
| Near-copy | −0.50 | A better page has almost the same text |

**A missing signal is not a zero.** If a source gives no view counts, the other signals are weighed among themselves.

Acme Pay's pages on 24 December 2026:

| Page | Kind | Score | Why |
|---|---|---|---|
| Chargeback Fee Policy | Policy | **1.00** | Approved, linked by 38 pages, 420 views |
| Settlement engine failover | Runbook | **0.84** | `runbook` label, well read |
| How we count settled volume | Metric | **0.73** | Has a heading "Definition", 12 links |
| Chargeback Fee Policy 2021 | Policy | 0.58 | Approved, but five years old |
| Team offsite ideas | Other | 0.30 | Explains nothing |
| 2026-12-18 standup notes | Skipped | 0 | Meeting notes |
| Chargeback Fee Policy (copy) | Policy | 0 | Near-copy in a personal space |

Worked out for "Settlement engine failover". There is no demand yet, so that weight is left out:

```
(0.25 × 1.00 explains + 0.20 × 0.80 authority + 0.15 × 0.67 links + 0.15 × 0.77 views) ÷ 0.75 = 0.84
```

Two pages are **not** treated as copies if a number or a word such as "not" differs. "25 USD" against "15 USD" may be a disagreement, and that is worth finding.

### 2c. Which ones are read?

By default 10% of the pages are read, filled in this order:

1. **Pages people needed**, for up to a third of the places.
2. **At least three pages per space**, so that a small team is not forgotten. Up to a third of the places, largest spaces first.
3. **The best scores**, wherever they are.
4. **The other side.** A tenth of the places is kept for pages of other sources about a topic already picked. That is how two teams with different definitions are noticed.
5. **A random 5%**, to notice if the rules overlook something.

A real example: of 5,722 documents of the [test company](./retrieval_results.md), 573 were picked: 353 for their score, 191 as the minimum of their space and 29 at random. Most were runbooks (277), systems (97) and policies (71). Of 2,829 Slack channels and threads 98 were picked, and of 260 Confluence pages 138.

Every decision is stored with its reasons in `kg_page_selection`:

```sql
SELECT status, reasons FROM kg_page_selection WHERE page_id = '…';
-- SELECTED | ["classified as runbook", "title/label concept cue", "official space 'SRE'", "top global score"]
```

## Step 3. Ontology

The LLM reads the picked pages in groups and proposes **kinds of things** and **relations**, not data:

```
Kinds:      Service, Fee, Metric, Team
Relations:  Service DEPENDS_ON Service,   Team OWNS Service
```

A proposal that enough sources or passages support is approved by itself. The rest waits for a person. A company that wants to decide everything itself [writes the ontology as reviewed files](./ontology_as_files.md); builds then cannot change it.

## Step 4. OKF concepts

For each topic, the LLM writes what it **means**, one claim at a time. Each claim needs an exact quote. A claim whose quote is not in the source is dropped.

```yaml
type: Metric
title: Settled Volume
status: draft                      # until a steward approves it
sources:
  - id: s1
    title: How we count settled volume
```
> Settled volume is captured volume minus refunds. [s1]

**When teams disagree, both sides stay.** Suppose a page of the Risk team says that settled volume also leaves out chargebacks. The app keeps two concepts and records a conflict. An agent that asks gets both, and is told that they differ.

A concept can be seen only by people who may read **all** of its sources.

## Step 5. Graph facts

From the same pages, the LLM takes facts of the kinds that the ontology knows:

```
settlement-engine  DEPENDS_ON  ledger-db      "The engine writes every entry to ledger-db."
```

A second check asks whether the quote really says this, and in this direction. A doubtful fact goes to a waiting list (`GET /v1/graph/held-facts`), not into the graph. Tables of Databricks, Snowflake and others come into the graph from their catalog, without an LLM.

## Step 6. Review

A person with the `steward` role for a domain approves concepts, settles conflicts and decides on waiting facts. Until then a concept is used and marked as a draft. An agent can leave drafts out with `include_drafts: false`.

## Step 7. Later builds

Only new and changed pages go to the LLM. If nothing changed, it is not called at all. Questions that no concept could answer raise the score of the pages that did, so the selection follows what people really ask.

## How they work together in one question

*"Can we restart the settlement engine during the day?"*

1. **OKF** knows "Settlement engine" and points to its source page, the failover runbook.
2. **The graph** adds that it depends on `ledger-db`.
3. **Search** finds passages by meaning and by words.
4. The hits go into **one ranking**, limited to what this user may read. Pointers of OKF concepts can join it with `KG_FABRIC_CONCEPT_WEIGHT=0.3`. That is off, because [our test](retrieval_results.md#pointers-of-okf-concepts-in-the-ranking) found no clear gain, and harm at 2.
5. The agent gets the definition, the fact and the steps of the runbook, each with its source, and writes the answer.

## Many and large knowledge bases

Ten percent of 5,000 pages is an evening's work. Ten percent of a million is not. Plan the reading:

| Setting | What it does | Example |
|---|---|---|
| `KG_FABRIC_LLM_PAGE_SHARE` | Share of all pages that is read in the end | `0.02` for a large estate |
| `KG_FABRIC_LLM_BUDGET_MAX_CALLS`, or `llm_budget` in the request | Most LLM calls per build. The next build goes on with the next best pages | `10000` each night |
| `kb_ids` in `POST /v1/jobs/build` | Builds only these knowledge bases | One domain at a time |

**An example.** 40 knowledge bases with 1,000,000 pages, share 2%: 20,000 pages to read. In our [scale test](./scale_results.md) a page took about five LLM calls, so this needs about 100,000 calls, or ten nights with 10,000 calls. Meanwhile all million pages can be searched.

**A good order:**

1. Load everything. Search works at once and needs no LLM.
2. Build one domain that has a steward and real questions.
3. Look at what was picked, and correct labels or the share.
4. Add a budget and let the other domains follow, night by night.

**Limits to know:**

- One build loads the text of all pages of its knowledge bases into memory. 20,000 pages took 2.6 GB, so 200,000 would need about 25 GB. Build large tenants in parts with `kb_ids`.
- 200,000 pages in one build have not been tested. Search has been, with [512,000 documents](./retrieval_results.md).
- A definition is compared with those of other knowledge bases only if both are in the same build. Put knowledge bases that share terms together. If a concept also uses pages outside the build, it is left as it is.
