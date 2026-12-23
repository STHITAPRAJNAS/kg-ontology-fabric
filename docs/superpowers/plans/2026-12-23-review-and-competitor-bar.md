# Independent review log and competitor bar

Companion to `2026-12-23-selective-okf-pipeline.md`. The implementing agent should read the latest review before continuing. The reviewer changes no source code.

---

## Review 1: 2026-12-23 07:44 UTC, uncommitted work on `main` (base `f20c1b5`)

This is a snapshot of files being edited, so some failures may be half-finished work.

**Tests: 64 passed, 3 failed** (67 passed before). `ruff check src tests` passes.

### Blocking

| # | Problem | Evidence | Fix |
|---|---|---|---|
| R1 | **SQL files crash extraction** | `multimodal_ingestor.py:651` passes `column_graph_mode="fk_pk_only"`. `CatalogIngestionRequest` only allows `all`, `key_and_tagged`, `none`. Any `.sql` input raises `ValidationError`. | Use `key_and_tagged`, or add the new mode to both `Literal` types in `catalog_ingestor.py` and to the logic at line 500. |
| R2 | **Invented ontology classes are approved** | A fake LLM proposed `PaymentServiceWarpDrive`, citing KB `kb_fake`. It was `APPROVED` with support from 100 KBs and 400 chunks, because the words "payment" and "service" appear in the text. | In `_match_supporting_kb_chunks`, count only evidence IDs that were in that prompt. Word overlap may suggest where to look but must not count as support. Remove fallback step 3, which always gives an unsupported concept one supporter. |
| R3 | **False claims still pass the verifier** | Negated, reversed, wrong-predicate and quote-less claims all return `verified=True`. `provenance_verifier.py` is unchanged. | Plan Task 3. |
| R4 | **Tool checks become human reviews** | `reference_agent/gemini-2.5-pro` exports as `human:reference_agent/gemini-2.5-pro`. | Plan Task 5: copy the actor exactly. |
| R5 | **Missing review dates are invented** | `{"by": "human:bob"}` exports with `ent.updated_at` as its date. | Drop entries with no `at`. |
| R6 | **Teams count as human reviewers** | All 17 concepts across the 5 built-in bundles scan as `human-reviewed`. | Use `team:` for teams. |

### Process

- Work is on `main` with nothing committed. The plan asks for `feat/selective-okf-pipeline`, one commit per task.
- Task 10 (ontology) was started before Tasks 1–5. Missing permissions, silent LLM fallback and the claim check have not been started, as far as this snapshot shows.
- No new tests exist yet. Write them first, as the plan requires.
- Stop after Task 5 for review.

### Good progress

- All 100 of 100 KBs now reach the LLM in induction (3 of 100 before).
- Refund, Reversal and Chargeback stay separate in a test with similar descriptions.
- All 5 built-in bundles pass the official OKF v0.3 validator, and approved concepts show as current.
- The invented warehouse owner is gone.
- Minor: exported `sources` IDs are not unique (validator warning W107), because they are cut at a fixed length. Add a short hash.

---

## Review 2: 2026-12-23 08:46 UTC, commit `7774d27`

**122 tests pass, 0 fail. `ruff` passes on src, tests and examples.** Run on a clean export of the commit with Python 3.12. Tasks 0-8 are committed, including 6a; Task 9 is in progress and was not reviewed. Existing tests were not weakened: the edits add quotes and claim-check replies to fake LLMs, and update the call counts to match.

| Earlier item | Now |
|---|---|
| R1 SQL crash | Fixed. Export passes the official validator, and columns no longer get their own files. |
| R2 Invented classes approved | **Partly fixed.** A made-up KB ID no longer counts. But if the LLM names 3 real KBs, `PaymentServiceWarpDrive` is still `APPROVED` although no text mentions it. Task 10 must check that each cited page really supports the concept. |
| R3 False claims | Fixed in design: quotes are required and a claim check runs after them. **Not yet proven with a real model.** |
| R4, R5, R6 Fake human reviews | Fixed. Tool actors stay as written, reviews with no date are dropped, and no built-in concept shows as human-reviewed. |

### New issues, fix before Task 9 is merged

| # | Problem | Evidence | Fix |
|---|---|---|---|
| N1 | **Page types use partial-word matches** | "Corporate Travel", "Laptop Configuration", "Office Migration" and "Human Operations" are all classed as METRIC, because they contain "rate" or "ratio". "Capital City Tips" is SYSTEM because it contains "api". | Match whole words. Add these titles as tests. This would send ordinary pages to the LLM and to OKF. |
| N2 | **Pages with no date look brand new** | `staleness` is 0.0 and is not listed in `missing`, because a missing date falls back to the current time. Standard LlamaIndex tables have no date, so this affects every page. | Leave the page date empty when the source has none, and list `staleness` as missing. |
| N3 | **De-duplication ignores permissions** | `page_scorer.py` never looks at `acl_groups`. If a restricted page wins over a more widely visible copy, the visible one is rejected and its readers lose the concept. | Only treat pages as duplicates when their permissions match. Add a test. |
| N4 | **Some true facts are rejected** | The rule checker marks "a-svc cannot start without b-db" and "a-svc not only depends on b-db but also on c-db" as contradictions. "Without" was on the plan's own list; that was a mistake in the plan. | Decide only on clear negation. Send "without", "except", "not only" and double negatives to the LLM check. |
| N5 | **Claim test cases are too uniform** | All 30 negated cases match the rule checker's word list, and many share a template. A perfect score here says little. | Add at least 60 varied cases from real text, not written while looking at the rules. |

### Process

- The agent went past **Checkpoint 1** (owner review) and **Checkpoint 2** (a domain expert compares 50 pages) without stopping. Continuing with generated data is fine, but Checkpoint 2 must be shown as open.
- Still to run live: claim-check scoring with Ollama, and the new tables, migrations and row-level security on a **new, separate** PostgreSQL. Current tests use fakes and in-memory stores.
- Commit this file and the plan changes, so they are not lost.

---

## Review 3: 2026-12-23 10:25 UTC, commit `bb5be02`

**149 tests pass, 0 fail. `ruff` passes.** Tasks 9-17 are committed. The new and changed tests I read were not weakened. Every issue below was reproduced on a clean export of the commit, not just read in the code.

**Review 2 items:** N1, N2, N3 and N4 are fixed. N5 is much better: 65 varied cases were added, and the rule checker no longer catches every negated case by itself. R2 is only fixed in the cluster path: `induce_enterprise_tbox` still approves an invented class when the LLM names real KBs. Apply the same page check there, or stop approving from that path.

### Blocking: fix before any more features

| # | Problem | Evidence | Fix |
|---|---|---|---|
| C1 | **Restricted text leaks when a restricted source is deleted** | A concept had one `exec` source and one `public` source. After the `exec` page was deleted, the concept became `public`, but its `description` still held the restricted sentence. The stored conflict also showed that sentence as a quote to a public caller. | In `reconcile_concept_sources_and_acls`, never widen permissions on a kept concept. When a source is removed: keep the old, stricter permissions, set `draft`, and queue a rewrite from the remaining sources. Remove or rebuild conflict quotes, title, aliases and the search text and vector that came from that source. Do the same when a source's permissions are loosened. |
| C2 | **Unchecked LLM text is published as the description** | The page said "excludes reversals". The LLM's description said "INCLUDES reversals and was approved by the CFO". It was kept, with no draft reason. `write()` uses `raw_desc` whenever the other claims pass. | Always use the first verified claim as the description. If a separate summary is wanted, run it through the same quote and claim checks. Treat section headings as untrusted too. |
| C3 | **Long runbooks are cut short without warning** | A 60-step runbook came out with 22 steps and no draft reason, because each source is cut at 3,000 characters (`txt[:3000]`). | Process long pages in ordered parts. If any part of a source was not read, record it in `draft_reason`. For runbooks, compare step counts with the source and block approval on a mismatch. |
| C4 | **Human review survives a content change** | In the C1 case, claims were removed but the concept stayed `stable` and `human-reviewed`. | When meaning changes, move `generated_at` forward and set `draft`, as the rebuild path already does. |

### Should fix

| # | Problem | Fix |
|---|---|---|
| C5 | A steward can find out that a hidden concept exists: a hidden ID returns 403, a missing one returns 404. | Return the same response for both. |
| C6 | A resolved conflict stays resolved when the text behind it changes, because its ID uses only the two concept IDs. | Reopen it when either quote changes. |
| C7 | Steward edits are saved without checking that each claim's source exists and that its quote is in that source. | Validate edits the same way as LLM claims. |

Add a regression test for each. For C1, test `get_concept`, search, conflicts, export and MCP as a public caller.

### Still not proven

- **Nothing has run on a real PostgreSQL, Neo4j or LLM since the new tables and concept code were added.** Row-level security, migrations and concept search SQL are tested only with in-memory stores. Do this before Task 18.
- Checkpoint 2 (a domain expert compares 50 pages) is still open.

---

## Competitor bar

Checked 2026-12-23: NVIDIA/auto-ontology `a460529`, NVIDIA/auto-ontology-eval `c970aba`, gogoymh/ontology-anything `83b10846`. Both are Apache-2.0. Pin these commits when comparing.

### They solve different problems

| | NVIDIA Auto Ontology | ontology-anything | This project |
|---|---|---|---|
| Main input | Database schemas, keys, query history | Any single file: documents, media, tables, code | Embedded knowledge spaces plus warehouses |
| Main output | Certified ontology for text-to-SQL | Extracted facts with provenance | Trusted concepts, graph and retrieval |
| Published strength | #1 BEAVER, #2 BIRD-Interact (text-to-SQL) | Re-DocRED entity F1 0.889, relation F1 0.620 with Gemini 3 Flash | None yet that is comparable |
| Documents | README: planned, not the first use case | Yes | Yes |
| Multi-space permissions, OKF, cross-space conflicts | Per-user permissions; no OKF found in its README or docs | None found in its README or docs | The intended advantage; not proven yet |

### Where to win, and where not to claim a win

**Claim nothing until it is measured with the same data, model and scoring.** Existing numbers here (for example CoNLL04 F1) use different data and models, so they cannot be compared with theirs.

| # | Test | Opponent | Data | Win condition |
|---|---|---|---|---|
| C1 | Fact extraction | ontology-anything `grounded_v17` | Their `datasets/open-holdout`, their scorer, same LLM for both | Relation F1 at least equal, unsupported facts no worse. **Hard: expect to lose at first.** |
| C2 | False-claim rejection | ontology-anything exact verifier | Our `claim_cases.jsonl`, plus 100 cases written by someone else | Fewer false claims accepted, true claims kept within 5 points |
| C3 | Schema to ontology | NVIDIA Auto Ontology | BIRD Mini-Dev and Wide World Importers, same LLM | Gold table and column recall at 5 at least equal. Text-to-SQL accuracy is **not** claimed: this app does not write or run analytic SQL. |
| C4 | Cross-space knowledge | Both, plus plain hybrid search | Tier S corpus and the 30 real questions | Better answer correctness, conflict disclosure and refusal |
| C5 | Permissions | Both, configured as their docs recommend | Tier S restricted pages | Zero leaks here. Report theirs only if the product claims the feature. |
| C6 | Cost | ontology-anything | 2,000-page tier S | At least 5x fewer LLM calls at equal or better C4 correctness |

If C1 cannot be won, **use ontology-anything as a pluggable extractor** behind the existing extraction port, and compete on selection, governance, conflicts and retrieval. Its output already carries provenance and held facts. That is a stronger product than rebuilding 17 tuned extraction strategies.

### Rules for a fair comparison

- Same model, temperature, documents, question order and judge. Hide system names from the judge.
- Let each competitor use its recommended settings, and record them.
- Report every loss. Do not tune on held-out data.
- C1, C3, C4 and C6 use at least 3 runs, with paired confidence intervals.

### Added task

**Task 22b: competitor comparison.** Create `examples/competitors/` with one adapter per system, `run_comparison.py`, and `docs/competitor_results.md`. Run after Task 22. The README may say "beats X" only for a row that met its win condition, naming the test, data, model and commit.

---

## What "enterprise grade" means here

Release only when all of these are true:

- [ ] Zero permission leaks across search, graph, concepts, conflicts, exports and logs
- [ ] No failure is hidden: LLM, sync and permission failures appear in reports and metrics
- [ ] Builds resume after a crash with no duplicate or lost data
- [ ] Every published concept has a source; every human review names a real person and time
- [ ] Database changes are tested on upgrade from the last release, with a rollback note
- [ ] Tier L scale run passes using the `NOBYPASSRLS` role
- [ ] Dependency and secret scans run in CI
- [ ] Metrics cover LLM calls, budget, deferred pages, held facts, conflicts and query misses
- [ ] One real domain beats plain hybrid search on its owner's questions

---

## Owner decisions

- **2026-12-23:** Live tests with Ollama, PostgreSQL and Neo4j are approved. Use new, isolated databases or volumes for tests; never the existing ones. Keep `OMP_NUM_THREADS=2` and `KG_FABRIC_LLM_CONCURRENCY=1`. Only one agent may use the GPU or test containers at a time.
- **2026-12-23:** Domain stewards with the `steward` role approve concepts. Admin alone is not enough. See Task 15.

---

## Work after the takeover (2026-12-23)

The first agent stopped at `bb5be02`. The rest was done on branch `feat/selective-okf-pipeline-claude`, in a separate copy.

**Done:** C1–C7 and R2 fixes, Tasks 18 to 23, live tests on PostgreSQL, Neo4j and Ollama, failure runs, and test C2 against ontology-anything.

**Decisions made without the owner.** Please check them:

1. The table of unanswered questions has no embedding column. Nothing used it.
2. Demand is counted per passage and needs three different callers.
3. Draft concepts appear in answers, labelled as drafts.
4. A concept's description is always its first checked claim, never a separate LLM summary.
5. A claim is asked about twice, the second time without showing its direction. This keeps false facts out and holds back some true ones.
6. A build waits up to 10 minutes for another build of the same tenant.
7. Up to a tenth of the picked pages are pages of another source on a topic already picked.
8. Files missing from a bundle that is sent again are reported, not deleted, unless `remove_missing` is set.

**Open:** test C1, a comparison with NVIDIA Auto Ontology, tier L, 30 real questions, an expert's check of 50 picked pages, and a review of this branch by someone who did not write it.
