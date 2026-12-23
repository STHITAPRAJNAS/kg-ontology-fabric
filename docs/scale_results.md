# Scale, Failure and Accuracy Results

Measured on 2026-12-23. The pipeline is described in [`how_the_app_works.md`](./how_the_app_works.md), section 4.

**What this shows.** The system holds up to 20,000 pages: it stays within its LLM budget, leaks nothing, survives crashes and does not repeat work. **What it does not show.** The pages are generated, and tiers S and M use a stand-in for the LLM. Nothing here says how well it reads your own wiki. That needs your pages and your questions (see the end).

## Setup

- PostgreSQL 16 with pgvector and Neo4j 5 in new Docker containers, Windows workstation, two CPU threads, database role without the right to bypass row-level security.
- Pages come from `examples/scale/generate_corpus.py`: ten domains, notes and old plans around about 4% useful pages, planted conflicts, false statements, near-copies, hidden instructions, and pages without permissions. Half of the useful pages have no labels and a plain title such as "Before you touch the refund window".
- The stand-in LLM (`fake_llm.py`) knows the planted truth and gives a wrong answer 5% of the time. It tests the system, not a model.
- Seed 7 was used while developing. **The numbers below are for seed 23**, held-out half.

## Scale

| Check | Target | S: 2,000 pages | M: 20,000 pages |
|---|---|---|---|
@@SCALE@@

Tier L (200,000 pages) was **not run**. Memory grows with the number of pages, because the concept step loads the text of a whole tenant. At this rate L would need about 25 GB, well over its 4 GB target. Until that step reads in parts, split a tenant of that size or give the build pod the memory.

## Failures (tier S)

Each case ends with normal builds until nothing is left to do. The result must equal a build that was never disturbed: the same facts, concepts, conflicts and picked pages.

| What happened | Result |
|---|---|
@@FAIL@@

## Defects these runs found

All are fixed, and each has a test.

| Found | Before | After |
|---|---|---|
| Two builds at once | 144 duplicate facts | none |
| 20% of LLM calls fail | 14 facts and 37 concepts lost until the pages were edited | nothing lost |
| 1% of pages change (M) | 355 LLM calls, because the random sample was redrawn | @@M1PCT@@ |
| One side of a disagreement never read (seed 23, S) | 78% of conflicts found | @@SCONF@@ |
| Disputed sentence missing from the evidence (seed 23, S) | 10 of 18 conflict questions had both sides | @@SQ@@ of 18 |
| Reversed facts accepted by qwen3:8b | 24 to 32 of 43 | 0 of 43 |
| Ollama cut long prompts | no error | refused, logged, counted |

## Claim checking with real models

`examples/score_claim_checker.py`, five claims per request. "False accepted" should be at most 2%, "true kept" at least 85%.

| Model | Claims | False accepted, before | False accepted, now | True kept, before | True kept, now |
|---|---|---|---|---|---|
| qwen3:8b | development (215) | 26 of 172 (15%) | **1 of 172 (0.6%)** | 43 of 43 | 43 of 43 |
| qwen3:8b | held out (150) | 14 of 120 (12%) | **1 of 120 (0.8%)** | 28 of 30 | 24 of 30 (80%, **miss**) |
| qwen2.5:7b | held out | 20 of 120 (17%) | 3 of 120 (2.5%, **miss**) | 30 of 30 | 17 of 30 (57%, **miss**) |
| qwen2.5:14b | held out | 12 of 120 (10%) | 1 of 120 (0.8%) | 30 of 30 | 15 of 30 (50%, **miss**) |

The check now prefers to hold a true fact rather than let a false one in. Held facts are not lost: `GET /v1/graph/held-facts` lists them for review. Of these three models only qwen3:8b is worth using for this. The held-out claims were written by the same author as the checker, on short sentences.

@@LIVE@@

## Not proven

- **Real questions.** Run about 30 of your own with known answers: `python examples/scale/run_qa_eval.py --questions FILE`. Until then, whether concepts answer better than plain search on your data is open.
- **Real pages.** An expert should compare about 50 picked pages with their own choice.
- **The evidence threshold** (0.70) was set on generated questions that reuse the wording of the pages. Real questions are worded differently. Set it again with `calibrate_threshold.py`.
- **Conflicts** were planted between pages whose titles contain the same term. Teams that use different names for one thing will be harder to match.

## Run it again

```bash
python examples/scale/run_scale.py --tier S --seed 23 --admin-dsn postgresql://... --neo4j bolt://...
python examples/scale/run_failures.py --tier S --admin-dsn postgresql://... --neo4j bolt://... --restart-pg "docker restart ..." --restart-neo4j "docker restart ..."
python examples/score_claim_checker.py --provider ollama --model qwen3:8b
```

Use a database server made for the test. The scripts create and drop databases.
