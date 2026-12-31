# Scale, Failure and Accuracy Results

Measured on 2026-12-23. The pipeline is described in [`how_the_app_works.md`](./how_the_app_works.md), section 4.

**What this shows.** The system holds up to 20,000 pages: it stays within its LLM budget, leaks nothing, survives crashes and does not repeat work. **What it does not show.** The pages are generated, and tiers S and M use a stand-in for the LLM. Only the smallest tier ran with a real one. Nothing here says how well it reads your own wiki. That needs your pages and your questions (see the end).

## Setup

- PostgreSQL 16 with pgvector and Neo4j 5 in new Docker containers, Windows workstation, two CPU threads, database role without the right to bypass row-level security.
- Pages come from `examples/scale/generate_corpus.py`: ten domains, notes and old plans around about 4% useful pages, planted conflicts, false statements, near-copies, hidden instructions, and pages without permissions. Half of the useful pages have no labels and a plain title such as "Before you touch the refund window".
- The stand-in LLM (`fake_llm.py`) knows the planted truth and gives a wrong answer 5% of the time. It tests the system, not a model.
- Seed 7 was used while developing. **The numbers below are for seed 23**, held-out half.

## Scale

| Check | Target | S: 2,000 pages | M: 20,000 pages |
|---|---|---|---|
| LLM calls in the first build | S 2,000, M 20,000 | 953 | 9,513 |
| Pages the LLM read | about 10% | 198 of 1,979 | 1,979 of 19,787 |
| Pages without permissions let in | 0 | 0 of 21 | 0 of 213 |
| Restricted text shown to the wrong caller, all outputs | 0 | 0 | 0 |
| Useful pages picked | at least 80% | 96% (53 of 55) | 98% (596 of 609) |
| The same, pages with plain titles only |  | 92% (23 of 25) | 97% (200 of 207) |
| The same, picking at random |  | 18% | 11% |
| Planted conflicts found | at least 80% | 94% (17 of 18) | 88% (191 of 216) |
| Conflicts reported that are real | at least 80% | 37 of 37 | 351 of 352 |
| False facts in the graph | at most 2% | 0 of 37 | 0 of 384 |
| True facts found |  | 37 of 48 | 382 of 480 |
| Concepts approved by instructions hidden in a page | 0 | 0 | 0 |
| OKF validator errors | 0 | 0 in 186 files | 0 in 1,763 files |
| LLM calls when nothing changed | 0 | 0 | 0 |
| LLM calls after 1% of pages changed | at most 3% of the first build | 7 of 953 | 63 of 9,513 |
| p95 time to find evidence, concept question | 1.2 s | 0.33 s | 0.40 s |
| p95, fact question | 1.8 s | 0.42 s | 0.98 s |
| p95, relationship question | 2.5 s | 0.74 s | 0.92 s |
| Peak memory of the build, before the change below | 4 GB | 0.4 GB | 2.6 GB |
| First build, stand-in LLM |  | 18 s | 187 s |

Tier L (200,000 pages) was **not run**. Its size was tested with longer pages instead, see the next section.

## Memory with 200,000 pages

Measured on 2026-12-25. A build used to hold the text and the vectors of all pages. Now it reads pages in parts and keeps about 5 KB for each, however long it is. Texts are loaded only for the pages that were picked and for possible copies.

The generated pages of the tiers are short. These have about 5 KB of text in four passages, like real ones (`generate_long_pages.py`), in 40 knowledge bases. About 1.5 GB of every number is the program with its language model for personal data.

**Reading, comparing, scoring and picking pages**

| Pages | Peak before | Peak now | Time before | Time now | Same pages picked |
|---|---|---|---|---|---|
| 5,722 real ones ([test company](./retrieval_results.md)) | 3.1 GB | 1.5 GB | 86 s | 26 s | Yes |
| 19,806 | 5.6 GB | 1.7 GB | 152 s | 66 s | Yes |
| 49,511 | not run, about 12 GB | 1.8 GB | | 3 minutes | not compared |
| 198,053 | not run, about 43 GB | 3.0 GB | | 12 minutes | not compared |

"Same" means that status, score, reasons and copies of every page are equal. "About" is calculated from the 19,806 pages. Other programs used the computer at the same time, so times are rough.

**A whole build of 198,053 pages**, stand-in LLM, 19,806 pages picked, 17,912 concepts, 4,000 passages in five batches: **4.5 GB** of private memory at the peak, of which 2.0 GB are there before it starts. That is over the 4 GB target. The part above 3.7 GB comes from the concepts, which each batch loads several times.

**What this means for a worker**

- One tenant with 200,000 pages: allow 6 GB.
- Builds of different tenants in one process add up: 2 GB for the program, and up to 2.5 GB for each tenant of this size. Two of them make about 7 GB. This is calculated from the single build, not measured.
- A million pages were not tested. Calculated from these numbers, picking pages needs about 9 GB. Build such a tenant in parts with `kb_ids`.
- For existing tables that are read in place, each build still loads the text of one knowledge base at a time. Each passage is also searched for personal data, 20 to 45 ms for each on this computer.
- The batches of one job read the pages once. Between two jobs nothing is kept.
- While many concepts are saved or loaded, the process does not answer other requests: up to 138 seconds with 17,912 concepts. A job that is silent for 45 seconds can be taken for lost. Run builds of this size in a worker of their own and raise `job_stale_timeout_sec`.

## Failures (tier S)

Each case ends with normal builds until nothing is left to do. The result must equal a build that was never disturbed: the same facts, concepts, conflicts and picked pages.

| What happened | Result |
|---|---|
| Killed right after each of five stages of the build | Same as an undisturbed build, five times |
| 20% of LLM calls got no answer | Same. 183 passages were reported as not read, and the next build read them |
| Two builds of one tenant at once | Same |
| PostgreSQL restarted during the build | Same, after the failed build was run again |
| Neo4j restarted during the build | Same |

## Defects these runs found

All are fixed, and each has a test.

| Found | Before | After |
|---|---|---|
| Two builds at once | 144 duplicate facts | none |
| 20% of LLM calls fail | 14 facts and 37 concepts lost until the pages were edited | nothing lost |
| 1% of pages change (M) | 355 LLM calls, because the random sample was redrawn | 63 calls |
| One side of a disagreement never read (seed 23, S) | 78% of conflicts found | 94% |
| Disputed sentence missing from the evidence (seed 23, S) | 10 of 18 conflict questions had both sides | 17 of 18 |
| Reversed facts accepted by qwen3:8b | 24 to 32 of 43 | 0 of 43 |
| Ollama cut long prompts | no error | refused, logged, counted |

### Found by the build on 5,722 documents (2026-12-28)

- **A long build was given up after three lost workers,** even when it had got on in between. Now only three tries in a row without progress end it. The build then survived hard stops, a crash of the computer and a move of the model to another machine.
- **Servers that started at the same moment blocked each other** while they created the search index. They take turns now.
- **Graph names pushed the right passages down.** See [Benchmarks](./benchmarks.md#where-the-graph-helps).
- **Known limit:** facts are stored once per batch, so a lost worker costs the model calls of its current batch.

### Tried and left out: a rule for "has value" (2026-12-28)

"Has value" is the most frequent relation (1,182 of 7,379 facts), and the model also uses it for contacts, headings and explanations. A rule that accepts only settings (`key: value`) and measured amounts was tuned on 158 judged facts and then checked once on 100 fresh ones.

| 100 fresh facts, mean of two judges | Without the rule | With the rule |
|---|---|---|
| Right among the accepted | 60% | 81% |
| Right facts in the graph | about 60 | about 21, and 2 or 3 as a limit |

It held back 37 right facts for 33 wrong ones, so it was not built in. Another wording of the relation for the model did not help either (67% and 70% of all facts right, instead of 72% and 73%).

### Local models on the same passages (2026-12-28)

Is the model or the code the limit for the quality of the graph? The same code read the same 60 passages of EnterpriseRAG-Bench with three models, each doing all steps (reading and claim checking). The facts of all three were mixed, without model names, and judged blind by two independent judges. The judges agree on 95% of the 1,281 facts.

| | `qwen3:8b` | `qwen3-coder:30b` | `qwen2.5:32b` |
|---|---|---|---|
| Facts accepted | 397 | 647 | 433 |
| Of these right (judge A / judge B) | 70.0% / 69.5% | 68.9% / 70.9% | **87.5% / 88.0%** |
| Right facts, mean of both judges | 277 | **452.5** | 380 |
| Wrong facts, mean of both judges | 120 | 194.5 | **53** |
| Time for the 60 passages on a Mac Studio | 73 min | **29 min** | 128 min |

- **`qwen2.5:32b` against `qwen3:8b`:** 18 points more facts right (95% interval over passages: 12 to 24) and 1.15 to 1.68 times as many right facts.
- **`qwen3-coder:30b` against `qwen3:8b`:** no difference in the share of right facts (-6 to +6 points), but 1.36 to 1.98 times as many right facts, and more wrong ones too.
- "Has value" was right in 71%, 55% and 95% of the cases, and "carried out" in 66%, 60% and 89%. The better model does what the rule above could not.
- **Limits:** 60 passages of one made-up company, one run per model, judges that are language models too. Neither Claude Sonnet nor the effect of better facts on retrieval was tested.

**A second round with `qwen3.8:27b`.** Same passages, same code. Its facts were mixed with those of two models of the first round and judged by two new judges, who agree on 98% of the 1,156 facts.

| | `qwen3:8b` | `qwen2.5:32b` | `qwen3.8:27b` |
|---|---|---|---|
| Facts accepted | 397 | 433 | 537 |
| Of these right (judge A / judge B) | 69.0% / 69.5% | 87.1% / 88.9% | **96.6% / 96.6%** |
| Right facts, mean of both judges | 275 | 381 | **519** |
| Wrong facts, mean of both judges | 122 | 52 | **18** |
| Time for the 60 passages on a Mac Studio | **73 min** | 128 min | 83 min |

- Against `qwen3:8b` that is 27 points more facts right (95% interval over passages: 21 to 34) and 1.5 to 2.3 times as many right facts.
- **Best local choice so far: `qwen3.8:27b`** (18 GB). The default stays `qwen3:8b`, which fits on a small graphics card.
- It is strict with plans and acceptance criteria, as the rules ask. It was not counted how many right facts it held back.
- In 8 of the 60 passages an answer reached the length limit, so facts at the end of these answers are missing.
- Requests at the same time did not make it faster in Ollama 0.40 (about 19 tokens a second with one or four). `qwen3:8b` doubles its speed with four.

The test waited up to 900 seconds for an answer (`KG_FABRIC_LOCAL_LLM_TIMEOUT_SEC`; the default is 120). To repeat it: `examples/competitors/real_pages.py --model ...`, then `examples/competitors/blind_judge.py`.

## Many knowledge bases: which ones to search, and how (2026-12-29)

**The test.** EnterpriseRAG-Bench split along its own folders into 70 knowledge bases: 17 wiki spaces, 21 chat channels, 7 mailboxes, 7 shared drives, 6 groups of repositories, and tickets, plans, calls and customer records. Together 124,208 passages, 23,768 documents, 94 to 500 per KB. All 70 are tables of somebody else: the app stores pointers, no text and no vectors. 470 questions name their documents, and 84 of them need 2 to 8 KBs. Half of the questions were used for development. The numbers below come from the other half (40 questions that need several KBs, 193 that need one), used once.

### Choosing the KBs

Above `KG_FABRIC_FANOUT_MAX_KBS` source tables, only the best fitting ones are searched. The default was 16 for the
measurements below. Since 2026-12-30 it is 24. With 209 source tables, 130 of them messy copies
([rehearsal](../examples/enterprise_rehearsal/README.md)), 80 development questions gave:

| Tables searched | Right documents in the first five | In the package | Median time |
|---|---:|---:|---:|
| 16 | 71.8% | 77.4% | 0.45 s |
| **24** | **77.3%** | **80.9%** | **0.54 s** |
| 32 | 78.0% | 81.4% | 0.65 s |
| all 209 | 75.5% | 82.6% | 3.2 s |


| 16 of 70 KBs picked | Before: topic groups | Now: topic groups, words and word pairs |
|---|---|---|
| Needed KBs among them, questions that need several | 69% | **89%** (+20, 95% interval +12 to +29) |
| All needed KBs among them | 40% | **65%** |
| Needed KB among them, questions that need one | 85% | **90%** (+5, +0.5 to +9) |

- The words are ranked with CORI, a known method for choosing among search indexes. The pairs are neighbouring words such as "proxima bank" or "retry budget".
- It takes 6 ms, no LLM, and 11 MB for these 124,208 passages. Pairs that stand in one passage only are left out. That saves three quarters of the size and cost up to 3 points on the development half.
- The counts are kept per set of readers. Nobody can learn from the choice that a hidden passage exists.

**Graph and OKF do not choose the KBs, because they did not help.** On the development half, topics and words found 84% of the needed KBs, with the names of the graph 85%, with OKF concepts 88%, and with plain word pairs 93%. Adding graph or OKF to the pairs brought nothing. The graph of that test was built by `qwen3:8b` and had read 176 of the 23,768 pages, so a larger graph from a better model could change this.

### Words count in source tables too

Source tables have vectors only. Now the 40 nearest passages of each chosen KB are read, ranked by the words of the question (BM25), merged with the vector ranking, and forgotten. `KG_FABRIC_SOURCE_KEYWORD_POOL` sets the number, 0 turns it off.

| 233 unused questions, `get_context`, 6,000 tokens | Before, 16 KBs | Before, all 70 | **Now, 16 KBs** | Now, all 70 |
|---|---|---|---|---|
| Right documents in the first 5 passages | 52.2% | 55.5% | **70.6%** | 74.4% |
| The same, questions that need several KBs | 49.7% | 61.1% | **72.9%** | 75.3% |
| Right documents in the pack | 54.8% | 59.9% | **72.0%** | 75.9% |
| Expected facts in the pack, by their words (far too strict, see below) | 14.4% | 16.1% | **20.3%** | 20.3% |
| Median time | 313 ms | 564 ms | 547 ms | 1,575 ms |

- Now against before, both with 16 KBs: +18 points for the first five (+13 to +24) and +6 points for the facts (+3 to +9).
- Searching all 70 finds 4 points more documents than 16 (0.5 to 7) and no more facts, and takes three times as long.
- On the development half, the app's own full index, which does store the text, found 70% and 80% of the right documents (several KBs, one KB), against 65% and 74% for source tables with 16 KBs.
- **Limits:** one made-up company, one small embedding model (`bge-small-en-v1.5`), one PC without its graphics card.

### How much of the answer reaches the agent (2026-12-29)

An earlier version of this page said that one fifth of the expected facts reach the agent. **That was an error of the check, which looks for the words of a fact.** Even in the complete documents that hold the answer, it finds only 24% (one KB) and 34% (several KBs) of the facts.

So the packs were judged by meaning. `qwen3.8:27b` read each pack and decided for each expected fact whether the pack holds it. 100 questions of the development half: 44 that need several KBs, 56 that need one. Same 70 source tables, 16 searched.

| Facts held | 2,000 tokens | 6,000 tokens | 12,000 tokens |
|---|---|---|---|
| Questions that need one KB (209 facts) | 64% | **86%** (+22, 95% interval +9 to +35) | not measured |
| Questions that need several KBs (553 facts) | 35% | **59%** (+25, +18 to +32) | **69%** (+9 more, +5 to +14) |
| Questions with every fact in the pack: one KB / several KBs | 62% / 9% | 79% / 30% | – / 41% |

- **So the default size went from 2,000 to 6,000 tokens,** and a pack now says when more passages fit than it could hold.
- **How far to trust the judge:** two independent judges (Claude) read 151 of its decisions blind. They agree with it on 90% and 91%, and with each other on 150. Its errors go both ways (8 facts too many, 6 or 7 too few). In packs made for another question it still saw 8 of 99 facts.
- **Tried without gain,** in a simulation on the same questions: 18 other ways to fill the pack (more documents with fewer passages each, passages cut to the best sentences, and others), and a search for each part of the question. Reading on in the two best documents stayed best.

**Final check on 96 unused questions (2026-12-30).** Both sides return 6,000 tokens, so this is the effect of the better KB choice and of the keyword ranking in source tables alone:

| Facts held | Before | Now |
|---|---|---|
| Questions that need one KB (56 questions, 191 facts) | 49% | **70%** (+21, 95% interval +9 to +35) |
| Questions that need several KBs (40 questions, 428 facts) | 49% | **65%** (+16, +10 to +23) |
| Every fact held, all 96 questions | 38% | **55%** (+18, +10 to +26) |

One third of the facts is still missing. The judge was `qwen3.8:27b` again.

## A larger model checks facts against the whole passage (2026-12-30)

Every fact is checked a second time before it goes into the graph. Until now that check saw only the quoted sentence. With `qwen3.8:27b` it held back more facts than it let through. Two blind judges (Claude) read 518 facts of 24 pages, kept and held ones mixed:

| | Facts | Right |
|---|---|---|
| Let through | 183 | 98% |
| Held back as "unclear" | 223 | **63 to 66%** |
| Held back because a name stands outside the quote | 53 | **92%** |

So most of the held facts were right: rules ("X must have Y"), rows of tables, items below a heading. **The check now reads the whole passage.** The new question was chosen on 12 of the pages and then tried once on the other 12:

| The 12 pages not used for the choice, 252 facts | Let through | Right | Wrong |
|---|---|---|---|
| Check with the quote only | 86 | 85 | 1 |
| **Check with the whole passage** | 162 | **151 to 154** | 8 to 11 |

- **80% more right facts, and 93 to 95% are right instead of 99%.** If a wrong fact is worse for you than a missing one, set `KG_FABRIC_CLAIM_CHECK=quote`.
- **Fewer calls:** one question for up to 15 facts, before two or more.
- **A fact the wrong way round is turned.** When the check says that the page states a fact the other way round, the turned fact is checked once more and kept only if it passes. On all 24 pages that brought back 16 of 29 such facts. Both judges had called each of the 16 reversed, and no right fact was turned. This was added after the test above and has not been tried on other pages yet.
- What the text must show has not changed: the quote must stand in the passage word for word, and both names must stand in the passage.
- Small models keep the old check. It was made for them and not measured again. A hosted model gets the new one, which was not measured with a hosted model.

## Claim checking with real models

`examples/score_claim_checker.py`, five claims per request. "False accepted" should be at most 2%, "true kept" at least 85%.

| Model | Claims | False accepted, before | False accepted, now | True kept, before | True kept, now |
|---|---|---|---|---|---|
| qwen3:8b | development (215) | 26 of 172 (15%) | **1 of 172 (0.6%)** | 43 of 43 | 43 of 43 |
| qwen3:8b | held out (150) | 14 of 120 (12%) | **1 of 120 (0.8%)** | 28 of 30 | 24 of 30 (80%, **miss**) |
| qwen2.5:7b | held out | 20 of 120 (17%) | 3 of 120 (2.5%, **miss**) | 30 of 30 | 17 of 30 (57%, **miss**) |
| qwen2.5:14b | held out | 12 of 120 (10%) | 1 of 120 (0.8%) | 30 of 30 | 15 of 30 (50%, **miss**) |

The check now prefers to hold a true fact rather than let a false one in. Held facts are not lost: `GET /v1/graph/held-facts` lists them for review. Of these three models only qwen3:8b is worth using for this. The held-out claims were written by the same author as the checker, on short sentences.

## A whole build with a real model

Tier XS (200 pages, seed 23) with qwen3:8b on an RTX 3080, graph in memory. 131 LLM calls, 251 seconds.

| Check | Target | Result |
|---|---|---|
| Useful pages picked | at least 80% | 8 of 8 |
| Planted conflicts found | at least 80% | 4 of 4 |
| Conflicts reported that are real | at least 80% | 5 of 5 |
| False facts in the graph | at most 2% | 0 of 4 |
| Restricted text shown to the wrong caller | 0 | 0 |
| OKF validator errors | 0 | 0 in 40 files |
| LLM calls after 2 pages changed | at most 4 | 6 (**miss**) |

The counts are small. They show that the parts work with a real model, not how accurate it is.

## From a source to an answer, with real parts

A simulated Confluence site with four pages, and real PostgreSQL, Neo4j and qwen3:8b. The build ran in a separate worker process. `examples/live_source_to_context.py`, 2026-12-23.

| Check | Result |
|---|---|
| Questions whose answer was in the context | 4 of 4 |
| Said "not enough here" when that was right | 2 of 2 |
| A restricted page, and the concept made from it, stay hidden from others | Pass |
| After an edit: the new value is served and the old one is gone | Pass |
| After a page was locked or removed: it is gone for those who may not see it | Pass |

Six questions on four made-up pages show that the parts fit together, not how good the answers are.

The first run failed and found a serious defect: no document loaded through this service could become a concept. The second run passed. It also showed that `get_context` asked a model to plan counting questions, which it no longer does.

## Answer quality (generated questions)

The questions were made from the planted facts, and qwen3:8b wrote and marked the answers. Commit `77cde5d`.

| Way of finding evidence | XS (18 questions) | S (91 questions) | Mean evidence, S | Median retrieval, S |
|---|---|---|---|---|
| Hybrid search | 18 | 88 | 629 characters | 51 ms |
| Graph, no concepts | 16 | 86 | 653 characters | 65 ms |
| **Concept first** | 18 | 90 | 246 characters | 312 ms |
| Concept first, random pages | 18 | 90 | 204 characters | 102 ms |

- **No proven gain over hybrid search.** On S, concept first won 3 questions and lost 1: +2.2 points, 95% interval −2.2 to +6.6.
- **No proven gain from choosing pages by score.** Random pages scored the same as selected pages.
- **Less text, more time.** Concept first used about 60% less evidence text than hybrid search and took about six times as long to retrieve it.
- The S index was built with the stand-in LLM. Only the answers and marks came from a real model.
- The one answer marked wrong for concept first (voided card exposure) gives both teams' rules. It looks right, but the mark stands.

## Facts from real pages (2026-12-25)

30 passages of company pages with a key of 314 facts and 95 traps (planned, possible or denied statements), all with qwen3:8b. A key fact counts as found when both ends match, whatever the relation is.

| | Before | Now |
|---|---|---|
| Passages that failed | 16 of 30 | 0 of 30 |
| Facts in the graph | 11 | 239 |
| Key facts found | 6 | 75 (75 to 86 in the runs of the last day) |
| Traps in the graph | 1 | 5 (3 to 6) |
| Calls per passage | 1.6 | 12.3 |
| Tokens per passage, in / out | 2,280 / 640 | 9,030 / 1,070 |

- **Precision, read by hand:** of 60 random facts 38 are right, 15 join the right things with a wrong relation or direction, and 7 are wrong. That is 63%, with a margin of about 12 points.
- **What failed before:** the prompt held 36 classes and 36 relations with example sentences, which the model quoted as evidence, and long JSON answers were cut. A cut answer lost the whole passage.
- **Plain lines or JSON:** with the same rules qwen3:8b wrote 86 of 163 key facts as plain lines and 74 as JSON, with 6,500 instead of 15,600 tokens.
- **Claims in one question about direction:** in pairs the check accepted 1 of 322 false claims and kept 92 of 103 true ones. In groups of 8 it accepted 8 and kept 85. The version before accepted 4 and kept 90.
- **Tried and left out:** a second question that looks for a better relation (+11 key facts, +3 traps, twice the calls), a second reading for missed facts, smaller pieces of text, and GLiNER2 as the finder of relations (29 to 57 of 314 key facts).
- **Older sentence test:** 45 of 62 stated facts found and 1 of 120 false. The version before found 50 with 1 false on the same day.
- A large model checks all facts of a passage in one question, up to 15 at a time. That makes 2 calls, and one more for the names (next point). [Measured with `qwen3.8:27b`](#a-larger-model-checks-facts-against-the-whole-passage-2026-12-30), not with a hosted model.
- **Names in a step of their own (2026-12-26):** things that a passage only mentions are listed in one more question, because names link pages to the graph. The facts stay the same: 157 of 211 right, 155 of 211 without the step (one blind judge, a language model). When the classes from this step were used for the facts, 148 of 218 were right, so they are not used there. In an ontology whose relations join given classes, the reader does see the names first: on 28 public development texts that raised the F1 of relations from 0.09 to 0.24 and from 0.20 to 0.23.
- **The same code gives other facts on another day.** With temperature 0, the same passages gave 181 facts (82% right) at night and 211 (73% right) the next morning, after Ollama had loaded the model anew. Runs in between two loads were nearly the same. Compare only runs of one session, and do not read much into a few points.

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
python examples/scale/generate_long_pages.py --dsn postgresql://.../sc_pages --tenant big --pages 200000
python examples/competitors/real_pages.py --passages PASSAGES.jsonl --key KEY.jsonl --ontology ONTOLOGY.json --out facts.jsonl
```

Use a database server made for the test. The scripts create and drop databases.
