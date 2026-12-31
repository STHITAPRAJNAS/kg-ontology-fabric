# Benchmarks: How We Tested, and Against Whom

Last changed on 2026-12-30. This page gives the results, how each test was made fair, and what is not proven. Details are in [Comparison With Other Tools](./competitor_results.md), [Retrieval Results](./retrieval_results.md) and [Scale Results](./scale_results.md).

## Results at a glance

| Test | Public data | Compared with | Result |
|---|---|---|---|
| **Facts from company pages, larger model, third test** (qwen3.8:27b, 60 pages not read before) | EnterpriseRAG-Bench | ontology-anything | **Win.** 1,003 to 1,004 true facts against 906 to 908, and 32 to 33 wrong against 628 to 630. It is the third test with this model, after one lost and one level |
| **Facts from company pages, small model** (qwen3:8b) | EnterpriseRAG-Bench, 30 unseen passages | ontology-anything | **Win.** 180 to 188 true facts against 26 to 29, and fewer than half as many wrong ones |
| The same, slower thinking mode for the other tool | The same | ontology-anything | **Win.** 185 true facts against 57 to 60 |
| The first test with the larger model (qwen3.8:27b) | EnterpriseRAG-Bench, the 30 passages of the small model | ontology-anything | **Not won.** 94% of this project's facts are right against 57 to 59%, but ontology-anything finds a third more true ones: 381 to 393 against 287 |
| The second one, after a change, on 30 pages not read before | EnterpriseRAG-Bench | ontology-anything | **Level on true facts, far ahead on wrong ones.** 444 to 457 true against 437 to 450, and 33 to 46 wrong against 332 to 345. One of two judges sees it 6 true facts behind, so by our rule it is not a win |
| **Finding documents** | EnterpriseRAG-Bench, 470 questions, up to 511,958 documents | LlamaIndex | **Win at all three sizes**, by 7 to 10 points |
| | | Plain BM25 | **Level.** Ahead by about 1 to 2 points at 5,722 and 50,722 documents, behind by 1 with all of them |
| **Finding documents in 70 outside tables**, without storing their text | EnterpriseRAG-Bench, 233 unused questions | Our own version of the day before | **Better:** 71% instead of 52% of the right documents in the first five. [Details](./scale_results.md#many-knowledge-bases-which-ones-to-search-and-how-2026-12-29). Not compared with another tool |
| Names and facts from encyclopedia and news texts, **first run** | Re-DocRED, CrossRE, RED-FM, 160 texts | ontology-anything | **Loss on names.** Facts: one set won, one not decided, one without a right fact from either |
| **The same after a fix**, on texts not used before | Re-DocRED, CrossRE, 110 texts | ontology-anything | **Win on names in both sets, and on facts in CrossRE.** Facts in Re-DocRED: ahead, not decided |
| Facts from short sentences | Our own 60 to 120 sentences | ontology-anything | **Mixed.** It finds more true facts, this project lets fewer false ones through |
| AWS Context, Context Ontology Accelerator, NVIDIA Auto Ontology | None | | **Not tested side by side.** No claim is made |

**What you can say:** *"With the same local 8B model, this project found six to seven times as many true facts in unseen company pages as ontology-anything, and three times as many as its slower thinking mode. It also finds more of the right names in Re-DocRED and CrossRE than ontology-anything, and more of the right documents than LlamaIndex on EnterpriseRAG-Bench."* Name the model and the data with it. **With a larger model (`qwen3.8:27b`), say:** *"On 60 new company pages, 97% of this project's facts were right, against 59% of those from ontology-anything, and it found about 10% more true facts."* The first half is certain. The 10% can be chance: with other pages it could be anything from slightly fewer to a quarter more.

**What you cannot say:** that it finds more facts than ontology-anything with every model, that it beats AWS Context or NVIDIA, that it beats BM25 at finding text, or that these numbers hold for Claude on Bedrock or for your own pages. None of that was shown.

## The data

All sets are public, so anyone can repeat the tests.

| Data | What it is | Used for |
|---|---|---|
| [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) (MIT) | 511,958 documents of an **invented** company: Confluence, Slack, Gmail, Jira, GitHub and others, with 500 questions | Facts from company pages, finding documents |
| [Re-DocRED](https://github.com/tonytan48/Re-DocRED), [CrossRE](https://github.com/mainlp/CrossRE), RED-FM | Encyclopedia and news texts in which people marked names and relations | Names and facts, with the data and scoring rules of ontology-anything itself |
| BIRD mini-dev, Spider, Chinook | 19 databases with 113 tables and reference SQL | Finding tables and joins |
| HotpotQA, MS MARCO | Questions that need two articles, among 2.1 million passages | Graph search against vector search |

## Facts from company pages, against ontology-anything

[ontology-anything](https://github.com/gogoymh/ontology-anything) is an open source tool that reads text into a graph, so it can be compared directly.

| 30 passages, qwen3:8b for both | This project | ontology-anything | ontology-anything, thinking |
|---|---|---|---|
| Facts given | 265 | 212 | 233 |
| True | **180 / 188** (**185 / 185**) | 26 / 29 | 60 / 57 |
| Wrong | **85 / 77** (**80 / 80**) | 186 / 183 | 173 / 176 |
| Facts of the answer key found, of 306 | **74** | 25 | 35 |
| Traps let through, of 91 | 4 | **1** | 3 |
| Time | **8 minutes** | 25 minutes | 50 minutes |

Two numbers are the counts of two judges. In brackets: the judges who compared this project with the thinking mode.

### The same test with a larger model: not a win (2026-12-30)

| 30 passages, `qwen3.8:27b` for both | This project | ontology-anything |
|---|---|---|
| Facts given | 306 | 671 |
| True, judge A / B | 287 / 287 | **393 / 381** |
| Wrong, judge A / B | **19 / 19** | 278 / 290 |
| Share of its facts that is right | **94%** | 57 to 59% |
| Facts of the answer key found, of 306 | 114 | **146** |
| Traps let through, of 91 | **1** | 20 |
| Time | 147 minutes | **67 minutes** |

The rule for a win was the same as before: at least as many true facts *and* fewer wrong ones. The second half holds by far, the first does not. **A larger model helps ontology-anything more.** This project keeps few wrong facts because it checks every fact again, and that check holds back many facts as "unclear" (358 here). On other pages, about two thirds of such facts were right. Details: [comparison](./competitor_results.md#the-same-passages-with-a-larger-model-2026-12-30).

### After a change, on new pages: level on true facts, far fewer wrong ones (2026-12-30)

Larger models now [check facts against the whole passage](./scale_results.md#a-larger-model-checks-facts-against-the-whole-passage-2026-12-30). That was worked out on other pages. Then both tools read 30 passages, each from another knowledge base, that were drawn at random and that nobody had read:

| 30 new passages, `qwen3.8:27b` for both | This project | ontology-anything |
|---|---|---|
| Facts given | 490 | 782 |
| True, judge A / B | 444 / **457** | **450** / 437 |
| Wrong, judge A / B | **46 / 33** | 332 / 345 |
| Share of its facts that is right | **91 to 93%** | 56 to 58% |
| Time | **50 minutes** | 77 minutes |

**By the rule this is not a win, but close:** it asks for at least as many true facts with *each* judge, and judge A counts 6 fewer. Drawn again at random by passage, the difference in true facts is anything from 115 fewer to 139 more. That this project gives far fewer wrong facts is certain (186 to 418 fewer). Details: [comparison](./competitor_results.md#new-pages-after-the-change-2026-12-30).

### Third test: 60 more new pages, a win (2026-12-30)

After the second test one more thing was added: a fact that the passage states the other way round is [turned and checked again](./scale_results.md#a-larger-model-checks-facts-against-the-whole-passage-2026-12-30). Twice as many new pages, so that a small difference can be seen, and the same rule:

| 60 new passages, `qwen3.8:27b` for both | This project | ontology-anything |
|---|---|---|
| Facts given | 1,036 | 1,536 |
| True, judge A / B | **1,004 / 1,003** | 906 / 908 |
| Wrong, judge A / B | **32 / 33** | 630 / 628 |
| Share of its facts that is right | **97%** | 59% |
| Time | 182 minutes | **172 minutes** |

**By the rule this is a win:** more true facts and fewer wrong ones, for each judge. How sure is that? Drawn again at random by passage, the difference in true facts is anything from 48 fewer to 245 more, so the lead in true facts is likely but not proven. That it gives far fewer wrong facts is certain (471 to 740 fewer). Details: [comparison](./competitor_results.md#sixty-more-new-pages-2026-12-30).

### How the test was made fair

1. **The rule came first.** A win needs at least as many true facts *and* fewer wrong ones, for each judge. It was written down before the run.
2. **Unseen passages.** 30 passages were used for tuning. The result comes from 30 others that nobody had tuned on.
3. **The code was frozen.** It was committed (`95669f5`) before the run, and nothing was changed after it.
4. **The same for both:** the model (`qwen3:8b` on Ollama), the 28 relations, the passages and the computer. The relations are this project's own core set, and almost all of them allow any kind of thing at both ends. A check that finds a wrong direction by the kinds at the ends, as ontology-anything has one, gets little to work with from such a set. Each tool used its own prompts, checks and default strategy.
5. **Blind judges.** All facts went into one shuffled list without the name of the tool. Two judges per comparison worked apart. In the first comparison they agreed on true or not true for 468 of 481 facts.
6. **Run twice.** The second run gave nearly the same facts.
7. **The other tool got its best chance.** Its slower thinking mode was tested too.

### Weak points of this test

- The judges were a hosted language model (Claude), not people. An expert should check a sample.
- Claude also helped to write this project. The blind list is there to prevent a bias, and all verdicts are published for you to check.
- This project was developed with this model on other pages of the same invented company. The other tool was not, and its authors use hosted models.
- The answer key was written by Claude too. The verdicts do not depend on it.
- 30 passages are few. Drawn again at random, the lead is 100 to 215 true facts (95%), so the direction is clear and the exact size is not.
- Three of ten facts from this project are still wrong, and it misses three of four facts in the key.

## Finding documents, against LlamaIndex and BM25

Share of the right documents behind the first five passages, 470 questions:

| | 5,722 documents | 50,722 documents | 511,958 documents |
|---|---|---|---|
| **This project** | **86.3%** | **76.7%** | 59.8% |
| LlamaIndex 0.14 on PostgreSQL, vector and text search merged | 79.0% | 67.8% | 49.9% |
| Plain BM25 (`bm25s`) | 84.5% | 75.3% | **61.1%** |

- **The same for all:** passages of 2,000 characters and the vectors of `bge-small-en-v1.5`. The controls ran without permissions, which is easier.
- **Not fully independent:** half of these questions were used to choose the weights of this project. LlamaIndex ran with its standard merge and was not tuned.
- On 36 new questions, written by reading other documents, this project had the right document in the first five 22 times, BM25 21 times and LlamaIndex 13 times.
- **For plain text search, BM25 is as good.** This project adds permissions, citations, definitions, owners and tables.

## Where the graph helps

These tests compare this project with itself, with and without the graph.

| Test | Without the graph | With the graph |
|---|---|---|
| All tables for a question that needs several, with the join (502 questions, 113 tables) | 31.4% | **91.0%** |
| Both articles for a HotpotQA question in the first five (60 questions, 2.1 million passages) | 6.7% | **31.7%** |

In the HotpotQA test the graph was built only from the articles that belong to the 60 questions, right and misleading ones. That helps the graph.

**For finding company documents, the gain is small and not proven.** These are the 5,722 documents and 470 questions of EnterpriseRAG-Bench, asked over MCP. The graph was built by `qwen3:8b` from the passages that a budget of LLM calls allowed (202 pages, 7,379 facts).

| 235 questions that no choice was made on | Without the graph | With the graph | Difference (95%) |
|---|---|---|---|
| Right documents in the first five | 85.4% | 87.0% | +1.6 points (-0.5 to +3.9) |
| Right documents in the whole answer | 88.1% | 89.7% | +1.6 points (-0.2 to +3.5) |
| Facts of the expected answer in it | 27.2% | 26.9% | -0.3 points (-1.5 to +0.8) |
| Usual time of an answer | 350 ms | 510 ms | |

- **The first try made search worse:** 78.5% instead of 86.5% on all 470 questions. Common words such as "model" or "customer" are names in a large graph, and a passage about each of them was placed before the best results. That is fixed, and a test keeps it so.
- **Between half and three quarters of the facts are right,** with this small model. Two judges found 52 and 53 of 100 random facts of this graph true. On 60 other passages, two other judges found 72% and 73% of 397 true. The two judges of a pair agree on 94 to 96 of 100 facts, but pairs differ from each other, so read these numbers as a range.
- **Not all kinds are equally good.** In the 60 passages, "member of" and "causes" were mostly right, and "carried out" was right in half of the cases, often because the text only plans the work.
- **A better model makes the facts better.** On the same 60 passages, `qwen3.8:27b` got 97% of its facts right, `qwen2.5:32b` 88% and `qwen3:8b` 69%. Size alone does not do it: `qwen3-coder:30b` got 70%. See [local models on the same passages](./scale_results.md#local-models-on-the-same-passages-2026-12-28). Claude Sonnet was not tested.
- **So for plain document search, build the graph for tables, definitions and links between things, not for a better hit rate.**

## Names and facts from public texts: a loss, a fix and a win

The data, labels and rules come from ontology-anything. F1 is from 0 to 1, higher is better.

| Second run, code `965c4fb`, 110 texts of `datasets/open`, split `test` | Names: this project | Names: ontology-anything | Facts: this project | Facts: ontology-anything |
|---|---|---|---|---|
| Re-DocRED, 60 texts | **0.675** | 0.607 | 0.184 | 0.126 (not decided) |
| CrossRE, 50 texts | **0.670** | 0.516 | **0.193** | 0.024 |
| Time, all texts | **25 minutes** | | | 107 minutes |


| First run, code `95669f5`, 160 texts of `datasets/open-holdout` | Names: this project | Names: ontology-anything | Facts: this project | Facts: ontology-anything |
|---|---|---|---|---|
| Re-DocRED, 60 texts | 0.430 | **0.585** | 0.064 | 0.110 (not decided) |
| CrossRE, 50 texts | 0.377 | **0.553** | **0.085** | 0.017 |
| RED-FM, other languages, 50 texts | 0.353 | 0.453 (not decided) | 0.000 | 0.000 |
| Time, all texts | **16 minutes** | | | 113 minutes |

"Not decided" means that the 95% interval of the difference includes zero.

**Why it lost.** This project kept a name only when it was part of a fact, and so missed most names. Names link pages to the graph, so this was a real gap and not only a matter of points. It now asks for the names in a step of their own.

**Read the second run with care.**

- The fix was made *because of* the first run. It was tuned on the development texts of the same public sets, committed, and then run once on the test texts, which this project had not read before. Nothing was changed after that.
- The texts in other languages were not run again. There the first run stands.
- Facts are still hard for both tools with this small model. In Re-DocRED half of the facts of this project match a label, and it finds one in nine. The other tool finds almost half of them, but 93 of 100 of its facts match no label.
- 20 of the 2,123 answers of this project were not found word by word in the text, and none of the other tool's.
- The two runs used different texts, so compare the tools within a run, not one run with the other.
- This project reads a long article in pieces of 650 characters, as it does with company pages. The other tool reads it whole. Facts that join distant paragraphs are therefore harder to find for this project. How much that costs was not measured.
- In both runs this project was tuned with this model, and the other tool was not.

## Check it yourself

The passages, the answer key, the answers of both tools, every verdict, the judge's instructions and the scores are in [`examples/competitors/results`](../examples/competitors/results/README.md).

```bash
# Facts from company pages. Needs Ollama with qwen3:8b, and a Docker image built from ontology-anything
cd examples/competitors
python real_pages.py --passages results/2026-12-26/company_pages/passages.jsonl --key results/2026-12-26/company_pages/answer_key.jsonl --out ours.jsonl
python oa_real_pages.py results/2026-12-26/company_pages/passages.jsonl theirs.jsonl --image IMAGE --schema results/2026-12-26/company_pages/relations.json
python blind_judge.py make results/2026-12-26/company_pages/passages.jsonl judged ours=ours.jsonl theirs=theirs.jsonl
# Give judged/to_judge.txt and results/judge_instructions.md to a judge, save the answer as judged/verdicts_a.txt
python blind_judge.py score judged

# Names and facts from public texts. OA is a clone of ontology-anything
python public_bench.py ours   --data OA/datasets/open --split dev --out runs/dev
python public_bench.py theirs --data OA/datasets/open --split dev --out runs/dev
python public_bench.py score  --data OA/datasets/open --split dev --out runs/dev
```

The commands for finding documents and tables are at the end of [Retrieval Results](./retrieval_results.md).

**Expect other numbers.** Even at temperature 0, the same code gave 181 facts one night (82% right) and 211 the next morning (73% right), after Ollama had loaded the model anew. Compare tools in one session, and do not read much into a few points.
