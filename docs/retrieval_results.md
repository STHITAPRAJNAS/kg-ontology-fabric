# Retrieval Results

Measured on 2026-12-23 on one workstation (RTX 3080, PostgreSQL 16 with pgvector and Neo4j 5 in Docker). No LLM was used in any of these tests, so they show what the service **finds**, not how good an answer an agent writes from it.

## Documents

**Data:** [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench), an invented company with documents of nine kinds: Confluence, Slack, Gmail, Jira, GitHub and others. 470 of its 500 questions name the documents that hold the answer. The documents are generated, not real company data.

**Measure:** recall@5 is the share of those documents behind the first five passages. The controls get the same passages and the same vectors (`bge-small-en-v1.5`), without permissions.

Right documents in the first 5 passages, passages of 2,000 characters:

| | 5,722 documents | 50,722 documents | All 511,958 documents |
|---|---|---|---|
| **This service, search** | **86.3%** ¹ | **76.7%** | 59.8% |
| This service, `get_context` | 86.4% ¹ | 76.7% | 60.1% |
| Plain BM25 (`bm25s`) | 84.5% | 75.3% | **61.1%** |
| LlamaIndex 0.14 on PostgreSQL, vector and text search merged | 79.0% | 67.8% | 49.9% |

¹ Before the filter fix below, which brought 0.8 points on the larger set.

- Each set holds all the right documents, and others picked at random. The larger set contains the smaller one.
- **On all documents, plain BM25 is slightly ahead** (61.1% and 59.8%). This service does better on 47 questions and worse on 41. Within the first ten documents BM25 finds 68.8% and this service 67.8%.
- The first run on all documents found only 55.9%. The keyword search scored 12,000 of 1.87 million passages, and the right ones were often not among them. The limit now grows with the tenant, up to 60,000; 120,000 found no more. The price is time: half of the searches on all documents take less than 1.9 seconds, against 0.4 with the old limit, and of the `get_context` calls 2.8. `KG_FABRIC_KEYWORD_CANDIDATES` sets it.
- Loading all documents, 1,866,092 passages, took 87 minutes with the vectors made on the graphics card, and 16 GB. One empty document was skipped.
- **At 50,000 documents this service is about level with plain BM25** (76.7% and 75.3%). BM25 finds more within the first ten documents (83.4% and 82.5%). What this service adds is permissions, citations, definitions and tables, not a better ranking of text.
- At the start of the day search found 79.5% on the smaller set (passages of 650 characters), and `get_context` found 11%. Its check for "enough evidence" had been set on generated questions that reuse the page's words, and refused 87% of the questions here.
- With 6,000 tokens, `get_context` holds 90% of the right documents of the smaller set. It was 93% before it read the best documents in full (below).
- Half of the searches took less than 0.35 and 0.49 seconds, and of the `get_context` calls 0.65 and 1.0, while the workstation was loading another data set. BM25 in memory takes 2 milliseconds.

### Fifty questions written by reading

The benchmark's questions were used for tuning, so 50 new ones were written: 36 by reading 36 random documents that its own questions do not use, 6 about tables, 8 without an answer. Claude wrote them and stored them in git before searching for any of them ([the questions](../examples/enterprise_bench/questions_by_reading.jsonl)). Here the words of the answer have to be in the pack, not only the right document.

| 36 questions about documents, among 50,722 | Right document in the first 5 passages | Answer in a pack of 2,000 tokens | Answer in a pack of 6,000 tokens |
|---|---|---|---|
| At first | 22 | 14 | 18 |
| **Now** | 22 | **16** | **24** |
| Plain BM25 | 21 | | |
| LlamaIndex | 13 | | |

They showed three mistakes, all corrected:

- **The right document, but the wrong part of it.** `get_context` now reads the best one or two documents in full. How many was chosen on the benchmark's own questions: there a pack of 6,000 tokens held 28% of the facts of the answers before and 61% after. The price is about three points fewer right documents in a full pack.
- **Filters could empty the vector search.** The index returned the 40 nearest passages of everybody, and permissions, domain and knowledge base applied after that. In a test, a user who may read 30 of 3,000 passages got none.
- **Table names were one word for the search**, so "genre" did not find `lake.Chinook.Genre`.

As the 50 questions pointed to these mistakes, the "now" row is no longer an independent test. And **none of the 8 questions without an answer was refused.**

### What made the difference

Chosen on one half of the questions, checked on the other half.

| Change | Checked half |
|---|---|
| Vectors and keywords counted about the same | 78.5% |
| Keywords count three times as much | 81.0% |
| And a second passage of one document counts less | 87.2% |

The weight was raised to six after the test with 50,000 documents. There it brought about two points, and on the smaller set one or two. The questions used for that choice are among those in the first table, so expect slightly less on new ones.

Finding the candidates took two attempts. Looking up only the rarest words was fast and lost four points at 50,000 documents. Rare words alone plus the next ones in pairs lose nothing and take a sixth of the time of scoring everything.

- **A small vector model alone is weak here:** 68%. A stronger model may deserve more weight: `KG_FABRIC_KEYWORD_WEIGHT`.
- **Passages of 2,000 characters find as much as 650** (87.3% and 87.2%), with 23,909 passages instead of 63,364.
- **A reranking model adds about two to three points** on the checked half (`bge-reranker-base` 89.9%, `ms-marco-MiniLM` merged with the first order 90.0%). It is optional.

### What does not work

- **Telling whether the answer is there.** No score that we tried separates questions with an answer from questions without one. The check now refuses 5% of the questions that have an answer, and only 25% of those that have none. So `answerable: true` means "these passages are about the question". The agent has to check that they hold the answer.
- **Questions that need every document on a topic** ("completeness"): 56%, and 42% with 50,000 documents.
- **Questions in quite different words** ("semantic"): 75%, and 56% with 50,000 documents.
- **Routing a question to the nearest clusters first.** Vector search over everything found 71%. Over the nearest 2% of clusters it found 54%, over 10% it found 67%. Clusters are good for topics, not for leaving documents out.

## Tables

**Data:** the schemas of 19 public databases (BIRD mini-dev, Spider dev, Chinook) with 113 tables, read through the real Databricks and Snowflake crawlers from simulated servers, and SQLite. 502 questions that were not used as query history. A table is right if the reference SQL uses it.

| First 5 results | Right tables | All tables of a question that needs several, with the join |
|---|---|---|
| Search over table descriptions | 83.2% | 2.9% |
| And the generated ontology | 84.8% | 31.4% |
| **And the graph** | **98.1%** | **91.0%** |
| And joins learned from past queries | 97.7% | 91.7% |

Before names were written out in plain words, the four rows were 78.5%, 85.4%, 98.0% and 97.4%.

Here the graph earns its place: it knows which tables join. Learning from past queries added nothing, because these databases declare their keys.

## Documents and tables in one tenant

28 knowledge bases: the nine above (5,722 documents) and one per database. Nobody says whether a question is about a document or a table.

| `get_context`, 6,000 tokens | Right documents | Right tables |
|---|---|---|
| Documents only | 92.8% | |
| With tables, before | 93.0% | 59.5% |
| With a search of their own for tables | 94.0% ¹ | 85.3% ¹ |
| **And the corrections above** | **89.8%** ¹ | **92.6%** ¹ |

¹ Every fourth question: 118 about documents, 252 about tables. On the same questions, tables were at 59.2% before. The third row was measured with keyword weight 3.

With all 470 and 1,008 questions the last row is 89.7% and 92.5%.

Tables were lost because a catalog page holds only names and never comes first among thousands of documents. They now have a search of their own, and the pack shows their columns and joins.

## Pointers of OKF concepts in the ranking

Measured over MCP (`get_context`) with 5,722 documents and 470 questions. A local 8B model (`qwen3:8b`) wrote 367 concepts. `KG_FABRIC_CONCEPT_WEIGHT` lets the pages behind matching concepts join the rank fusion. It was chosen on one half of the questions and checked on the other half.

| Weight | Half for choosing: right documents in the first five | Questions better / worse | Checked half | Questions better / worse |
|---|---|---|---|---|
| 0 (off) | 87.2% | | 86.3% | |
| **0.3** | **87.8%** | 2 / 4 | **86.8%** | 3 / 2 |
| 1 | 87.1% | 4 / 6 | | |
| 2 | 82.8% | 6 / 20 | | |

**No clear gain, so it stays off.** At 0.3 five questions got better and six got worse. At 2 it does harm: a concept that is only near the topic pushes the right page out.

- **There was little to gain.** A concept pointed to a right page in 89 of the 470 questions, and only 30 of those were not already complete. In these 89 questions, 0.3 brought about four points on each half.
- **Expect less in a real company.** This set favours concepts: 214 of its 260 Confluence pages answer one of the questions, and policy-like pages are the ones the LLM reads first. Earlier questions had no influence on the choice of pages.
- **120 of the 573 pages gave no concept**, because the model's answer was cut off. That is fixed, but not yet measured again.
- Concepts still explain terms and carry owners, sources and conflicts. This table is only about finding documents.

## Not measured

- **Whether the graph helps on documents.** On 235 unseen questions it found 1.6 points more of the right documents, which may be chance (see [Benchmarks](./benchmarks.md#where-the-graph-helps)). A [published study](https://arxiv.org/abs/2607.26497) on the same benchmark found graph methods below BM25 at every size where it could compare them.
- Real Confluence or SharePoint sites, questions from real users, and answers written by a model.

## Run it yourself

```bash
python examples/enterprise_bench/load.py  --bench <EnterpriseRAG-Bench> --docs 5000 --index-last
python examples/enterprise_bench/score.py --bench <EnterpriseRAG-Bench> --ways hybrid,context,bm25,llamaindex
python examples/enterprise_bench/mixed.py --bench <EnterpriseRAG-Bench> --sql-data <folder>
```
