# Retrieval Results

Measured on 2026-12-23 on one workstation (RTX 3080, PostgreSQL 16 with pgvector and Neo4j 5 in Docker). No LLM was used in any of these tests, so they show what the service **finds**, not how good an answer an agent writes from it.

## Documents

**Data:** [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench), an invented company with documents of nine kinds: Confluence, Slack, Gmail, Jira, GitHub and others. 470 of its 500 questions name the documents that hold the answer. The documents are generated, not real company data.

**Measure:** recall@5 is the share of those documents behind the first five passages. The controls get the same passages and the same vectors (`bge-small-en-v1.5`), without permissions.

5,722 documents (all right ones, and 5,000 others picked at random):

| | Right documents in the first 5 passages |
|---|---|
| This service, search, at the start of the day | 79.5% |
| **This service, search, now** | **86.0%** |
| Plain BM25 (`bm25s`) | 82.6% |
| LlamaIndex 0.14 on PostgreSQL, vector and text search merged | 77.4% |

`get_context`, the call for agents, put **93%** of the right documents into a pack of 6,000 tokens. At the start of the day it was 11% in the first five passages: its check for "enough evidence" had been set on generated questions that reuse the page's words, and refused 87% of the questions here.

Larger sets: see the end.

### What made the difference

Chosen on one half of the questions, checked on the other half.

| Change | Checked half |
|---|---|
| Vectors and keywords counted about the same | 78.5% |
| Keywords count three times as much | 81.0% |
| And a second passage of one document counts less | 87.2% |

- **A small vector model alone is weak here:** 68%. A stronger model may deserve more weight: `KG_FABRIC_KEYWORD_WEIGHT`.
- **Passages of 2,000 characters find as much as 650** (87.3% and 87.2%), with 23,909 passages instead of 63,364.
- **A reranking model adds about two to three points** on the checked half (`bge-reranker-base` 89.9%, `ms-marco-MiniLM` merged with the first order 90.0%). It is optional.

### What does not work

- **Telling whether the answer is there.** No score that we tried separates questions with an answer from questions without one. The check now refuses 5% of the questions that have an answer, and only 25% of those that have none. So `answerable: true` means "these passages are about the question". The agent has to check that they hold the answer.
- **Questions that need every document on a topic** ("completeness"): 52%.
- **Questions in quite different words** ("semantic"): 72%, and 60% through `get_context` in the first five passages.
- **Routing a question to the nearest clusters first.** Vector search over everything found 71%. Over the nearest 2% of clusters it found 54%, over 10% it found 67%. Clusters are good for topics, not for leaving documents out.

## Tables

**Data:** the schemas of 19 public databases (BIRD mini-dev, Spider dev, Chinook) with 113 tables, read through the real Databricks and Snowflake crawlers from simulated servers, and SQLite. 502 questions that were not used as query history. A table is right if the reference SQL uses it.

| First 5 results | Right tables | All tables of a question that needs several, with the join |
|---|---|---|
| Search over table descriptions | 78.9% | 3.5% |
| And the generated ontology | 85.7% | 38.8% |
| **And the graph** | **98.1%** | **91.7%** |
| And joins learned from past queries | 97.5% | 92.3% |

Here the graph earns its place: it knows which tables join. Learning from past queries added nothing, because these databases declare their keys.

## Documents and tables in one tenant

28 knowledge bases: the nine above and one per database. Nobody says whether a question is about a document or a table.

| `get_context`, 6,000 tokens | Right documents | Right tables |
|---|---|---|
| Documents only | 92.8% | |
| With tables, before | 93.0% | 59.5% |
| **With tables, now** | **94.0%** ¹ | **85.3%** ¹ |

¹ Every fourth question: 118 about documents, 252 about tables. On the same questions, tables were at 59.2% before.

Tables were lost because a catalog page holds only names and never comes first among thousands of documents. They now have a search of their own, and the pack shows their columns and joins.

## Not measured

- **Whether the graph and the concepts help on documents.** That needs an LLM to read them, and it has not been run on this data. A [published study](https://arxiv.org/abs/2607.26497) on the same benchmark found graph methods below BM25 at every size where it could compare them. Read a claim of a gain with that in mind.
- Real Confluence or SharePoint sites, real users' questions, and answers written by a model.

## Run it yourself

```bash
python examples/enterprise_bench/load.py  --bench <EnterpriseRAG-Bench> --docs 5000 --index-last
python examples/enterprise_bench/score.py --bench <EnterpriseRAG-Bench> --ways hybrid,context,bm25,llamaindex
python examples/enterprise_bench/mixed.py --bench <EnterpriseRAG-Bench> --sql-data <folder>
```

## Larger sets

PLACEHOLDER
