# Retrieval Results

Measured on 2026-12-23 on one workstation (RTX 3080, PostgreSQL 16 with pgvector and Neo4j 5 in Docker). No LLM was used in any of these tests, so they show what the service **finds**, not how good an answer an agent writes from it.

## Documents

**Data:** [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench), an invented company with documents of nine kinds: Confluence, Slack, Gmail, Jira, GitHub and others. 470 of its 500 questions name the documents that hold the answer. The documents are generated, not real company data.

**Measure:** recall@5 is the share of those documents behind the first five passages. The controls get the same passages and the same vectors (`bge-small-en-v1.5`), without permissions.

Right documents in the first 5 passages, passages of 2,000 characters:

| | 5,722 documents | 50,722 documents |
|---|---|---|
| **This service, search** | **86.3%** | **75.9%** |
| This service, `get_context` | 86.4% | 75.9% |
| Plain BM25 (`bm25s`) | 84.5% | 75.3% |
| LlamaIndex 0.14 on PostgreSQL, vector and text search merged | 79.0% | 67.8% |

- Each set holds all the right documents, and others picked at random. The larger set contains the smaller one.
- **At 50,000 documents this service is level with plain BM25, not better.** It does better on 43 questions and worse on 27. BM25 also finds more within the first ten documents (83.4% and 82.0%). What this service adds is permissions, citations, definitions and tables, not a better ranking of text.
- At the start of the day search found 79.5% on the smaller set (passages of 650 characters), and `get_context` found 11%. Its check for "enough evidence" had been set on generated questions that reuse the page's words, and refused 87% of the questions here.
- With 6,000 tokens, `get_context` holds 93% of the right documents of the smaller set.
- Half of the searches took less than 0.35 and 0.45 seconds, and of the `get_context` calls 0.65 and 0.67, while the workstation was loading another data set. BM25 in memory takes 2 milliseconds.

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
| Search over table descriptions | 78.5% | 3.2% |
| And the generated ontology | 85.4% | 39.4% |
| **And the graph** | **98.0%** | **91.3%** |
| And joins learned from past queries | 97.4% | 92.0% |

Here the graph earns its place: it knows which tables join. Learning from past queries added nothing, because these databases declare their keys.

## Documents and tables in one tenant

28 knowledge bases: the nine above and one per database. Nobody says whether a question is about a document or a table.

| `get_context`, 6,000 tokens | Right documents | Right tables |
|---|---|---|
| Documents only | 92.8% | |
| With tables, before | 93.0% | 59.5% |
| **With tables, now** | **94.0%** ¹ | **85.3%** ¹ |

¹ Every fourth question: 118 about documents, 252 about tables. On the same questions, tables were at 59.2% before. Measured with keyword weight 3.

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

All 511,958 documents have not been scored yet.
