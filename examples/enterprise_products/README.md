# Against enterprise products

How does this project do next to a product that companies install for the same need? The first one is [Onyx](https://github.com/onyx-dot-app/onyx), an open-source enterprise search with a chat. Its makers also wrote EnterpriseRAG-Bench, the data used here, and lead its published table among the products that they tested.

**The plan and the rule of each test were written and committed before its first run.** Results are added below, whoever wins.

## Test 1: finding documents

| | |
|---|---|
| Documents | 5,722 of EnterpriseRAG-Bench: all 722 that answer a question and 5,000 others at random. Both systems get the same text and title of each |
| Questions | The 470 that name their documents |
| Onyx | Standard mode in Docker, newest release, default settings, its own embedding model. Asked with `POST /api/search/raw` |
| This project | Production settings, embedding model `BAAI/bge-small-en-v1.5`. Asked with `POST /v1/search/chunks` |
| Machine | The same PC, one system at a time, no graphics card for the questions |
| Measure | Share of the right documents among the first 5, for each question, then the mean. Also for the first 1 and 10, and the time |

**Rule for a win:** ahead in the first 5, and the 95% interval of the difference (questions drawn again at random, 5,000 times) does not include 0. Otherwise it is level.

What could be unfair:

- This project was developed with this benchmark, on one half of its questions. Onyx was made by the authors of the benchmark. Neither is a stranger to the data.
- Onyx returns up to 10 sections, and several can come from one document. This project's answer is cut to 10 documents, which can only matter for the first 10, not for the first 5.
- Permissions are not part of this test: everything is public.

### Result of 2026-12-31: level, and Onyx is better at the first place

| Right documents | This project | Onyx 6.0.4 | Difference, 95% interval |
|---|---|---|---|
| **In the first 5** | 86.9% | 88.5% | -1.5 points, -4.2 to +1.0: **level** |
| At the first place | 63.5% | **68.9%** | -5.4 points, -8.9 to -2.0: **Onyx is better** |
| In the first 10 | 92.7% | 92.9% | -0.2 points, -2.0 to +1.6: level |
| Time of one question, half are faster than | 114 ms | 105 ms | |

- **No win by the rule.** Both find nearly the same documents. Onyx more often puts the right one first.
- **Onyx was asked without its language model.** In its chat, a model also rewrites the question and picks among the results, which should make it better. This project used no model for the questions either. The mode with a model is in the script (`--with-model`) and was not run.
- Onyx used the model `ibm-granite/granite-embedding-97m-multilingual-r2` that it installs. Loading the documents took it 41 minutes on this PC.
- Not compared: permissions, citations, definitions, tables, the graph.
- Files: [`onyx.jsonl`](results/2026-12-31/onyx.jsonl), [`this_project.jsonl`](results/2026-12-31/this_project.jsonl).

## Test 2: answers

Not planned in detail yet. The published numbers of EnterpriseRAG-Bench cannot be compared with ours: they come from a large hosted model for the answers and for the judging. A fair test needs the same local model for both.

## Test 3: Redis

Redis offers a "context engine" for agents, Redis Iris. This test covers one part of it, search, because that part is open source and runs anywhere. The others (Context Retriever, Agent Memory) are not measured here.

| | |
|---|---|
| Documents, questions | As in test 1: 5,722 and 470 |
| Passages and vectors | **The same 24,036 passages with the same vectors in both** (`BAAI/bge-small-en-v1.5`), so only the search differs |
| Redis | `redis:8` from Docker Hub, used through RedisVL and its `HybridQuery`: words and vectors, merged by Redis. Once with the defaults of the library, once with the best of 11 settings, chosen on every second question |
| This project | Production settings, on PostgreSQL. Its own settings were chosen earlier, with half of these questions |
| Quality | Share of the right documents among the first 5 passages, and among the first 10 documents |
| Speed | Time of one question at a time, and questions a second with 20 people who ask without a pause. Making the vector of the question is included for both |

Corrected after the first run, for speed only: the vectors of the questions were remembered, so that Redis, which went through the 470 questions 17 times, hardly ever had to make one. And this project ran with an administrator's login and without a caller, so that no permission was checked. Now vectors are made each time, and once more both are measured with ready vectors. This project asks as a person with groups, over a login under row-level security.

**Rule for a win in quality:** ahead of the tuned Redis in the first 5, and the 95% interval of the difference does not include 0. **Rule for a win in speed:** more questions a second. Redis is expected to win this one: it keeps everything in memory, and nothing there checks permissions, which this project does for every passage.

### Result of 2026-12-31: won in quality, lost in speed

| | This project | Redis, tuned | Redis, defaults |
|---|---|---|---|
| **Right documents in the first 5 passages** | **86.8%** | 81.6% | 79.9% |
| The same, only questions that Redis was not tuned on | **86.4%** | 80.1% | 77.0% |
| Right documents in the first 10 documents | **92.6%** | 88.3% | 88.8% |
| Time of one question, half are faster than | 170 ms | **41 ms** | 42 ms |
| Questions a second, 20 people | 16 | **34** | 34 |
| The same with ready vectors, so the search alone | 22 | **586** | 583 |

- **Quality: a win by the rule.** 5.2 points ahead of the tuned Redis in the first 5 (95%: 2.7 to 7.8). Both had the same passages and vectors, so this comes from how words and vectors are searched and merged.
- **Speed: a clear loss.** One question takes four times as long. Where making the vector is most of the work, Redis handles twice as many questions, and without that work 27 times as many.
- About two thirds of this project's time is the price of permissions: with an administrator's login, which skips row-level security, a question took 56 ms in the first run.
- Redis returned 19 different documents to a question and this project 37, out of 40 places each. RedisVL fetches its default number of neighbors; asking for more was not one of the 11 settings.
- Not compared: permissions, citations, definitions, tables, and the other parts of Redis Iris.
- **Faster since then.** This test showed that PostgreSQL did not use the vector index under row-level security. After the fix, on the same day: 61 ms for one question instead of 170, 21.8 questions a second instead of 16, and 70.9 with ready vectors instead of 22. The quality is the same. Redis is still faster: 42 ms, 34.9 and 605.6 ([file](results/2026-12-31/redis_after_the_index_fix.json)).
- Redis 8.12.2, RedisVL 0.35.0, six cores, no graphics card. Files: [`results/2026-12-31`](results/2026-12-31).

## Run it

`find_documents.py` and `redis_search.py` hold the commands.
