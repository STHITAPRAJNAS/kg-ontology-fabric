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

**Rule for a win in quality:** ahead of the tuned Redis in the first 5, and the 95% interval of the difference does not include 0. **Rule for a win in speed:** more questions a second. Redis is expected to win this one: it keeps everything in memory, and nothing there checks permissions, which this project does for every passage.

## Run it

`find_documents.py` and `redis_search.py` hold the commands.
