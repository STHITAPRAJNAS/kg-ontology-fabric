# Against enterprise products

How does this project do next to a product that companies install for the same need? The first one is [Onyx](https://github.com/onyx-dot-app/onyx), an open-source enterprise search with a chat. Its makers also wrote EnterpriseRAG-Bench, the data used here, and lead its published table among the products that they tested.

**This page was written and committed before the first run.** Results are added below, whoever wins.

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

## Run it

`find_documents.py` holds the commands.
