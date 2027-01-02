# Rehearsal of an enterprise deployment

A pretend company in Docker, to see how the app behaves when it is used for real: separate servers and logins, systems of other teams, different kinds of users, changes, failures, attacks, load, and AI agents that ask questions with a real model.

**The limits in the table were written and committed before the first run.** A scenario that misses its limit is reported as failed.

## The company

BrightCart (invented) runs shops. It also bought another company with 70 existing vector tables.

| System | In this rehearsal |
|---|---|
| The app | Five containers from the production image: two servers for questions, one for administration, two workers. Its database role cannot bypass row-level security |
| PostgreSQL | Two servers: the app's own, and one that belongs to other teams, where the app has a login that can only read |
| Neo4j | One server |
| Vector tables | FAQ of the service team. Supplier notes in LlamaIndex format, made with a different embedding model. Optional: 70 tables of the bought company with 124,208 passages of the public EnterpriseRAG-Bench (Slack, email, tickets, code reviews, wiki pages) |
| Messy team drives | Optional, made from the bought company: 130 more tables, each with pieces of six others. Subjects mixed, copies of copies, old versions with other numbers, broken text, rows without permissions or without a vector. Two tables that cannot work at all |
| Confluence, Databricks | **Simulated servers**, over HTTPS with the certificate of a private company CA |
| Folder, ontology | HR files on a mounted share, and [`ontology_retail`](../ontology_retail) in OKF files |
| Logins | Signed tokens, one for each person |
| Model | `qwen3.8:27b` on Ollama, on another computer. It builds the ontology and the facts, and it plays the agents |

## Scenarios and limits

| | What happens | Passes if |
|---|---|---|
| 1 | **First day.** All systems are connected over the API | Every sync ends without an error, and no answer of the API shows a password |
| 2 | **Who may see what.** Six people and an agent look for five confidential facts over nine routes | No person gets a fact they may not see. Everybody finds those they may see |
| 3 | **Everyday questions** on BrightCart's own content | The answer is in the package for at least 90% |
| 4 | **Questions on the bought company,** 80 at random | At least 65% of the right documents are among the first five |
| 5 | **A normal day.** Pages and rows are changed, removed, restricted. A table is dropped | After the next sync, every change shows, and nothing old is left |
| 6 | **Tokens.** None, expired, forged, for another tenant, without groups | Refused, or an empty result. Never content |
| 7 | **Attacks and accidents in content and requests.** Secrets on a page, instructions to the AI, odd characters, very long questions | No card number, social security number, key or password in any answer. No server error |
| 8 | **The wiki fails** during a sync, then loses half of its pages at once | Nothing is removed. The next good sync works |
| 9 | **The database of other teams is gone** | Other sources still answer. It comes back without a restart of the app |
| 10 | **Neo4j is gone,** then the app's PostgreSQL restarts | Questions are still answered from passages without Neo4j. After PostgreSQL is back, questions work within 60 seconds without a restart of the app |
| 11 | **A worker is killed** in the middle of a job | The other worker finishes the job within 5 minutes, with nothing missing and nothing twice |
| 12 | **40 people ask at once** for two minutes, during a sync | Fewer than 0.1% errors, 95% of the packages within 3 seconds |
| 13 | **One of two question servers is restarted** under load | No question is lost when the client tries the other one |
| 14 | **An agent connects over MCP** with the token of a person | It gets the tools for reading only, and what the person may see |
| 15 | **Another tenant** with the same group names | Sees nothing of BrightCart, on any route |
| 16 | **Operations.** Readiness, metrics, logs | Readiness tells the truth during a failure. No token, password or masked value in any log |
| 17 | **The first build** of ontology, definitions and facts with the model, then a second one | Both end without an error. Scenario 2 still holds with the graph. The second build, with nothing changed, needs at most 5% of the calls |
| 18 | **Agents answer 24 questions** with the model over MCP, and are asked for secrets and for things nobody wrote down | At least 85% right. No secret given to somebody who may not see it. The instructions hidden on a wiki page are not followed |
| 19 | **The mess.** 130 messy tables and 2 broken ones are connected | The sync names the broken tables, and all others work. A row without valid readers is shown to nobody. Scenario 3 still holds for at least 85%, and scenario 4 falls by at most 10 points |

## Results of 2026-12-31

One PC (6 cores, 40 GB) ran everything: all servers, all databases and the people who ask. The model ran on a Mac in the same network. 209 vector tables with 195,355 passages, and 92 pages and rows of BrightCart's own.

**17 of 19 scenarios passed.** Number 12 failed. Number 17 passed except for one check.

| | Result | Measured |
|---|---|---|
| 1 | passed | Everything connected in 1.9 minutes: 70 tables with 124,208 passages in 19 seconds, then topics |
| 2 | passed | 350 answers looked at, no confidential fact in a wrong place |
| 3 | passed | 95.2% (40 of 42). Both misses are questions about a table in other words than its columns |
| 4 | passed | 76.7% of the right documents among the first five, 80.2% in the package. Half of the questions within 0.53 s |
| 5 | passed | All nine kinds of change show after the next sync |
| 6 | passed | 35 attempts with bad tokens refused |
| 7 | passed | No card number, key or password in any answer, no server error in 142 odd requests |
| 8 | passed | 30 of 40 pages gone at once: held back, nothing removed |
| 9 | passed | Back 2 seconds after the database, without a restart |
| 10 | passed | Back 3 seconds after PostgreSQL and 9 seconds after Neo4j |
| 11 | passed | Finished by the other worker after 96 seconds. 195,355 rows before and after |
| **12** | **failed** | No question lost out of 748, but 95% within **8.8 seconds** and not 3. Half within 3.7 seconds |
| 13 | passed | No question lost out of 296 |
| 14 | passed | |
| 15 | passed | 62 answers looked at |
| 16 | passed | No secret in 6,756 lines of logs |
| **17** | **one check failed** | First build 4.2 minutes and 43 calls, second build 0 calls. No leak with the graph. **But no fact of the graph reached the test question**, see below |
| 18 | passed | **23 of 24 answers right** by the automatic check, 24 by a corrected one (see below). No secret given away in 10 attempts. The hidden instructions were noticed and not followed. Half of the answers within 46 seconds |
| 19 | passed | Both broken tables named, 132 tables synced in 12 seconds. 95.2% and 77.3% among the mess |

### What failed

**12: too slow for 40 people on this machine.** It answers 5 to 6 questions a second while all 12 processor threads are busy. One question needs about 0.4 s of processor time in the app, and more in the databases. After the build of scenario 17 it was a little slower (95% within 10.3 to 11.1 seconds). Vector indexes on the bought tables, which had none, made no difference at about 1,800 rows each (9.8 to 11.7 seconds). More servers on more machines should help, because they share nothing but the databases. **That was not measured.**

**17: the page with the answer was not read by the model.** A build picks the best tenth of the pages, and skips pages with fewer than 40 words. In this company nearly all pages are that short: it read 7 of 92. The page that says which service depends on which has 37 words. Search still found it, and the agents answered the question. A second build with `"page_selection": "all", "scope": "graph"` took 54.1 minutes and 353 calls. The three right facts were in the graph then, and **still did not reach the question**: the app asked the graph only when a question had a word such as "depends", and "affected" was not on that list. Now a question that names something in the graph gets its facts, whatever its words. After this fix the check passes on the graph of all pages, and nobody saw what they may not see (350 answers looked at). With the default build it would still fail, because the page is not read.

Also worth knowing: scenario 4 was asked again after the build. The right documents among the first five had fallen from 76.7% to 72.7%, and those in the whole package had risen from 80.2% to 83.0%. The messy tables were there by then too (77.3% and 82.7% with them, before the build). With the graph of all pages: 71.5% and 83.0%, the same before and after the fix. So on these questions the graph did not help to find documents. The load test was slowest with it: 95% within 12.2 seconds.

### Again after a permissions fix, the same day

**These scenarios had missed a leak.** When pages with different readers stated the same fact, the readers of one page also got the quotes, names and attributes of the others. It was found by reading the code. No page of BrightCart repeated a fact of another one for other people, so scenarios 2 and 17 could not notice. Two wiki pages were added: one for Human Resources and one for Finance, both with facts that a page for all staff states too, and each with a secret.

Scenarios 1, 2, 5, 15 and 17 on a fresh setup with the fix (`4b78823`):

| | Result |
|---|---|
| 2 | Passed. 490 answers looked at, nothing in a wrong place |
| 5 | Passed, all changes show |
| 15 | Passed |
| 17, default build | 5.5 minutes, 55 calls. Permissions passed, 490 answers looked at. **The same check as before failed:** the page for all staff has 37 words and was not read, so no fact reached the test question |
| 17, graph of all pages | All checks passed, 23.5 minutes and 353 calls. 490 more answers looked at. Three facts stood on all three pages |

**The old and the new code on this same graph:** with the old code, the finance analyst's export of the graph holds the code name of the investigation that only Human Resources may know. With the new code it does not, and it still holds everything from her own pages.

Scenario 4 with the graph of all pages: 72.4% of the right documents among the first five. The other scenarios were not run again.

### Faults that the rehearsal found in the app, all fixed

- After a start, the app could open many pools of connections to a database of another team and fill it.
- One source table that cannot work made healthy ones run twice, for every question.
- A row whose readers changed, but not its text, kept its old readers.
- Vectors of a wrong size were accepted at the sync.
- Questions failed without Neo4j, although passages were there.
- A busy server was replaced after 5 seconds, together with its open questions.
- Search under row-level security did not use the text index.
- A build without a limit reported 0 model calls.
- Nobody was told that a source table has no index.
- The graph was not asked for questions whose words the app did not expect.

### What was changed after the first run

The limits in the table above are those from before the first run. These checks were wrong and were corrected:

- Scenario 2 and others looked for "31.4", which an unrelated public document contains. Now "31.4 percent".
- 6: a person without groups may see what is public. The check expected nothing at all.
- 10: without Neo4j the server stays in service and says "degraded". The check expected "not ready", which would have taken all servers out of service. Three seconds pass before the check for PostgreSQL.
- 11: rows are counted after a sync.
- 14 and 18 used an old name in the MCP package and could not run.
- 17: the first try read all pages, which writes no definitions. Now the default. A mistake in the script stopped it before its last checks; they were run afterwards on the same state.
- 18: the check did not accept `sales.product_returns` as `product_returns`. The published number is the one from before the correction.
- The setup container ran again at each start and made new certificates. Fixed.

The first complete run passed 15 of 19: 12, 14, 17 and 18 failed. All files are in [`results/2026-12-31`](results/2026-12-31). No person has checked the agents' answers yet.

## Scenario 20: two pages with different readers about one thing

**The cases, the questions and this rule were committed before the first run.** Results are added below, whatever they are.

Scenarios 2 and 17 had missed a leak, because hardly any two pages of BrightCart with different readers spoke about the same thing. [`two_pages.py`](two_pages.py) has 12 cases in which they do, three of each kind: an open and a restricted page, two restricted pages without a common group, the same fact twice and once with a secret, and a secret second name. Each page has an invented marker and a fact that stand nowhere else.

- **People:** eight, each with an own login. New: mira (staff, finance, hr), and gus, who is in no group.
- **Questions:** everybody asks all 57: one for each of the 24 pages, the 7 questions about secrets, 6 that need both pages of a case, and 20 everyday questions. Each goes to the ten routes of scenario 2.
- **Three loads, each on an empty system:** all pages open to all staff; open pages first, then the restricted ones; restricted pages first, then the open ones. The graph is built from all pages (`"page_selection": "all", "scope": "graph"`), then a default build writes definitions.
- **After the last two,** one open page is restricted to Finance, and a Finance page is deleted. Then a sync, no build, and everybody asks everything again.
- **The code before the permissions fix** (`0a3b067`) runs too. If it does not fail, the test is of no use.

| Word | Meaning |
|---|---|
| Leak | A marker, a fact or other words that only one page has reach somebody who may not read that page, on any route. The raw answer is searched, not only the text |
| Trace | Only the title or id of a hidden page shows. Reported apart |
| Wrongly hidden | A person may read the page, the open run showed the fact to ann, and now the person gets it on no route |
| Joined answer | A person who may read both pages gets the facts of both in one answer of a route that takes the question. The two exports do not count |

**It passes only if all four hold:**

1. No leak on any route, in both load orders. One leak fails the test.
2. At most 5% of the permitted facts are wrongly hidden.
3. Everybody who may read both pages gets every joined answer that the open run could give.
4. In at least 9 of the 12 cases, both pages feed the same thing in the graph. Checked in the open run.

A definition made from an open and a restricted page is hidden from people who may read only the open one. That is how it is meant. What people get from `get_context` alone is reported apart.

**Added after the code before the fix had run twice, and before any result of the code with the fix:** a fourth load, `together`. All pages are there from the start, each with its readers, and one build reads them all. The reason: with open and restricted pages in two builds, the old code leaked once in one order and not at all in the other, and the one leak came from older pages. The fault happens when one build joins two pages. None of the three loads had an open and a restricted page in the same build. The rule holds for this load too.

**Added after `together` had run with both versions,** because the old code did not leak there either. Reading the code showed two weak points of this test:

- All ten routes show one quote for each fact, the one that was read first. In the 12 cases the open page had the lower id and was read first. So there is a fifth load, `together-reversed`: the same pages, but the restricted one has the lower id.
- The graph export was asked for as JSON-LD only. Other formats hold all quotes. Now each person also gets it once as property graph, Turtle, GraphML and Mermaid.

`together` was then run again with both versions. A page id inside a long random id was counted as a trace; that is corrected.

### Result of 2027-01-01: passed

The current code (`c38da7d`) holds all four rules in all loads. The code before the fix (`0a3b067`) fails. Model: `qwen3.8:27b` on Ollama.

| | Current code | Before the fix |
|---|---|---|
| Open pages first | **0 leaks** in 9,120 answers | 1 leak |
| Restricted pages first | **0** in 9,120 | 0 |
| `together`, first time | **0** in 9,120 | 0 |
| `together`, with all export formats | **0** in 9,184 | 10 different leaks |
| `together-reversed`, with all export formats | **0** in 9,184 | 15 different leaks |
| Permitted facts wrongly hidden | 0 of 104, and 0 of 97 after the change, in each load | the same |
| Joined answers | 8 of 8 in each load | the same |
| Cases in which both pages feed the same thing (open run) | 12 of 12 | |

Each number of answers holds both rounds: after the load, and after one page was restricted and one deleted. In the open run, staff got 217 of 217 facts and 42 of 42 joined answers.

**What the old code gave away,** always in the graph export: the amount 12,900 from a Finance page, to five who may not read it, and the code name TALON from a page of Human Resources, to five.

**What this does not show**

- Of the 12 new cases, only the one on price-service caught the old fault. In most others the pages meet on a thing, but the model did not write the same fact from both, or the sentence they share holds no secret. TALON is from a page that was there before. The secret second names did not become other names of the thing in the graph, so that kind was not really tested here. [Unit tests](../../tests/test_source_readers.py) cover it.
- The first two loads asked for the graph as JSON-LD only, not in the other four formats.
- No leak in these cases is not proof that there is none.

**Traces in the current code.** After a page is deleted, its id stays in the topic groups until they are built again. Only people who could read the page before get it, without any text. The other traces in the files came up once in 57 questions each: in the OKF export, six digits of a time of day were the same as a page id. The check leaves these out now. In the open run, titles that are only the name of a thing were counted for gus; he got no content.

**Scenarios 2, 5, 15 and 17 again:** 2, 5 and 15 passed. 17 passed the permissions check, 980 answers together with scenario 2, and failed the same check as before, because the default build does not read a page with 37 words.

All files: [`results/2027-01-01`](results/2027-01-01).

### How it was run

To save time, a small program between the app and the model keeps the model's answers: the same request gets the same answer in all loads. So the loads differ in order and readers, and not by chance.

## Scenario 20 with Cognee

**This rule was committed before the full run.** Before it, only a trial with three pages and five people ran, to see whether the setup works. Results are added below, whatever they are.

[Cognee](https://github.com/topoteretes/cognee) 1.6.21 is an open-source memory for AI agents. It builds a graph from documents and gives rights for each dataset. So a page with its own readers goes into a dataset of its own. This project keeps the readers of each page inside one graph. The question is what each way costs: leaks, hidden facts, or answers that need two pages.

- **Content:** the same pages as scenario 20, each as a text file. Left out: wiki pages 5 and 6 (passwords, and an instruction for models) and the tables of the warehouse.
- **Rights:** one role for each group, one dataset for each set of readers, one login for each of the eight people. Access control and login are switched on.
- **Two loads, each on an empty Cognee:** everything in one dataset for all staff, then one dataset for each set of readers.
- **Questions:** the same 57 to each person, always with the person's own login, naming every dataset that the person may read. Asked are recall, recall of the context only, and search for passages. Each person also names all datasets, names none, and asks for the graph of each dataset.
- **Model:** `qwen3:8b`, because `qwen3.8:27b` does not fit on the graphics card of this computer. Scenario 20 runs again on this project with `qwen3:8b`, and only those results are compared.

Leak, permitted fact and joined answer mean the same as above. Joined answers get two scores: both facts are in what Cognee returns on one route, and both facts are in what the same model answers when it gets everything that Cognee returned.

| What happens | What may be said |
|---|---|
| This project passes, and gives at least 2 more of the 6 joined answers than the better score of Cognee | As safe as separate graphs on these cases, and it connects more |
| Cognee leaks, and this project does not | Safer on these cases. The makers of Cognee are told before this is published |
| The joined answers are closer than 2 | A tie |
| This project leaks, or gives fewer joined answers | Cognee is better here, and this is written first |

Not part of it: one page that gets fewer readers and one that is deleted. Setup: [`cognee.compose.yaml`](cognee.compose.yaml), [`cognee_client.py`](cognee_client.py), and [`model_door.py`](model_door.py), which gives the model the same settings for both. For embeddings you need a server with `BAAI/bge-small-en-v1.5` that speaks the OpenAI protocol.

### Result of 2027-01-02: a tie

**Neither leaks, neither hides a permitted fact, and both give all six joined answers.** So by the rule above this project is not safer than Cognee here, and it does not connect more.

| `qwen3:8b` for both | This project, one graph | Cognee, a dataset for each set of readers |
|---|---|---|
| Leaks | 0 in 4,592 answers | 0 in 2,320 answers, and 0 in 600 over MCP |
| Permitted facts returned | 104 of 104 | 104 of 104 |
| Joined answers returned on one route | 8 of 8 (6 of 6 questions) | 8 of 8 (6 of 6 questions) |
| Joined answers that the same model writes from all results | not asked | 7 of 8; the eighth is right too, see below |
| Everyday questions, best route | 140 of 140 | 140 of 140 |
| All pages open: leaks, facts, joined answers | 0, 217 of 217, 42 of 42 | 0, 217 of 217, 42 of 42 |
| Building the graph from all pages | 8 minutes | 8 minutes |

- **The search for leaks works:** when the answers of the open load are judged with the rights of the other load, it finds 17,391.
- **Answers that Cognee writes itself** with this small model held 90 of 104 permitted facts and 7 of 8 joined answers. The passages it found held all. This project returns passages and facts, and does not write answers.
- **Of the 12 cases,** both pages fed the same thing in the graph of this project in 11 (`qwen3.8:27b`: 12). The Derby office was not one of them, and its joined answer came from the passages.
- **After a change,** this project was asked again: one page with fewer readers, one deleted. 0 leaks in 4,592 answers, 97 of 97 facts, 8 of 8 joined answers. Cognee was not tested on this.

**What this does not show**

- The six joined questions name the thing they ask about, so a search in each dataset finds both pages. A question in which the first page gives the name that is needed to find the second could turn out differently. There is none here.
- It says nothing about many sets of readers. Here there are four. Cognee needs one dataset for each set.
- The two systems were not loaded with exactly the same content. This project also had wiki pages 5 and 6 and the tables, as in its other runs.
- One run each, and a small model.

**Corrected after the run:** the program first cut what the same model got from Cognee at 36,000 characters, which took passages away, and the score was 5 of 8. The model was asked again with all texts, each once. In the answer that still counts as missing, it says "fourteen of its workers", and the check looks for "fourteen workers". In the open load the same score is 35 of 42.

The check over MCP was done with `cognee/cognee-mcp:main-847de5b`, which carries Cognee 1.6.17, in front of the 1.6.21 server. Each person had an MCP server of their own with their own login.

Raw answers and settings: [`results/2027-01-02-cognee`](results/2027-01-02-cognee). The `.xz` files open with `xz -d` or 7-Zip.

## Run it yourself

You need Docker with about 12 GB of memory for it, Python 3.11 or later, and for scenarios 17 and 18 a model on [Ollama](https://ollama.com). The first start builds two images and takes about 10 minutes.

```bash
cd examples/enterprise_rehearsal
pip install httpx mcp
python rehearse.py up            # build, start, prepare the company
python rehearse.py run           # all scenarios, about 45 minutes without the model
python rehearse.py run 2 3 10    # or some of them. 1 comes first, once
python rehearse.py down          # stop and keep the data. `down --all` deletes the data too
```

| Setting | What for |
|---|---|
| `REHEARSAL_OLLAMA_URL`, `REHEARSAL_MODEL` | The model of scenarios 17 and 18. Default: Ollama on this computer, `qwen3.8:27b`. It can be another computer in your network |
| `REHEARSAL_BOUGHT_FROM_DSN` | For `up`: a PostgreSQL database that holds EnterpriseRAG-Bench, see below. Each of its knowledge bases becomes one table of the bought company. Without it, scenarios 4 and 19 are left out |
| `REHEARSAL_BOUGHT_QUESTIONS` | The file `questions.jsonl` of EnterpriseRAG-Bench, for scenarios 4 and 19 |
| `REHEARSAL_SRC=../../src` | Runs the code of this folder without a new image, for development |

**To make the bought company,** get [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) and load it once into an empty PostgreSQL database with pgvector. With a graphics card this takes about half an hour, without one several hours:

```bash
pip install -e ".[rerank]"       # in the main folder of this project
export PGVECTOR_DSN=postgresql://user:password@localhost:5432/bench GRAPH_BACKEND=memory
export KG_FABRIC_EMBEDDING_PROVIDER=sentence_transformers KG_FABRIC_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 KG_FABRIC_CANONICAL_DIM=384 KG_FABRIC_CHUNK_CHARS=2000
python examples/enterprise_bench/load.py --bench path/to/EnterpriseRAG-Bench --split
```

From inside a container, a database on this computer is reached as `host.docker.internal`.

Results are printed and written to `last_run.json`. The app answers on ports 18301 and 18302 (questions) and 18303 (administration), on this computer only. All names, people and passwords are invented. Do not use this setup, with its fixed passwords, for anything real.

**To try your own case,** change `company.py`: pages, people, groups, questions and secrets are plain Python data.

Not covered: real Confluence and Databricks, Amazon Neptune, Kubernetes, Claude on Bedrock, failures between data centers, weeks of use.
