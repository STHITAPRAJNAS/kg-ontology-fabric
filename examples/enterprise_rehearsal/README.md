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

Not covered: real Confluence and Databricks, Amazon Neptune, Kubernetes, Claude on Bedrock, failures between data centers, weeks of use.
