# For Agents: One Call, and What Else There Is

This service builds and serves context. It writes no answer and runs no query on your tables.

## get_context

REST `POST /v1/context`, MCP tool `get_context`.

```json
{"tenant_id": "acme", "query": "When is the wire cutoff?", "max_tokens": 6000, "depth": "focused"}
```

The reply holds, for this caller's permissions only:

| Field | Meaning |
|---|---|
| `answerable`, `reason` | `false`: nothing here is about the question. Say so instead of guessing. `true`: these are the closest passages. **Check that they hold the answer.** No limit we tested tells that reliably: on a public test the check refuses 5% of the questions that have an answer and only 25% of those that have none |
| `items` | Definitions, facts and passages, each with `ref`, sources, `trust` and `status` |
| `conflicts` | Two teams define this differently, with both quotes |
| `tables` | Tables that hold the data: name, address, columns. Your agent runs the query |
| `ontology` | Classes and relations in the question, with their rules |
| `hint` | Filled when more passages fit the question than the pack could hold |
| `text` | All of this as Markdown, ready for a prompt |

**`max_tokens` decides how much of the answer arrives.** The default is 6,000. Take 12,000 or more when the answer is likely spread over several documents or teams, or when `hint` is filled and a part is missing:

| Facts of the expected answer that are in the pack | 2,000 | 6,000 | 12,000 |
|---|---|---|---|
| Questions that need one knowledge base | 64% | **86%** | not measured |
| Questions that need several | 35% | **59%** | **69%** |

[How this was measured](./scale_results.md#how-much-of-the-answer-reaches-the-agent-2026-12-29).

`depth: "wide"` adds related facts and passages. `include_drafts: false` leaves out concepts that no steward approved. No LLM is called.

## Connect an agent

Agents that answer questions should use **`/mcp/context`**, not `/mcp`. It offers eight read-only tools: `get_context`, `search_concepts`, `get_concept`, `list_concepts`, `search_vector_chunks`, `get_entity`, `traverse_entity_subgraph` and `list_knowledge_bases`. A ninth, `report_context_feedback`, lets the agent say whether the context was enough. The tenant and groups come from the token, so a model cannot choose them. `/mcp` has all tools, for administration.

Google ADK:

```python
from google.adk.agents import LlmAgent
from google.adk.tools.mcp_tool import McpToolset, StreamableHTTPConnectionParams

knowledge = McpToolset(
    connection_params=StreamableHTTPConnectionParams(url="https://kg.example.com/mcp/context"),
    header_provider=lambda ctx: {"Authorization": f"Bearer {ctx.state['user_token']}"},
)
agent = LlmAgent(
    name="helper",
    model="<your model>",
    instruction="Call get_context first. Cite its sources. If `answerable` is false, say so.",
    tools=[knowledge],
)
```

Send the token of the person who asks, not one service token for everyone. Otherwise every user sees what the service may see.

[`tests/test_agent_frameworks.py`](../tests/test_agent_frameworks.py) runs an ADK agent against a live server with two users and different permissions. Its model is scripted, so the test covers the connection and the permissions, not how well a model picks tools. Other frameworks with an MCP client should connect the same way; they are not tested.

## API and MCP

Every REST route is on the MCP side too, or [`surface.py`](../src/enterprise_kg_fabric/surface.py) says why not. A test fails when a route is missing there. REST only: deleting data, changing permissions, connecting sources, and monitoring.

Approving a concept, settling a disagreement and accepting a held fact are decisions of a person. Agents do not get these tools unless you set `KG_FABRIC_MCP_ALLOW_REVIEWS=true`.

## Background jobs

Builds, topic clusters and source syncs run as jobs in a PostgreSQL queue.

- One job of a tenant runs at a time. Others wait (`if_busy: "queue"`) or are refused (`"refuse"`).
- If a worker dies, another one takes the job over. A job is given up after three tries in a row in which it neither finished a batch nor stored a new concept. A batch is 200 passages for each model call that may run at the same time, 2,000 at most (`KG_FABRIC_BUILD_BATCH_CHUNKS`). Facts are stored once per batch, so a worker that dies loses the facts of its current batch. If workers are stopped often, for example on spot instances, choose smaller batches.
- Follow a job with `GET /v1/jobs/{id}` or `get_job`.
- By default the web server runs the jobs itself. For production, set `KG_FABRIC_JOB_WORKER=external` on the web servers and run `kg-fabric worker`. See `deploy/eks/deployment-worker.yaml`.

## Score it on your own questions

```bash
kg-fabric eval-context --tenant acme --questions questions.jsonl --out result.json
```

```json
{"q": "When is the wire cutoff?", "answer": ["17:00", "5 pm"], "page": "12345"}
{"q": "What does the CEO earn?", "answer": null}
```

Keep the result of a good run and compare the next one with it. The command ends with exit code 2 if the share of right results falls, so it can guard a release:

```bash
kg-fabric eval-context --tenant acme --questions questions.jsonl --baseline good.json --max-drop 2
```

It counts how often the answer was in the context, how often the right page was cited, and how often it said "not enough" when that was right. It calls no LLM. Take real questions, with answers that a person looked up.
