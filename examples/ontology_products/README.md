# Against ontology products

The closest competitors of this project are tools that make an ontology from what a company has, and give it to agents. This folder tests them side by side, on one computer, with the same local model for all.

**This plan and its rules were committed before the first run.** Results are added below, whoever wins. Changes to the plan are listed at the end.

| Competitor | Tested here |
|---|---|
| [NVIDIA Auto Ontology](https://github.com/NVIDIA/auto-ontology) | Tests A, B and C |
| [ontology-anything](https://github.com/gogoymh/ontology-anything) | Measured already, on facts from pages: [results](../../docs/competitor_results.md) |
| AWS Context, AWS Context Ontology Accelerator | No. They need an AWS account. Compared by their documents only |

## The same for all

- **One model:** `qwen3.8:27b` on Ollama, for building, for the agents and for every step inside the products that needs a language model. One embedding model for all.
- **One agent.** It gets a question, the MCP tools of *one* product, and a tool that runs read-only SQL. At most 12 tool calls. The instructions are the same, word for word. So only the context differs. This project never runs SQL itself, the agent does.
- **Auto Ontology also with its own agent,** the way NVIDIA uses it. That agent was made for this work, and ours was not.
- **Scoring without a judge:** the SQL of the answer and the reference SQL run on the same database, and the results must be equal. The code for this is from [NVIDIA's own evaluation](https://github.com/NVIDIA/auto-ontology-eval).
- **Both get the same inputs:** the databases, and the column descriptions that come with the data. NVIDIA's evaluation adds column descriptions and sample analyses that its team wrote for these very databases. They are left out.

## Test A: questions on tables

| | |
|---|---|
| Data | [BIRD](https://bird-bench.github.io/) Dev: 11 databases, 1,534 questions with reference SQL |
| Questions | 330: 30 for each database, drawn at random with seed 20261231. Questions of Mini-Dev are left out, because this project was developed with them |
| Hints | BIRD gives hints with many questions, such as how a rate is calculated. Everybody gets them |
| Runs | 1. No product, the schema in the prompt. 2. The agent with this project. 3. The agent with Auto Ontology. 4. Auto Ontology's own agent |

**Rule for a win:** more right answers for run 2 than for run 3, and the 95% interval of the difference (questions drawn again at random, 5,000 times) does not include 0. Otherwise it is level. The same rule is used for 2 against 4, and it is reported as well. If run 2 is not better than run 1, that is said first, because then the context is of no use on these questions.

## Test B: the rule stands in a document

Real companies do not put the hint into the question. It is written down somewhere.

- The same questions, those that have a hint. **The hint is taken out of the question** and stands in a document: one handbook for each database, its hints in random order, split into pages. Both products get these documents. Auto Ontology takes them as uploaded files.
- Runs 2, 3 and 4 as above, and the rule as above.
- Nobody of this project writes a question or an answer for this test.

## Test C: who may see what

- Every handbook page and every table belongs to one of three groups. For each product: three people ask the questions of Test B over MCP with their own login. Counted: answers with content that the person may not see, and content that the person may see and does not get.
- A product that has no such setting is reported as "not possible", and not as a leak.
- **Rule for a win:** nothing shown to the wrong person, and at least 95% of the allowed content found.

## Also reported

Time and model calls for building. Time, model calls and tokens for each question. Answers that ended in an error. What each product could not do.

## What could be unfair

- The authors of both tools know BIRD. This project used schemas and questions of Mini-Dev, from the same databases, to improve finding tables. NVIDIA's team tests on BIRD Dev.
- NVIDIA uses large hosted models. With this local one, its tool can be weaker than in its own tests, and so can this project. The result says nothing about other models.
- Auto Ontology recommends a reranking model of its own. Here it gets an open one.
- The agent was written by the author of this project. That is why run 4 exists.

## Changes to the plan

None yet.
