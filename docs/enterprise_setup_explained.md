# Connecting an Enterprise's Systems, and How the App Works on Top

For architects and platform teams. It shows how existing vector stores, document stores and data warehouses are connected, what the app keeps of them, and what happens when an agent asks. The example is **BrightCart**, an invented retailer. For people who do not build software there is [a shorter version](./explained_simply.md).

## The idea in three sentences

1. **Your systems stay where they are.** The app is a layer above them, not a new data lake.
2. **It keeps pointers, topics, definitions and facts**, each with its source and with the people who may see it.
3. **Agents ask one place.** They get cited context. They write the answer, and they run any query on your tables themselves.

## The picture

```mermaid
flowchart LR
    subgraph Y["Your systems, unchanged"]
        V["Vector tables<br/>PostgreSQL pgvector"]
        D["Documents<br/>Confluence, SharePoint, folders"]
        W["Warehouses<br/>Databricks, Snowflake, PostgreSQL, dbt"]
        O["Definitions<br/>OKF files, data contracts"]
    end
    subgraph F["The app"]
        S["Search layer<br/>pointers, passages, topics"]
        N["Ontology<br/>kinds of things and rules"]
        G["Graph and OKF<br/>facts and definitions, with sources"]
    end
    A["Agents and apps<br/>REST or MCP"]
    V -->|"pointers only"| S
    D -->|"text and readers"| S
    W -->|"structure, no rows"| N
    W -->|"structure, no rows"| S
    O --> N
    S -->|"chosen pages, read by an LLM"| N
    N --> G
    S --> A
    G --> A
    A -. "the agent runs its own query" .-> W
```

## What is read, and what is kept

| Your system | What the app reads | What it keeps | Who may see it |
|---|---|---|---|
| **pgvector tables**, in any number of PostgreSQL databases | Rows, with the vectors you already have | A pointer for each row, topic groups and word counts. **No copy of the text or the vectors.** Quotes of facts and definitions that a build takes from them are kept | A list of groups in each row's metadata, or one list for the table |
| **OpenSearch indexes**, in any number of clusters | Documents, with the vectors you already have | The same as for pgvector tables | A list of groups in each document |
| **Confluence, SharePoint** | Pages and files with their permissions | Passages with vectors, so that they can be searched | The readers of each page, read again at every sync |
| **Folders** (exports, mounted shares) | Markdown, text, HTML, CSV, Word, JSON. PDF, PowerPoint and Excel with `docling` | The same | The list you give, or an `.access.json` in the folder |
| **Databricks, Snowflake, PostgreSQL** | The catalog: tables, columns, descriptions, keys. For Databricks also lineage | A description of each table. **No rows** | One list for each connector |
| **dbt, SQL history** | Models, tests, joins that people really use | Links between tables | One list for each upload |
| **OKF files, ODCS and OSI contracts** | Definitions and rules | Ontology and definitions | As stated in the files |
| **Anything else** | What [your own adapter](./folder_and_custom_sources.md#your-own-source) returns: four methods | Passages with vectors | What your adapter says |

**Not possible today:** searching a vector store other than PostgreSQL and OpenSearch in place, such as Pinecone or Databricks Vector Search. Load the documents behind it as a source instead. Data that changes by the second is not a fit either: syncs run on a schedule.

## Connect each kind

Secrets are never sent in these calls. The app stores the *name* of an environment variable that starts with `KG_FABRIC_CONN_`. All calls need a token (left out here): connecting a system needs a platform administrator, syncing it a person with the role `writer`.

### 1. Existing vector tables

BrightCart's service team has a table `support.faq_chunks` in its own database. A login that may only read is enough.

```bash
export KG_FABRIC_PG_DSN_ALIASES='{"service_db": "postgresql://reader:...@service-db/support"}'
export KG_FABRIC_ALLOWED_LEGACY_TABLES='support.*'       # nothing else can be read
export KG_FABRIC_EXTRA_EMBEDDING_MODELS='bge-small-en-v1.5=sentence_transformers:BAAI/bge-small-en-v1.5:384'

curl -X POST $URL/v1/kbs/register -H 'Content-Type: application/json' -d '{
  "kb_id": "kb_service_faq", "tenant_id": "brightcart", "domain_tag": "service/returns",
  "postgres_dsn_alias": "service_db", "schema_name": "support", "table_name": "faq_chunks",
  "embedding_model_id": "bge-small-en-v1.5", "embedding_dim": 384,
  "column_mapping": {"id_column": "id", "text_column": "content", "embedding_column": "embedding", "metadata_column": "metadata", "doc_id_column": "doc_id"},
  "owner_team": "customer-service"}'

curl -X POST $URL/v1/kbs/sync-legacy -H 'Content-Type: application/json' -d '{"tenant_id": "brightcart", "kb_ids": ["kb_service_faq"]}'
```

- **Teams can keep different embedding models.** A question is turned into a vector once for each model. The model must be the one that made the vectors, so name it exactly.
- **Rows without readers are refused.** The metadata needs `acl_groups`. If the whole table is for one audience, set `default_acl_groups`.
- Name a column with the time of the last change in `updated_at_column` if there is one. Later syncs then read only what changed.
- Tables made by LlamaIndex need only `"column_mapping": {"layout": "llamaindex"}`.
- Many tables at once: `POST /v1/kbs/register-batch`.
- Connections: each process of the app keeps at most 4 to one of these databases (`KG_FABRIC_SOURCE_POOL_MAX`). With 3 servers of 2 processes and 2 workers, that is up to 32.
- Indexes: the table should have a vector index (HNSW, `vector_cosine_ops`) and an index on its id. Without them it works, but every question that goes there reads the whole table. The answer of the sync names such tables under `slow_sources`.
- Write the alias exactly as in `KG_FABRIC_PG_DSN_ALIASES`. An alias that is not listed there means the app's own database.

### 1b. Existing OpenSearch indexes

The same idea: the index stays where it is, and the app keeps a pointer per document. Install the extra `opensearch` (it is in the Docker image). The operator names the clusters and what may be read:

```bash
KG_FABRIC_OPENSEARCH_ALIASES='{"search1": "https://reader:password@search.brightcart.example:9200"}'
KG_FABRIC_ALLOWED_OPENSEARCH_INDEXES='search1/team-*'
```

Then register an index and sync it:

```bash
curl -X POST $URL/v1/kbs/register -H 'Content-Type: application/json' -d '{
  "kb_id": "kb_store_manuals", "tenant_id": "brightcart", "domain_tag": "stores", "source_type": "EXISTING_OPENSEARCH_KB",
  "postgres_dsn_alias": "search1", "table_name": "team-store-manuals", "embedding_dim": 384, "embedding_model_id": "BAAI/bge-small-en-v1.5",
  "column_mapping": {"text_column": "body", "embedding_column": "vector", "metadata_column": "meta", "doc_id_column": "", "updated_at_column": "changed"}}'
curl -X POST $URL/v1/kbs/sync-legacy -H 'Content-Type: application/json' -d '{"tenant_id": "brightcart", "kb_ids": ["kb_store_manuals"]}'
```

- `postgres_dsn_alias` holds the name of the cluster here, although the field is named after PostgreSQL.
- A field inside another one is written with a dot, such as `meta.body`. With `"metadata_column": ""`, the fields of the document itself count, such as `acl_groups` at its top level.
- The app only reads. A login with read rights on these indexes is enough. It does not need rights on the cluster.
- **Both searches of OpenSearch are used:** by vector, and by words (BM25). A document without a vector is found by its words.
- Certificates are always checked. For a private company CA, set `SSL_CERT_FILE`.
- Amazon OpenSearch Service works with a user and a password. Signing with an IAM role is not built in yet.
- The graph stays in Neo4j or Neptune. OpenSearch has a command that follows links between documents (`graphlookup` in PPL). It is new and does not replace a graph database, so it is not used here.

### 2. Document stores

```bash
curl -X POST $URL/v1/sources -H 'Content-Type: application/json' -d '{
  "source_id": "service-wiki", "tenant_id": "brightcart", "kind": "confluence_cloud",
  "kb_id": "kb_service_wiki", "domain_tag": "service", "spaces": ["SERVICE"],
  "base_url_env": "KG_FABRIC_CONN_WIKI_URL", "user_env": "KG_FABRIC_CONN_WIKI_USER", "token_env": "KG_FABRIC_CONN_WIKI_TOKEN"}'

curl -X POST "$URL/v1/sources/service-wiki/check?tenant_id=brightcart"    # changes nothing, shows who could read the first pages
curl -X POST "$URL/v1/sources/service-wiki/sync?tenant_id=brightcart"
```

SharePoint works the same way with `"kind": "sharepoint"`. Accounts, permissions and limits: [Confluence and SharePoint](./connect_confluence_and_sharepoint.md).

### 3. Databricks and other warehouses

```bash
curl -X POST $URL/v1/catalog/connectors -H 'Content-Type: application/json' -d '{
  "connector_id": "lakehouse", "tenant_id": "brightcart", "kb_id": "kb_lakehouse", "platform": "databricks",
  "host_or_dsn_env": "KG_FABRIC_CONN_DBX_HOST", "client_id_env": "KG_FABRIC_CONN_DBX_CLIENT", "client_secret_env": "KG_FABRIC_CONN_DBX_SECRET",
  "catalog_name": "retail_prod", "schema_names": ["sales", "inventory"], "default_acl_groups": ["group:data-users"]}'

curl -X POST "$URL/v1/catalog/connectors/lakehouse/sync?tenant_id=brightcart"
```

- **Set `default_acl_groups`.** Without it, every caller of the tenant can see the table descriptions.
- Give the service principal the right to browse the catalog. It does not need to read rows.
- Tables and keys become kinds of things: `sales.orders` gives `Order`, and its key to `sales.customers` gives a link to `Customer`. This needs no LLM.
- `"platform": "snowflake"` and `"postgres"` work the same way. dbt: `POST /v1/catalog/dbt-manifest`.
- **Good column descriptions pay off.** They are what the app and the agent have to go by.

### 4. Definitions you already have

Send OKF files to `POST /v1/okf/ingest`, and data contracts to `POST /v1/contracts/ingest`. Definitions written by people come before those that a build finds. [How to write them](./ontology_as_files.md).

## What happens after connecting

| | Step | LLM? | At BrightCart |
|---|---|---|---|
| 1 | **Sync** | No | Pointers to 400,000 FAQ passages, 6,000 wiki pages, 900 table descriptions |
| 2 | **Group by topic** (`POST /v1/clusters/rebuild`) | No | "Returns", "Suppliers", "Store opening hours". **Search is ready now** |
| 3 | **Choose pages** | No | Policies, runbooks and definitions first. By default 10% |
| 4 | **Ontology** | Yes | "Return", "RMA" and "refund request" become one kind of thing |
| 5 | **Definitions and facts** (`POST /v1/jobs/build`) | Yes | What a return is. Which supplier delivers what. Each with a quote |
| 6 | **Review** | People | The owner of a domain approves, corrects, settles conflicts |
| 7 | **Later syncs** | Only for changes | One changed policy page is read again |

The numbers in the last column are invented. [The first build in detail](./first_build_explained.md).

## What happens when an agent asks

*"Customer 4711 wants to return headphones from order 88. Is that possible, and how many of these were returned last month?"*

1. **Who asks?** The groups come from the person's token. Everything below is limited to what they may see.
2. **Where to look?** The best fitting of all knowledge bases are chosen by topic and words, 16 at most by default.
3. **Search.** Each vector table is searched in place with its own model. The nearest passages are read, ranked by the words of the question, and forgotten.
4. **Add** definitions, facts and the tables that fit.
5. **Hand over** one package:

| Part | Content |
|---|---|
| Passages | Return policy: 30 days, unused. Store handbook: online orders can be returned in stores |
| Definition | Return, also called RMA or refund request |
| Tables | `retail_prod.sales.returns` with its columns |
| Sources | A link for each part |

6. **The agent** checks order 88 in the shop system, runs its own query on `sales.returns` with the person's rights, and writes the answer.

No LLM is called in steps 1 to 5. Connect agents to `/mcp/context`: [how to](./agents_api_and_mcp.md).

## Security in short

- **Readers travel with the content**, from the source to passages, facts and definitions. A fact from a restricted page stays restricted.
- **Unknown means hidden.** A row or page without readers is shown to nobody.
- **Tenants are separated in the database** (row-level security in PostgreSQL).
- **Card numbers, social security numbers, passwords and keys are masked** in answers, exports and everything an LLM gets. Names and email addresses are not, unless you set it.
- With Claude on Amazon Bedrock, requests stay in the geography of the model profile you choose: [settings](./bedrock_production.md).

## Where it runs

Two databases of its own: **PostgreSQL with pgvector** (pointers, passages, definitions, jobs) and **Neo4j or Amazon Neptune** (the graph). The app itself runs in containers, for example on EKS, split into parts that answer, load and govern. [Deployment](./usage_and_eks_deployment_guide.md).

## A sensible order

1. **One domain, two or three sources.** For example returns: a vector table, a wiki space, a schema.
2. **Check permissions first.** Ask as two people with different rights.
3. **Collect 30 to 50 real questions** and measure what is found, before any LLM reads anything.
4. **Build the ontology and facts** for that domain, with someone who reviews.
5. **Compare** the same questions, then add the next domain.

## Tested, and not tested yet

| | State |
|---|---|
| pgvector tables | Real PostgreSQL. 70 tables with 124,208 passages, and one set of 2.1 million. A read-only login in another database is covered by a test |
| OpenSearch indexes | Real OpenSearch 2.18 in a container, with 33 small documents: search by vector and by words, permissions, changed and deleted documents, a wrong vector size, a server that is gone. Not yet: large indexes, a cluster with more than one node, Amazon OpenSearch Service |
| Databricks, Snowflake | The real connector code against **simulated** servers, not a live workspace |
| Confluence, SharePoint | **Simulated** servers only |
| Neo4j | Real. **Neptune:** not tested on AWS |
| Claude on Bedrock | **Not run live yet** |
| Does the graph make answers better? | [Not shown yet](./benchmarks.md#where-the-graph-helps). Search over many sources is what was measured to work |

So plan a first week with your real systems and small scopes before promising dates to anyone.
