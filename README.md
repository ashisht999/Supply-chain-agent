# SkyLine Aerospace — GraphRAG vs Vector RAG (Multi-Agent PoC)

A proof-of-concept that an autonomous LangGraph **ReAct** agent can route supply-chain
queries to either **Neo4j (GraphRAG)** or **ChromaDB (Vector RAG)** — and that for
multi-hop impact-analysis queries, the graph route wins by a wide margin.

Built for the Dassault Systèmes take-home assignment.

---

## The "Breaking Point" query

> *"If SealPro (Taiwan) goes offline, which final products are at risk, through which
> sub-assemblies, and is there an alternate supplier for HS-003 Hydraulic Seal?"*

- **Vector RAG** retrieves the SealPro chunk, the HS-003 chunk, the HA-10 chunk, etc.
  But the chunks are independent — the LLM cannot reliably stitch
  `Supplier → Component → Sub-assembly → Product` plus reverse-lookup
  `Component → Alternate Supplier` without hallucinating.
- **GraphRAG** executes a single Cypher query that walks all four hops deterministically
  and returns a fully structured Pydantic response.

---

## Architecture

```
                 ┌──────────────────────────┐
   user query →  │  FastAPI (async)         │
                 │   /query   /compare      │
                 └─────────────┬────────────┘
                               │
                       ┌───────▼────────┐
                       │  LangGraph      │
                       │  ReAct Agent    │
                       └───────┬────────┘
                               │
              ┌────────────────┼────────────────┐
              │                │                │
        ┌─────▼─────┐    ┌─────▼─────┐    ┌────▼─────┐
        │  reason   │ →  │ graph or  │ →  │ synthesize│
        │ (Claude)  │    │  vector   │    │  (Claude  │
        └───────────┘    └─────┬─────┘    │ + Pydantic│
                               │          │ schema)   │
              ┌────────────────┼──────────┴───────────┐
              │                │                       │
         ┌────▼────┐      ┌────▼────┐                  ▼
         │  Neo4j  │      │ Chroma  │            structured
         │ (async) │      │ + OpenAI│           AgentResponse
         └─────────┘      │ embeds  │
                          └─────────┘
```

| Layer        | Tech                                    |
|--------------|-----------------------------------------|
| API          | FastAPI + Uvicorn (fully async)         |
| Agent        | LangGraph (ReAct state machine)         |
| LLM          | Claude (default `claude-opus-4-7`, multi-model via `LLM_MODEL`) |
| Embeddings   | OpenAI `text-embedding-3-small`         |
| Graph store  | Neo4j 5.25 (async driver)               |
| Vector store | ChromaDB (persistent, cosine)           |
| Validation   | Pydantic v2 (`with_structured_output`)  |

---

## Quick start

You have two ways to run this. Pick one.

### Option A — Dev mode (Neo4j in Docker, API on host)

Use this if you're editing code. Get the `--reload` loop and native breakpoints.

```bash
cp .env.example .env                 # fill in ANTHROPIC_API_KEY + OPENAI_API_KEY

docker compose up -d neo4j           # only Neo4j in a container
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m scripts.seed_neo4j         # seed graph
python -m scripts.seed_chroma        # seed vectors

uvicorn app.main:app --reload --port 8000
```

Open <http://localhost:8000/docs> and (optional) `mlflow ui --backend-store-uri file:./mlruns --port 5001`.

### Option B — Full stack in Docker (one command for reviewers)

Use this if you just want everything up — Neo4j + API + MLflow UI — without touching Python locally.

```bash
cp .env.example .env                 # fill in API keys

docker compose --profile seed up --build seed     # build image + seed both stores
docker compose --profile full up -d               # API + Neo4j + MLflow UI
```

Three URLs come up:
- API & Swagger UI → <http://localhost:8000/docs>
- Neo4j Browser → <http://localhost:7474> (`neo4j` / `password123`)
- MLflow UI → <http://localhost:5001>

Stop everything with `docker compose --profile full down`. Add `-v` to also drop data volumes.

> **Note** — Compose profiles mean the default `docker compose up` still brings up *only* Neo4j (so it doesn't get in the way of dev). The API + MLflow services activate only with `--profile full`.

---

## Terminal demo (no FastAPI required)

For the live presentation, `scripts/demo.py` runs the agent directly in your terminal
with **live ReAct step trace** + **rich-formatted final panels**. No API server needed.

```bash
# See what presets ship with the demo
python -m scripts.demo --list-presets

# The headline "Breaking Point" — autonomous routing
python -m scripts.demo --preset breaking-point

# Head-to-head: both pipelines concurrently (asyncio.gather)
python -m scripts.demo --preset breaking-point --compare

# A free-form query that exercises text-to-Cypher with retries
python -m scripts.demo --preset component-lookup

# Force the agent's hand
python -m scripts.demo "What is the carbon fiber sheet made of?" --tool vector
python -m scripts.demo "Which suppliers ship HS-003?" --tool graph

# Anything custom
python -m scripts.demo "How many suppliers are there in Tier 1?"
```

**What you see during a run:**

1. **Header panel** — the query + mode (autonomous / forced / compare)
2. **Live ReAct trace** scrolling in your terminal:
   ```
   12:42:01  agent           [reason] start: If SealPro goes offline...
   12:42:02  agent           [reason] end: chose=graph_tool confidence=0.95 signals=['offline', 'products at risk']
   12:42:02  agent           [graph_tool] start
   12:42:02  tools           [graph_tool] template path: supplier_impact for SealPro
   12:42:02  agent           [graph_tool] end: mode=template status=ok latency=47ms
   12:42:02  agent           [synthesize] start: tool=graph_tool mode=template
   12:42:04  agent           [synthesize] end: answer_type=impact_analysis
   ```
   (Dynamic Cypher retries also show as `[t2c] attempt N cypher: ...`)
3. **Reason panel** — the RouterDecision with reasoning + signals
4. **Tool execution panel** — syntax-highlighted JSON of the tool output (or retry trace)
5. **Final answer panel** — for impact analysis, two formatted tables (affected products, alternates); for semantic, the answer + sources
6. **Metrics panel** — total + tool latency, tokens, cost in USD

Same code path as the API, so what you see here is exactly what `/query` and `/compare` return.

---

## Demo calls

### Autonomous routing (let the agent pick)

```bash
curl -s -X POST http://localhost:8000/query \
  -H "content-type: application/json" \
  -d '{"query": "If SealPro goes offline, which products are at risk and is there a backup supplier for the hydraulic seal?"}' | jq
```

You should see `router.chosen_tool == "graph_tool"` with `reasoning` explaining the
multi-hop signals it caught.

### Force the descriptive path (should pick vector)

```bash
curl -s -X POST http://localhost:8000/query \
  -H "content-type: application/json" \
  -d '{"query": "What material is the hydraulic seal made of?"}' | jq
```

Should pick `vector_tool`.

### Head-to-head comparison (runs both in parallel via `asyncio.gather`)

```bash
curl -s -X POST http://localhost:8000/compare \
  -H "content-type: application/json" \
  -d '{"query": "If SealPro goes offline, which products are at risk and is there a backup supplier for the hydraulic seal?"}' | jq
```

Returns both pipelines' answers and a verdict comparing them.

---

## How `graph_tool` works (hybrid template + text-to-Cypher)

The graph tool has **two execution paths** internally — picked by simple lexical
matching, with no extra LLM call:

```
graph_tool(query)
   │
   ├── matches_impact_pattern(query)?
   │   ├─ YES  → run IMPACT_CYPHER template
   │   │         (parameterised, no LLM call,
   │   │          returns mode="template")
   │   │
   │   └─ NO   → text_to_cypher_with_retries(query, max_retries=3)
   │             ├─ LLM generates Cypher from query + schema
   │             ├─ is_readonly_cypher() guard (rejects CREATE/DELETE/MERGE/...)
   │             ├─ execute → if exception OR 0 rows
   │             │             → feed error back to LLM, regenerate, retry
   │             └─ returns mode="dynamic"
   │
   └── elapsed_ms + result back to agent
```

**Why hybrid?**

- The **template path** is bullet-proof for the headline "breaking point" demo —
  deterministic, fast, zero hallucination risk.
- The **dynamic path** handles arbitrary questions: *"which suppliers ship HS-003?"*,
  *"list components by material"*, *"count Tier-2 suppliers"*. Cypher is generated
  from the live schema declaration in [`app/text_to_cypher.py`](app/text_to_cypher.py).

**Safety guards on the dynamic path:**

- **Read-only enforcement** — any of `CREATE | DELETE | DETACH | MERGE | SET | REMOVE | DROP | LOAD CSV | FOREACH` rejects the query.
- **MATCH/WITH/CALL/UNWIND required** — must be a real read query.
- **Retry with feedback** — on syntax errors, empty results, or safety violations,
  the previous attempt + error is fed back to the LLM. Max 3 attempts.
- **LIMIT 50** prompted into every query.

**Live trace** — every retry attempt logs to your uvicorn terminal:

```
[t2c] attempt 1 cypher: MATCH (c:Component {id: "HS-003"})<-[:SUPPLIES]-(s) RETURN s.name
[t2c] attempt 1 exec error: CypherSyntaxError: Variable `s` not defined
[t2c] attempt 2 cypher: MATCH (c:Component {id: "HS-003"})<-[:SUPPLIES]-(s:Supplier) RETURN s.name AS supplier
[t2c] attempt 2 success (3 rows)
```

The full attempts trace is returned in `tool_execution.raw_result_preview` and
also visible in LangSmith / MLflow.

---

## Neo4j schema

**Node labels** — `Supplier`, `Component`, `SubAssembly`, `Product`

**Relationships**

| From         | Edge           | To           | Meaning                          |
|--------------|----------------|--------------|----------------------------------|
| Supplier     | `SUPPLIES`     | Component    | Supplier ships this component    |
| Component    | `USED_IN`      | SubAssembly  | Component is part of sub-assembly|
| SubAssembly  | `ASSEMBLED_INTO` | Product    | Sub-assembly built into product  |
| Supplier     | `ALTERNATE_FOR`| Supplier     | Both supply the same component   |

**The breaking-point Cypher**

```cypher
MATCH (s:Supplier {name: $supplier_name})-[:SUPPLIES]->(c:Component)
OPTIONAL MATCH (c)-[:USED_IN]->(sa:SubAssembly)-[:ASSEMBLED_INTO]->(p:Product)
OPTIONAL MATCH (alt:Supplier)-[:SUPPLIES]->(c)
WHERE alt.name <> $supplier_name
RETURN c, collect(DISTINCT p) AS affected_products,
       collect(DISTINCT alt) AS alternate_suppliers
```

---

## Software craftsmanship checklist

| Requirement | Where it lives |
|---|---|
| **asyncio** for concurrent DB/LLM calls | All FastAPI handlers `async def`; `asyncio.gather` in `/compare`; async Neo4j driver in `app/stores.py` |
| **Pydantic v2** guardrails on LLM output | `app/schemas.py` (`RouterDecision`, `SupplyChainImpactResponse`, `SemanticAnswer` — all `extra="forbid"`) wired in via `ChatAnthropic.with_structured_output(...)` in `app/agent.py` |
| **LangGraph ReAct loop** | `app/agent.py` — `reason → (graph_tool | vector_tool) → synthesize` |
| **Multi-model config** | `LLM_MODEL` env var; swap between `claude-opus-4-7`, `claude-sonnet-4-6`, `claude-haiku-4-5-20251001` without code changes |
| **Same base data in both stores** | `data/supply_chain.json` is the single source of truth for both seed scripts |
| **Agent reasoning traces** | LangSmith (auto-instrumented when env vars set) |
| **Token-cost monitoring** | MLflow per-run logging — see [Observability](#observability) |

---

## Observability

Two layers, both opt-in via `.env`:

### LangSmith — agent reasoning traces

Captures every step of the ReAct graph (reason → tool → synthesize) with full
inputs/outputs, latency per node, and token counts. Zero code changes — just env vars:

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=dassault-supply-chain
```

Open <https://smith.langchain.com> after a request to see the trace tree.

### MLflow — per-run cost + latency metrics

Every call to `/query` or `/compare` opens an MLflow run that logs:

| Param | Metric |
|---|---|
| `model`, `query_preview`, `endpoint`, `forced_tool`, `chosen_tool` | `input_tokens`, `output_tokens`, `total_tokens`, `llm_calls`, `cost_usd`, `total_latency_ms`, `tool_latency_ms`, `router_confidence`, `validation_ok` |

Pricing for cost calculation lives in [`app/observability.py`](app/observability.py)
(`CLAUDE_PRICING_PER_1M_TOKENS`) — currently Opus/Sonnet/Haiku 4.x.

Enable + view:

```bash
# .env
MLFLOW_ENABLED=true
MLFLOW_TRACKING_URI=file:./mlruns

# in a separate shell
mlflow ui --backend-store-uri file:./mlruns --port 5001
# → http://localhost:5001
```

Each `/compare` call produces **two** MLflow runs tagged `compare.vector` and
`compare.graph`, so you can chart cost-per-tool over time.

### Token usage is also returned inline

Every `AgentResponse` now carries a `token_usage` block (model, input/output tokens,
LLM calls, cost in USD), and `CompareResponse` adds `total_cost_usd` + `total_tokens`
— useful for the live demo without leaving the API response.

### Why both?

- **LangSmith** = *qualitative debugging.* "Why did the agent pick the wrong tool?"
- **MLflow** = *quantitative ops.* "What's our p95 latency and cost-per-query over the last 1000 runs?"

In production you'd also export MLflow metrics to Prometheus → Grafana for dashboards
and alerting (e.g. `validation_ok == 0` rate > 1% → page on-call).

---

## Scaling notes (for the presentation)

- **Neo4j**: single instance for PoC → Aura / causal cluster (read replicas) in prod; index hot props.
- **Vector store**: Chroma for PoC → Qdrant / Weaviate / pgvector in prod (filter pushdown, sharding).
- **Latency**: add a semantic cache (embed user query; cosine > 0.95 to a cached query → reuse answer).
- **Observability**: wrap LLM calls with a callback that emits `{query_id, model, tokens, cost}` → MLflow per run, Prometheus → Grafana for aggregate.
- **Reasoning traces**: LangSmith / OpenTelemetry spans per ReAct step — debug *why* the agent picked the wrong tool.
- **Schema validation as a metric**: Pydantic `ValidationError` rate becomes a paging signal — drift detection for free.
