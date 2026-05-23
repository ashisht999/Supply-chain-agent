import asyncio
import logging
import time
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError


logger = logging.getLogger("agent")

from app.config import get_settings
from app.llm import get_chat_model
from app.observability import (
    TokenCostCallback,
    log_agent_metrics,
    log_validation_error,
    mlflow_agent_run,
)
from app.schemas import (
    AgentResponse,
    RouterDecision,
    SemanticAnswer,
    SupplyChainImpactResponse,
    TokenUsageRecord,
    ToolExecutionRecord,
    ToolName,
)
from app.tools import (
    graph_dynamic_result_to_text,
    graph_template_result_to_text,
    graph_tool,
    vector_result_to_text,
    vector_tool,
)


ROUTER_SYSTEM_PROMPT = """You are an autonomous routing agent for a supply chain assistant.
You must decide which tool to call: `graph_tool`, `vector_tool`, or `both_tools`.

Tools:
- graph_tool: Hybrid Neo4j tool. Has a canonical template for "if X supplier goes
  offline, which products are at risk and what are the alternates?" — used when the
  query mentions both a supplier name and impact keywords. For ANY other structured
  question about suppliers / components / sub-assemblies / products / their counts,
  ids, properties, lookups, BOMs, or relationships, it falls back to text-to-Cypher
  with retries. USE THIS for: "which suppliers ship X", "what's in product Y",
  "list components by material", "what's the lead time for X", "count suppliers in
  country Z", any impact / blast-radius / alternate-supplier question, or any
  multi-hop traversal.
- vector_tool: Semantic similarity search over plain-text descriptions of supply
  chain entities. USE THIS when the query is fuzzy/descriptive/definitional and does
  not need exact relationships or counts. Signals: "tell me about", "describe",
  "what kind of material is typically used for", "general info on".
- both_tools: Runs graph_tool AND vector_tool concurrently and combines their
  results. USE THIS when the query needs BOTH precise structured facts AND
  descriptive context. Example signals: "tell me about X AND list suppliers",
  "explain X and show its relationships", "give me background and the BOM".

Decision rule:
1. If the query is purely structured/lookup/impact → graph_tool.
2. If the query is purely descriptive/fuzzy → vector_tool.
3. If the query clearly asks for both (descriptive context AND structured facts) → both_tools.

Respond with the structured RouterDecision schema. Be specific in `reasoning` (cite which
phrase in the query triggered the choice) and list the lexical signals in `query_signals`.
"""

SYNTHESIS_GRAPH_TEMPLATE_PROMPT = """You are a supply-chain risk analyst. Build a structured impact
analysis from the graph tool result below. Every fact MUST come from the graph result;
do not invent suppliers, components, products, lead times, or risk ratings.

Use risk levels: low, medium, high, critical.
- "critical" if there are zero alternate suppliers
- "high" if exactly one alternate exists
- "medium" if two alternates exist
- "low" if three or more alternates exist

Graph tool result (JSON):
{tool_output}

User query: {query}
"""


SYNTHESIS_GRAPH_DYNAMIC_PROMPT = """You are a supply-chain assistant. The user's question
was answered by a dynamically generated Cypher query against Neo4j. Use ONLY the rows
returned to compose your answer; do not invent facts.

Cypher executed and rows returned (JSON):
{tool_output}

User query: {query}

Give a clear natural-language answer in the `answer` field. In `sources`, cite which
columns from the result you used (e.g., "supplier.name", "supplier.lead_time_weeks").
If the query failed after retries, state that you could not answer and suggest a
reformulation.
"""


SYNTHESIS_VECTOR_PROMPT = """You are a supply-chain assistant. Answer the user's query using
ONLY the retrieved chunks below. If the chunks do not contain enough information to answer
fully, say so explicitly in the answer field rather than guessing.

Retrieved chunks:
{tool_output}

User query: {query}

Cite which chunk indices you used in the `sources` field (e.g., "chunk 1", "chunk 3").
"""


SYNTHESIS_BOTH_PROMPT = """You have results from BOTH a graph query (structured facts from
Neo4j) and a semantic search (descriptive chunks from a vector store). Combine them into a
single coherent answer. Use the graph results for precise facts (suppliers, lead times,
ids, counts, relationships) and the vector chunks for context and descriptions.

Do not invent facts. If something is not in either result, say so.

Graph tool result:
{graph}

Vector tool chunks:
{vector}

User query: {query}

In `sources`, list which sources you used — graph fields (e.g., "graph.supplier.name")
and chunk indices (e.g., "vector.chunk 2").
"""


class AgentState(TypedDict, total=False):
    query: str
    forced_tool: ToolName | None
    router_decision: RouterDecision
    tool_output: dict[str, Any]
    tool_latency_ms: float
    final_answer: SupplyChainImpactResponse | SemanticAnswer


async def reason_node(state: AgentState) -> AgentState:
    logger.info("[reason] start: %s", state["query"][:100])
    if state.get("forced_tool") is not None:
        forced = state["forced_tool"]
        decision = RouterDecision(
            chosen_tool=forced,
            reasoning=f"Tool was forced to {forced.value} by the caller for head-to-head comparison.",
            confidence=1.0,
            query_signals=["forced"],
        )
        logger.info("[reason] end: forced=%s", forced.value)
        return {"router_decision": decision}

    llm = get_chat_model().with_structured_output(RouterDecision)
    messages = [
        SystemMessage(content=ROUTER_SYSTEM_PROMPT),
        HumanMessage(content=f"User query: {state['query']}"),
    ]
    decision: RouterDecision = await llm.ainvoke(messages)
    logger.info(
        "[reason] end: chose=%s confidence=%.2f signals=%s",
        decision.chosen_tool.value,
        decision.confidence,
        decision.query_signals,
    )
    logger.info("[reason] why (from LLM): %s", decision.reasoning)
    return {"router_decision": decision}


async def graph_tool_node(state: AgentState) -> AgentState:
    logger.info("[graph_tool] start")
    result = await graph_tool(state["query"])
    logger.info(
        "[graph_tool] end: mode=%s status=%s latency=%.0fms",
        result.get("mode"),
        result.get("status"),
        result["latency_ms"],
    )
    return {"tool_output": result, "tool_latency_ms": result["latency_ms"]}


async def vector_tool_node(state: AgentState) -> AgentState:
    logger.info("[vector_tool] start")
    result = await vector_tool(state["query"])
    logger.info(
        "[vector_tool] end: chunks=%d latency=%.0fms",
        len(result.get("chunks", [])),
        result["latency_ms"],
    )
    return {"tool_output": result, "tool_latency_ms": result["latency_ms"]}


async def both_tools_node(state: AgentState) -> AgentState:
    logger.info("[both_tools] start: graph + vector concurrently (asyncio.gather)")
    started = time.perf_counter()
    graph_result, vector_result = await asyncio.gather(
        graph_tool(state["query"]),
        vector_tool(state["query"]),
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    logger.info(
        "[both_tools] end: graph=%.0fms vector=%.0fms wall=%.0fms",
        graph_result["latency_ms"],
        vector_result["latency_ms"],
        elapsed_ms,
    )
    combined = {
        "status": "ok",
        "mode": "both",
        "graph_output": graph_result,
        "vector_output": vector_result,
    }
    return {"tool_output": combined, "tool_latency_ms": elapsed_ms}


async def synthesize_node(state: AgentState) -> AgentState:
    logger.info("[synthesize] start: tool=%s mode=%s",
                state["router_decision"].chosen_tool.value,
                state["tool_output"].get("mode", "n/a"))
    tool = state["router_decision"].chosen_tool
    tool_output = state["tool_output"]

    if tool == ToolName.GRAPH and tool_output.get("mode") == "template":
        llm = get_chat_model().with_structured_output(SupplyChainImpactResponse)
        prompt = SYNTHESIS_GRAPH_TEMPLATE_PROMPT.format(
            tool_output=graph_template_result_to_text(tool_output),
            query=state["query"],
        )
    elif tool == ToolName.GRAPH:
        llm = get_chat_model().with_structured_output(SemanticAnswer)
        prompt = SYNTHESIS_GRAPH_DYNAMIC_PROMPT.format(
            tool_output=graph_dynamic_result_to_text(tool_output),
            query=state["query"],
        )
    elif tool == ToolName.BOTH:
        llm = get_chat_model().with_structured_output(SemanticAnswer)
        prompt = SYNTHESIS_BOTH_PROMPT.format(
            graph=_graph_to_text(tool_output["graph_output"]),
            vector=vector_result_to_text(tool_output["vector_output"]),
            query=state["query"],
        )
    else:
        llm = get_chat_model().with_structured_output(SemanticAnswer)
        prompt = SYNTHESIS_VECTOR_PROMPT.format(
            tool_output=vector_result_to_text(state["tool_output"]),
            query=state["query"],
        )
    final = await llm.ainvoke([HumanMessage(content=prompt)])
    logger.info("[synthesize] end: answer_type=%s", getattr(final, "answer_type", "?"))
    return {"final_answer": final}


def _graph_to_text(result: dict[str, Any]) -> str:
    if result.get("mode") == "template":
        return graph_template_result_to_text(result)
    return graph_dynamic_result_to_text(result)


def route_after_reason(state: AgentState) -> str:
    return state["router_decision"].chosen_tool.value


def build_agent_graph():
    graph = StateGraph(AgentState)
    graph.add_node("reason", reason_node)
    graph.add_node("graph_tool", graph_tool_node)
    graph.add_node("vector_tool", vector_tool_node)
    graph.add_node("both_tools", both_tools_node)
    graph.add_node("synthesize", synthesize_node)

    graph.add_edge(START, "reason")
    graph.add_conditional_edges(
        "reason",
        route_after_reason,
        {
            "graph_tool": "graph_tool",
            "vector_tool": "vector_tool",
            "both_tools": "both_tools",
        },
    )
    graph.add_edge("graph_tool", "synthesize")
    graph.add_edge("vector_tool", "synthesize")
    graph.add_edge("both_tools", "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile()


_AGENT = None


def get_agent():
    global _AGENT
    if _AGENT is None:
        _AGENT = build_agent_graph()
    return _AGENT


async def run_agent(
    query: str,
    forced_tool: ToolName | None = None,
    endpoint: str = "query",
) -> AgentResponse:
    settings = get_settings()
    callback = TokenCostCallback(model=settings.llm_model)
    started = time.perf_counter()
    agent = get_agent()
    state: AgentState = {"query": query, "forced_tool": forced_tool}

    with mlflow_agent_run(
        query=query,
        model=settings.llm_model,
        forced_tool=forced_tool.value if forced_tool else None,
        endpoint=endpoint,
    ):
        try:
            final_state = await agent.ainvoke(
                state,
                config={"callbacks": [callback]},
            )
        except ValidationError as exc:
            log_validation_error(str(exc))
            raise

        elapsed_ms = (time.perf_counter() - started) * 1000

        tool_output = final_state["tool_output"]
        chosen = final_state["router_decision"].chosen_tool
        if chosen == ToolName.GRAPH and tool_output.get("mode") == "template":
            preview = graph_template_result_to_text(tool_output)
        elif chosen == ToolName.GRAPH:
            preview = graph_dynamic_result_to_text(tool_output)
        elif chosen == ToolName.BOTH:
            preview = (
                "=== GRAPH OUTPUT ===\n"
                + _graph_to_text(tool_output["graph_output"])
                + "\n\n=== VECTOR OUTPUT ===\n"
                + vector_result_to_text(tool_output["vector_output"])
            )
        else:
            preview = vector_result_to_text(tool_output)

        token_usage = TokenUsageRecord(
            model=callback.usage.model,
            input_tokens=callback.usage.input_tokens,
            output_tokens=callback.usage.output_tokens,
            total_tokens=callback.usage.total_tokens,
            llm_calls=callback.usage.llm_calls,
            cost_usd=callback.usage.cost_usd,
        )

        response = AgentResponse(
            query=query,
            router=final_state["router_decision"],
            tool_execution=ToolExecutionRecord(
                tool=final_state["router_decision"].chosen_tool,
                latency_ms=final_state["tool_latency_ms"],
                raw_result_preview=preview[:2000],
            ),
            final_answer=final_state["final_answer"],
            total_latency_ms=elapsed_ms,
            token_usage=token_usage,
        )

        log_agent_metrics(
            usage=callback.usage,
            total_latency_ms=elapsed_ms,
            tool_latency_ms=final_state["tool_latency_ms"],
            chosen_tool=final_state["router_decision"].chosen_tool.value,
            router_confidence=final_state["router_decision"].confidence,
            validation_ok=True,
        )
        return response
