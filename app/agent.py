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
    ScratchpadStep,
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
    is_impact_query,
    vector_result_to_text,
    vector_tool,
)


DEFAULT_MAX_ITERATIONS = 3
SCRATCHPAD_OBS_TRUNC = 1500


ROUTER_SYSTEM_PROMPT = """You are the reasoning step of a ReAct agent for a supply-chain assistant.
At each iteration you choose the NEXT action.

Available actions:
- graph_tool: Hybrid Neo4j tool. Canonical template for "if X supplier goes offline, which products
  are at risk and what are the alternates?" and text-to-Cypher fallback for any structured lookup
  (suppliers, components, sub-assemblies, products, ids, counts, BOMs, multi-hop traversals).
- vector_tool: Semantic similarity search over plain-text descriptions of supply chain entities.
  Best for fuzzy/descriptive/definitional queries.
- both_tools: Runs graph_tool AND vector_tool concurrently. Pick when one query needs both
  structured facts AND descriptive context in a single shot.
- finish: Stop tool calls and let the synthesizer write the final answer. Pick this when the
  observations in the scratchpad already contain enough facts to answer the user.

Decision rules:
1. If the scratchpad is empty (iteration 0), pick the tool best suited to the query type.
2. If a prior tool returned EMPTY / PARTIAL / WRONG-SHAPE data for what the user asked,
   pick a DIFFERENT tool that fills the specific gap. Do NOT repeat a tool that just failed
   unless your `reasoning` explicitly says what will be different this time.
3. If the scratchpad already contains the facts needed → choose `finish`.
4. When the iteration cap is reached, the runtime will force `finish` — don't worry about it.

Respond with the structured RouterDecision schema. In `reasoning`, cite exactly which gap
you are filling (or "scratchpad sufficient" if finishing). In `query_signals`, list the
lexical signals you used.
"""


SYNTHESIS_REACT_IMPACT_PROMPT = """You are a supply-chain risk analyst writing the final answer
for an impact / blast-radius query. Below is the evidence retrieved from the knowledge sources.
Produce a structured SupplyChainImpactResponse.

VOICE — IMPORTANT:
- Speak directly to the user. NEVER mention "scratchpad", "tool", "tool call", "agent",
  "iteration", "step N", or any internal machinery in the `summary` text.
- The user does not know how the answer was retrieved; they only want the answer.

CONTENT RULES:
- Use ONLY facts present in the evidence below. Do not invent ids, suppliers, products,
  lead times, countries, or risk ratings.
- For any required id you cannot find, use the literal string "unknown".
- `affected_products`: include ONLY products explicitly named as containing the disrupted
  supplier's component. If the supplier → component → sub-assembly → product chain is
  not fully established by the evidence, return [].
- `alternate_suppliers`: include ONLY suppliers explicitly named as shipping the same
  component. If none are named, return [].
- `overall_risk`:
    * "critical" if zero alternates
    * "high" if exactly one
    * "medium" if two
    * "low" if three or more
- In `summary`, write a user-facing risk summary in plain language. If parts of the chain
  could not be established, say something like "the downstream products of HA-10 could
  not be determined from the available data" — never reference internal mechanics.

Evidence retrieved:
{scratchpad}

User query: {query}
"""


SYNTHESIS_REACT_PROMPT = """You are a supply-chain assistant writing the final answer.
Below is the evidence retrieved from the knowledge sources.

VOICE — IMPORTANT:
- Speak directly to the user. NEVER mention "scratchpad", "tool", "tool call", "agent",
  "iteration", "step N", or any internal machinery in the `answer` text.
- The user does not know how the answer was retrieved; they only want the answer.
- If information is missing, say "the available data does not include..." or
  "I don't have information about..." — do NOT say "the scratchpad does not contain...".

CONTENT RULES:
- Use ONLY facts present in the evidence below. Do not invent facts.
- If the evidence does not contain enough information to answer fully, say so plainly
  in the `answer` field rather than guessing.
- In `sources`, cite which retrieval source backs each claim using neutral labels like
  "Neo4j graph", "vector store chunk 3", "BOM table" — do NOT use internal labels like
  "step 1" or "scratchpad".

Evidence retrieved:
{scratchpad}

User query: {query}
"""


class AgentState(TypedDict, total=False):
    query: str
    forced_tool: ToolName | None
    iteration: int
    max_iterations: int
    scratchpad: list[ScratchpadStep]
    router_decision: RouterDecision
    first_router_decision: RouterDecision
    tool_output: dict[str, Any]
    tool_latency_ms: float
    final_answer: SupplyChainImpactResponse | SemanticAnswer


def _graph_to_text(result: dict[str, Any]) -> str:
    if result.get("mode") == "template":
        return graph_template_result_to_text(result)
    return graph_dynamic_result_to_text(result)


def _render_observation(action: ToolName, result: dict[str, Any]) -> str:
    if action == ToolName.BOTH:
        return (
            "=== GRAPH ===\n"
            + _graph_to_text(result["graph_output"])
            + "\n=== VECTOR ===\n"
            + vector_result_to_text(result["vector_output"])
        )
    if action == ToolName.GRAPH:
        return _graph_to_text(result)
    return vector_result_to_text(result)


def _format_scratchpad_compact(steps: list[ScratchpadStep]) -> str:
    if not steps:
        return "(no prior steps)"
    lines = []
    for s in steps:
        obs = s.observation_preview
        if len(obs) > 600:
            obs = obs[:600] + "...[truncated]"
        lines.append(f"[step {s.iteration + 1}] action={s.action.value}")
        lines.append(f"  thought: {s.thought}")
        lines.append(f"  observation: {obs}")
    return "\n".join(lines)


def _format_scratchpad_full(steps: list[ScratchpadStep]) -> str:
    if not steps:
        return "(no tool steps were executed)"
    parts = []
    for s in steps:
        parts.append(f"--- Step {s.iteration + 1} (action={s.action.value}) ---")
        parts.append(f"Thought: {s.thought}")
        parts.append(f"Observation:\n{s.observation_preview}")
        parts.append("")
    return "\n".join(parts)


async def reason_node(state: AgentState) -> AgentState:
    iter_num = state.get("iteration", 0)
    max_iter = state.get("max_iterations", DEFAULT_MAX_ITERATIONS)
    scratchpad = state.get("scratchpad", [])

    logger.info("[reason] iter=%d/%d scratchpad_steps=%d", iter_num, max_iter, len(scratchpad))

    if iter_num >= max_iter:
        decision = RouterDecision(
            chosen_tool=ToolName.FINISH,
            reasoning=f"Reached max iterations ({max_iter}); synthesizing from {len(scratchpad)} step(s).",
            confidence=1.0,
            query_signals=["iteration_cap"],
        )
        logger.info("[reason] cap reached → finish")
        update: AgentState = {"router_decision": decision}
        if "first_router_decision" not in state:
            update["first_router_decision"] = decision
        return update

    if iter_num == 0 and state.get("forced_tool") is not None:
        forced = state["forced_tool"]
        decision = RouterDecision(
            chosen_tool=forced,
            reasoning=f"Iteration 0 seeded with forced tool {forced.value}; subsequent iterations are LLM-driven.",
            confidence=1.0,
            query_signals=["forced"],
        )
        logger.info("[reason] iter=0 forced=%s", forced.value)
        return {"router_decision": decision, "first_router_decision": decision}

    llm = get_chat_model().with_structured_output(RouterDecision)
    scratchpad_text = _format_scratchpad_compact(scratchpad)
    user_msg = (
        f"User query: {state['query']}\n\n"
        f"Scratchpad so far:\n{scratchpad_text}\n\n"
        f"This is iteration {iter_num} (max {max_iter}). Decide the next action."
    )
    messages = [
        SystemMessage(content=ROUTER_SYSTEM_PROMPT),
        HumanMessage(content=user_msg),
    ]
    decision: RouterDecision = await llm.ainvoke(messages)
    logger.info(
        "[reason] chose=%s conf=%.2f signals=%s",
        decision.chosen_tool.value,
        decision.confidence,
        decision.query_signals,
    )
    logger.info("[reason] why: %s", decision.reasoning)

    update = {"router_decision": decision}
    if "first_router_decision" not in state:
        update["first_router_decision"] = decision
    return update


async def graph_tool_node(state: AgentState) -> AgentState:
    iter_num = state.get("iteration", 0)
    logger.info("[graph_tool] iter=%d start", iter_num)
    result = await graph_tool(state["query"])
    logger.info(
        "[graph_tool] iter=%d end: mode=%s status=%s latency=%.0fms",
        iter_num,
        result.get("mode"),
        result.get("status"),
        result["latency_ms"],
    )
    step = ScratchpadStep(
        iteration=iter_num,
        thought=state["router_decision"].reasoning,
        action=ToolName.GRAPH,
        observation_preview=_render_observation(ToolName.GRAPH, result)[:SCRATCHPAD_OBS_TRUNC],
        tool_latency_ms=result["latency_ms"],
    )
    return {
        "tool_output": result,
        "tool_latency_ms": result["latency_ms"],
        "scratchpad": list(state.get("scratchpad", [])) + [step],
        "iteration": iter_num + 1,
    }


async def vector_tool_node(state: AgentState) -> AgentState:
    iter_num = state.get("iteration", 0)
    logger.info("[vector_tool] iter=%d start", iter_num)
    result = await vector_tool(state["query"])
    logger.info(
        "[vector_tool] iter=%d end: chunks=%d latency=%.0fms",
        iter_num,
        len(result.get("chunks", [])),
        result["latency_ms"],
    )
    step = ScratchpadStep(
        iteration=iter_num,
        thought=state["router_decision"].reasoning,
        action=ToolName.VECTOR,
        observation_preview=_render_observation(ToolName.VECTOR, result)[:SCRATCHPAD_OBS_TRUNC],
        tool_latency_ms=result["latency_ms"],
    )
    return {
        "tool_output": result,
        "tool_latency_ms": result["latency_ms"],
        "scratchpad": list(state.get("scratchpad", [])) + [step],
        "iteration": iter_num + 1,
    }


async def both_tools_node(state: AgentState) -> AgentState:
    import asyncio
    iter_num = state.get("iteration", 0)
    logger.info("[both_tools] iter=%d start: graph + vector concurrently", iter_num)
    started = time.perf_counter()
    graph_result, vector_result = await asyncio.gather(
        graph_tool(state["query"]),
        vector_tool(state["query"]),
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    logger.info(
        "[both_tools] iter=%d end: graph=%.0fms vector=%.0fms wall=%.0fms",
        iter_num,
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
    step = ScratchpadStep(
        iteration=iter_num,
        thought=state["router_decision"].reasoning,
        action=ToolName.BOTH,
        observation_preview=_render_observation(ToolName.BOTH, combined)[:SCRATCHPAD_OBS_TRUNC],
        tool_latency_ms=elapsed_ms,
    )
    return {
        "tool_output": combined,
        "tool_latency_ms": elapsed_ms,
        "scratchpad": list(state.get("scratchpad", [])) + [step],
        "iteration": iter_num + 1,
    }


async def synthesize_node(state: AgentState) -> AgentState:
    scratchpad = state.get("scratchpad", [])
    impact = is_impact_query(state["query"])
    logger.info("[synthesize] start: steps=%d impact=%s", len(scratchpad), impact)

    scratchpad_text = _format_scratchpad_full(scratchpad)

    if impact:
        llm = get_chat_model().with_structured_output(SupplyChainImpactResponse)
        prompt = SYNTHESIS_REACT_IMPACT_PROMPT.format(
            scratchpad=scratchpad_text,
            query=state["query"],
        )
    else:
        llm = get_chat_model().with_structured_output(SemanticAnswer)
        prompt = SYNTHESIS_REACT_PROMPT.format(
            scratchpad=scratchpad_text,
            query=state["query"],
        )
    final = await llm.ainvoke([HumanMessage(content=prompt)])
    logger.info("[synthesize] end: answer_type=%s", getattr(final, "answer_type", "?"))
    return {"final_answer": final}


def route_after_reason(state: AgentState) -> str:
    chosen = state["router_decision"].chosen_tool
    if chosen == ToolName.FINISH:
        return "synthesize"
    return chosen.value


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
            "synthesize": "synthesize",
        },
    )
    graph.add_edge("graph_tool", "reason")
    graph.add_edge("vector_tool", "reason")
    graph.add_edge("both_tools", "reason")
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
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> AgentResponse:
    settings = get_settings()
    callback = TokenCostCallback(model=settings.llm_model)
    started = time.perf_counter()
    agent = get_agent()
    state: AgentState = {
        "query": query,
        "forced_tool": forced_tool,
        "iteration": 0,
        "max_iterations": max_iterations,
        "scratchpad": [],
    }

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

        scratchpad: list[ScratchpadStep] = final_state.get("scratchpad", [])
        iterations = final_state.get("iteration", 0)
        first_router = final_state.get("first_router_decision") or final_state["router_decision"]
        final_router = final_state["router_decision"]
        finish_reasoning = (
            final_router.reasoning if final_router.chosen_tool == ToolName.FINISH else None
        )

        if scratchpad:
            last = scratchpad[-1]
            tool_exec = ToolExecutionRecord(
                tool=last.action,
                latency_ms=last.tool_latency_ms,
                raw_result_preview=last.observation_preview[:2000],
            )
        else:
            tool_exec = ToolExecutionRecord(
                tool=ToolName.FINISH,
                latency_ms=0.0,
                raw_result_preview="(no tool steps executed)",
            )

        total_tool_latency_ms = sum(s.tool_latency_ms for s in scratchpad)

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
            router=first_router,
            tool_execution=tool_exec,
            scratchpad=scratchpad,
            iterations=iterations,
            finish_reasoning=finish_reasoning,
            final_answer=final_state["final_answer"],
            total_latency_ms=elapsed_ms,
            token_usage=token_usage,
        )

        log_agent_metrics(
            usage=callback.usage,
            total_latency_ms=elapsed_ms,
            tool_latency_ms=total_tool_latency_ms,
            chosen_tool=first_router.chosen_tool.value,
            router_confidence=first_router.confidence,
            validation_ok=True,
        )
        return response
