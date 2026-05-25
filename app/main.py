import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.agent import run_agent
from app.config import get_settings
from app.observability import configure_observability, observability_status
from app.schemas import AgentResponse, CompareResponse, ToolName
from app.stores import close_neo4j_driver, get_chroma_collection, get_neo4j_driver


logger = logging.getLogger("supply_chain")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    observability = configure_observability()
    get_neo4j_driver()
    get_chroma_collection()
    logger.info(
        "Application started; model=%s observability=%s",
        settings.llm_model,
        observability,
    )
    yield
    await close_neo4j_driver()


app = FastAPI(
    title="SkyLine Aerospace — Supply Chain GraphRAG vs Vector RAG",
    version="0.1.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    forced_tool: ToolName | None = None
    react: bool = Field(
        default=False,
        description="True = full ReAct loop (max 3 iters, can switch tools). False = one-shot (forced_tool or LLM picks once).",
    )


class CompareRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    react: bool = Field(
        default=False,
        description="True = each side runs full ReAct from its starting tool. False = one-shot per side.",
    )


@app.get("/health")
async def health() -> dict[str, object]:
    settings = get_settings()
    driver = get_neo4j_driver()
    try:
        async with driver.session(database=settings.neo4j_database) as session:
            await session.run("RETURN 1")
        neo4j_ok = True
    except Exception as exc:
        logger.exception("neo4j health check failed: %s", exc)
        neo4j_ok = False
    try:
        collection = get_chroma_collection()
        chroma_count = collection.count()
        chroma_ok = chroma_count > 0
    except Exception as exc:
        logger.exception("chroma health check failed: %s", exc)
        chroma_ok = False
    return {
        "status": "ok" if (neo4j_ok and chroma_ok) else "degraded",
        "neo4j": "ok" if neo4j_ok else "fail",
        "chroma": "ok" if chroma_ok else "fail",
        "llm_model": settings.llm_model,
        "observability": observability_status(),
    }


@app.post("/query", response_model=AgentResponse)
async def query(req: QueryRequest) -> AgentResponse:
    try:
        return await run_agent(
            req.query,
            forced_tool=req.forced_tool,
            endpoint="query",
            max_iterations=3 if req.react else 1,
        )
    except Exception as exc:
        logger.exception("agent run failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/compare", response_model=CompareResponse)
async def compare(req: CompareRequest) -> CompareResponse:
    max_iter = 3 if req.react else 1
    try:
        vector_result, graph_result = await asyncio.gather(
            run_agent(
                req.query,
                forced_tool=ToolName.VECTOR,
                endpoint="compare.vector",
                max_iterations=max_iter,
            ),
            run_agent(
                req.query,
                forced_tool=ToolName.GRAPH,
                endpoint="compare.graph",
                max_iterations=max_iter,
            ),
        )
    except Exception as exc:
        logger.exception("comparison failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    verdict = build_verdict(vector_result, graph_result, react=req.react)
    return CompareResponse(
        query=req.query,
        vector_pipeline=vector_result,
        graph_pipeline=graph_result,
        verdict=verdict,
        total_cost_usd=vector_result.token_usage.cost_usd + graph_result.token_usage.cost_usd,
        total_tokens=vector_result.token_usage.total_tokens + graph_result.token_usage.total_tokens,
    )


def _tool_sequence(result: AgentResponse) -> str:
    if not result.scratchpad:
        return "(no tool steps)"
    return " → ".join(step.action.value for step in result.scratchpad)


def build_verdict(
    vector_result: AgentResponse,
    graph_result: AgentResponse,
    react: bool,
) -> str:
    mode = "ReAct (loop)" if react else "one-shot (forced tool only)"
    g_seq = _tool_sequence(graph_result)
    v_seq = _tool_sequence(vector_result)
    g_iters = graph_result.iterations
    v_iters = vector_result.iterations

    graph_ok = graph_result.final_answer.answer_type == "impact_analysis"
    vector_ok = vector_result.final_answer.answer_type == "impact_analysis"

    if graph_ok and vector_ok:
        g_products = len(graph_result.final_answer.affected_products)
        g_alts = len(graph_result.final_answer.alternate_suppliers)
        v_products = len(vector_result.final_answer.affected_products)
        v_alts = len(vector_result.final_answer.alternate_suppliers)
        tail = (
            "Differences in iteration count and tool sequence show whether the starting "
            "choice mattered and whether the agent recovered from a weak first pick."
            if react
            else "Both pipelines ran exactly one tool — pure GraphRAG vs Vector RAG comparison."
        )
        return (
            f"Mode={mode}. Head-to-head impact analysis. "
            f"Graph-start: {g_iters} iter(s) [{g_seq}] — {g_products} affected products, "
            f"{g_alts} alternate(s), risk={graph_result.final_answer.overall_risk.value}, "
            f"{graph_result.total_latency_ms:.0f}ms, ${graph_result.token_usage.cost_usd:.4f}. "
            f"Vector-start: {v_iters} iter(s) [{v_seq}] — {v_products} affected products, "
            f"{v_alts} alternate(s), risk={vector_result.final_answer.overall_risk.value}, "
            f"{vector_result.total_latency_ms:.0f}ms, ${vector_result.token_usage.cost_usd:.4f}. "
            f"{tail}"
        )
    if graph_ok:
        n_products = len(graph_result.final_answer.affected_products)
        n_alts = len(graph_result.final_answer.alternate_suppliers)
        return (
            f"Mode={mode}. "
            f"Graph-start [{g_seq}, {g_iters} iter(s)] returned a structured impact analysis with "
            f"{n_products} affected products and {n_alts} alternate(s) in "
            f"{graph_result.total_latency_ms:.0f}ms (${graph_result.token_usage.cost_usd:.4f}). "
            f"Vector-start [{v_seq}, {v_iters} iter(s)] returned a semantic answer in "
            f"{vector_result.total_latency_ms:.0f}ms (${vector_result.token_usage.cost_usd:.4f}); "
            f"review the answer text for whether the multi-hop chain was reconstructed."
        )
    return (
        f"Mode={mode}. Both pipelines completed. "
        f"Graph-start: [{g_seq}, {g_iters} iter(s)]. "
        f"Vector-start: [{v_seq}, {v_iters} iter(s)]. See individual answers."
    )
