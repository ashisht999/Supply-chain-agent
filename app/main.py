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


class CompareRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)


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
        return await run_agent(req.query, forced_tool=req.forced_tool, endpoint="query")
    except Exception as exc:
        logger.exception("agent run failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/compare", response_model=CompareResponse)
async def compare(req: CompareRequest) -> CompareResponse:
    try:
        vector_result, graph_result = await asyncio.gather(
            run_agent(req.query, forced_tool=ToolName.VECTOR, endpoint="compare.vector"),
            run_agent(req.query, forced_tool=ToolName.GRAPH, endpoint="compare.graph"),
        )
    except Exception as exc:
        logger.exception("comparison failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    verdict = build_verdict(vector_result, graph_result)
    return CompareResponse(
        query=req.query,
        vector_pipeline=vector_result,
        graph_pipeline=graph_result,
        verdict=verdict,
        total_cost_usd=vector_result.token_usage.cost_usd + graph_result.token_usage.cost_usd,
        total_tokens=vector_result.token_usage.total_tokens + graph_result.token_usage.total_tokens,
    )


def build_verdict(vector_result: AgentResponse, graph_result: AgentResponse) -> str:
    graph_ok = graph_result.final_answer.answer_type == "impact_analysis"
    if graph_ok:
        n_products = len(graph_result.final_answer.affected_products)
        n_alts = len(graph_result.final_answer.alternate_suppliers)
        return (
            f"GraphRAG returned a structured impact analysis with {n_products} affected products "
            f"and {n_alts} alternate supplier(s) — traversed in {graph_result.tool_execution.latency_ms:.0f}ms "
            f"(cost ${graph_result.token_usage.cost_usd:.4f}). "
            f"Vector RAG returned a semantic answer assembled from top-5 chunks in "
            f"{vector_result.tool_execution.latency_ms:.0f}ms (cost ${vector_result.token_usage.cost_usd:.4f}); "
            f"review the answer text to see whether the multi-hop chain was fully reconstructed."
        )
    return "Both pipelines completed; see individual answers."
