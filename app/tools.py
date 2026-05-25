import asyncio
import json
import logging
import re
import time
from typing import Any

from app.config import get_settings
from app.llm import get_embeddings
from app.stores import get_chroma_collection, get_neo4j_driver
from app.text_to_cypher import text_to_cypher_with_retries


logger = logging.getLogger("tools")


IMPACT_CYPHER = """
MATCH (s:Supplier {name: $supplier_name})-[:SUPPLIES]->(c:Component)
OPTIONAL MATCH (c)-[:USED_IN]->(sa:SubAssembly)-[:ASSEMBLED_INTO]->(p:Product)
OPTIONAL MATCH (alt:Supplier)-[:SUPPLIES]->(c)
WHERE alt.name <> $supplier_name
RETURN c.id AS component_id,
       c.name AS component_name,
       collect(DISTINCT {
           product_id: p.id,
           product_name: p.name,
           subassembly_id: sa.id,
           subassembly_name: sa.name,
           monthly_demand_units: p.monthly_demand_units
       }) AS products,
       collect(DISTINCT {
           supplier_id: alt.id,
           supplier_name: alt.name,
           country: alt.country,
           lead_time_weeks: alt.lead_time_weeks,
           risk_rating: alt.risk_rating
       }) AS alternates
"""


SUPPLIER_LIST_CYPHER = "MATCH (s:Supplier) RETURN s.name AS name"


IMPACT_KEYWORDS = [
    "goes offline",
    "goes down",
    "disrupted",
    "disruption",
    "what happens if",
    "blast radius",
    "single point of failure",
    "products are at risk",
    "products at risk",
    "impact of",
    "if .* fails",
]


async def list_supplier_names() -> list[str]:
    driver = get_neo4j_driver()
    settings = get_settings()
    async with driver.session(database=settings.neo4j_database) as session:
        result = await session.run(SUPPLIER_LIST_CYPHER)
        return [record["name"] async for record in result]


def find_supplier_in_query(query: str, known_suppliers: list[str]) -> str | None:
    lowered = query.lower()
    for name in known_suppliers:
        if re.search(rf"\b{re.escape(name.lower())}\b", lowered):
            return name
    return None


def is_impact_query(query: str) -> bool:
    lowered = query.lower()
    return any(re.search(kw, lowered) for kw in IMPACT_KEYWORDS)


def matches_impact_pattern(query: str, suppliers: list[str]) -> str | None:
    if not is_impact_query(query):
        return None
    return find_supplier_in_query(query, suppliers)


async def run_impact_template(supplier_name: str) -> dict[str, Any]:
    settings = get_settings()
    driver = get_neo4j_driver()
    async with driver.session(database=settings.neo4j_database) as session:
        result = await session.run(IMPACT_CYPHER, supplier_name=supplier_name)
        rows = [record.data() async for record in result]

    cleaned = []
    for row in rows:
        products = [p for p in row["products"] if p["product_id"] is not None]
        alternates = [a for a in row["alternates"] if a["supplier_id"] is not None]
        cleaned.append({
            "component_id": row["component_id"],
            "component_name": row["component_name"],
            "products": products,
            "alternates": alternates,
        })

    return {
        "status": "ok",
        "mode": "template",
        "template": "supplier_impact",
        "disrupted_supplier": supplier_name,
        "components": cleaned,
    }


async def graph_tool(query: str) -> dict[str, Any]:
    started = time.perf_counter()
    suppliers = await list_supplier_names()

    template_target = matches_impact_pattern(query, suppliers)
    if template_target is not None:
        logger.info("[graph_tool] template path: supplier_impact for %s", template_target)
        result = await run_impact_template(template_target)
    else:
        logger.info("[graph_tool] dynamic path: text-to-Cypher with retries")
        run = await text_to_cypher_with_retries(query, max_retries=3)
        result = run.to_dict()
        result["mode"] = "dynamic"

    result["latency_ms"] = (time.perf_counter() - started) * 1000
    return result


async def vector_tool(query: str, k: int = 5) -> dict[str, Any]:
    started = time.perf_counter()
    embeddings_client = get_embeddings()
    collection = get_chroma_collection()
    query_vec = await embeddings_client.aembed_query(query)
    result = await asyncio.to_thread(
        collection.query,
        query_embeddings=[query_vec],
        n_results=k,
    )
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    chunks = [
        {"text": doc, "metadata": meta, "distance": dist}
        for doc, meta, dist in zip(docs, metas, distances)
    ]
    elapsed_ms = (time.perf_counter() - started) * 1000
    return {
        "status": "ok",
        "query": query,
        "chunks": chunks,
        "latency_ms": elapsed_ms,
    }


def graph_template_result_to_text(result: dict[str, Any]) -> str:
    return json.dumps(
        {
            "disrupted_supplier": result["disrupted_supplier"],
            "components": result["components"],
        },
        indent=2,
        default=str,
    )


def graph_dynamic_result_to_text(result: dict[str, Any]) -> str:
    if result.get("status") != "ok":
        return json.dumps(
            {"status": result.get("status"), "attempts": result.get("attempts", [])},
            indent=2,
            default=str,
        )
    return json.dumps(
        {"cypher": result.get("cypher", ""), "rows": result.get("rows", [])},
        indent=2,
        default=str,
    )


def graph_result_to_text(result: dict[str, Any]) -> str:
    if result.get("mode") == "template":
        return graph_template_result_to_text(result)
    return graph_dynamic_result_to_text(result)


def vector_result_to_text(result: dict[str, Any]) -> str:
    if result["status"] != "ok":
        return json.dumps(result, indent=2)
    lines = [f"[{i+1}] {c['text']}" for i, c in enumerate(result["chunks"])]
    return "\n".join(lines)
