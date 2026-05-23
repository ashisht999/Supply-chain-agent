import asyncio
import json
from pathlib import Path

from neo4j import AsyncGraphDatabase

from app.config import get_settings


CONSTRAINTS = [
    "CREATE CONSTRAINT supplier_id IF NOT EXISTS FOR (s:Supplier) REQUIRE s.id IS UNIQUE",
    "CREATE CONSTRAINT component_id IF NOT EXISTS FOR (c:Component) REQUIRE c.id IS UNIQUE",
    "CREATE CONSTRAINT subassembly_id IF NOT EXISTS FOR (sa:SubAssembly) REQUIRE sa.id IS UNIQUE",
    "CREATE CONSTRAINT product_id IF NOT EXISTS FOR (p:Product) REQUIRE p.id IS UNIQUE",
]


def load_dataset(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


async def wipe_graph(session) -> None:
    await session.run("MATCH (n) DETACH DELETE n")


async def apply_constraints(session) -> None:
    for stmt in CONSTRAINTS:
        await session.run(stmt)


async def create_suppliers(session, suppliers: list[dict]) -> None:
    query = """
    UNWIND $rows AS row
    MERGE (s:Supplier {id: row.id})
    SET s.name = row.name,
        s.country = row.country,
        s.tier = row.tier,
        s.lead_time_weeks = row.lead_time_weeks,
        s.risk_rating = row.risk_rating,
        s.is_primary = row.is_primary
    """
    await session.run(query, rows=suppliers)


async def create_components(session, components: list[dict]) -> None:
    query = """
    UNWIND $rows AS row
    MERGE (c:Component {id: row.id})
    SET c.name = row.name,
        c.material = row.material,
        c.unit_cost_usd = row.unit_cost_usd
    """
    await session.run(query, rows=components)


async def create_subassemblies(session, subs: list[dict]) -> None:
    query = """
    UNWIND $rows AS row
    MERGE (sa:SubAssembly {id: row.id})
    SET sa.name = row.name
    """
    await session.run(query, rows=subs)


async def create_products(session, products: list[dict]) -> None:
    query = """
    UNWIND $rows AS row
    MERGE (p:Product {id: row.id})
    SET p.name = row.name,
        p.program = row.program,
        p.monthly_demand_units = row.monthly_demand_units
    """
    await session.run(query, rows=products)


async def link_supplier_supplies_component(session, suppliers: list[dict]) -> None:
    edges = [
        {"supplier_id": s["id"], "component_id": comp_id, "is_primary": s["is_primary"]}
        for s in suppliers
        for comp_id in s["supplies_components"]
    ]
    query = """
    UNWIND $rows AS row
    MATCH (s:Supplier {id: row.supplier_id})
    MATCH (c:Component {id: row.component_id})
    MERGE (s)-[r:SUPPLIES]->(c)
    SET r.is_primary = row.is_primary
    """
    await session.run(query, rows=edges)


async def link_component_used_in_subassembly(session, components: list[dict]) -> None:
    edges = [
        {"component_id": c["id"], "subassembly_id": sa_id}
        for c in components
        for sa_id in c["used_in_subassemblies"]
    ]
    query = """
    UNWIND $rows AS row
    MATCH (c:Component {id: row.component_id})
    MATCH (sa:SubAssembly {id: row.subassembly_id})
    MERGE (c)-[:USED_IN]->(sa)
    """
    await session.run(query, rows=edges)


async def link_subassembly_assembled_into_product(session, subs: list[dict]) -> None:
    edges = [
        {"subassembly_id": sa["id"], "product_id": p_id}
        for sa in subs
        for p_id in sa["assembled_into_products"]
    ]
    query = """
    UNWIND $rows AS row
    MATCH (sa:SubAssembly {id: row.subassembly_id})
    MATCH (p:Product {id: row.product_id})
    MERGE (sa)-[:ASSEMBLED_INTO]->(p)
    """
    await session.run(query, rows=edges)


async def link_alternates(session, suppliers: list[dict]) -> None:
    by_component: dict[str, list[dict]] = {}
    for s in suppliers:
        for c in s["supplies_components"]:
            by_component.setdefault(c, []).append(s)
    edges = []
    for sup_list in by_component.values():
        for a in sup_list:
            for b in sup_list:
                if a["id"] != b["id"]:
                    edges.append({"a": a["id"], "b": b["id"]})
    if not edges:
        return
    query = """
    UNWIND $rows AS row
    MATCH (a:Supplier {id: row.a})
    MATCH (b:Supplier {id: row.b})
    MERGE (a)-[:ALTERNATE_FOR]->(b)
    """
    await session.run(query, rows=edges)


async def seed() -> None:
    settings = get_settings()
    data = load_dataset(settings.data_file)
    driver = AsyncGraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
    )
    try:
        async with driver.session(database=settings.neo4j_database) as session:
            await apply_constraints(session)
            await wipe_graph(session)
            await create_suppliers(session, data["suppliers"])
            await create_components(session, data["components"])
            await create_subassemblies(session, data["subassemblies"])
            await create_products(session, data["products"])
            await link_supplier_supplies_component(session, data["suppliers"])
            await link_component_used_in_subassembly(session, data["components"])
            await link_subassembly_assembled_into_product(session, data["subassemblies"])
            await link_alternates(session, data["suppliers"])
            counts = await session.run(
                "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n ORDER BY label"
            )
            print("Neo4j seed complete:")
            async for record in counts:
                print(f"  {record['label']}: {record['n']}")
    finally:
        await driver.close()


if __name__ == "__main__":
    asyncio.run(seed())
