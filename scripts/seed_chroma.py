import asyncio
import json
import logging
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import get_settings
from app.llm import get_embeddings


logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)
logging.getLogger("chromadb.telemetry.product").setLevel(logging.CRITICAL)
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)


def load_dataset(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def supplier_chunk(s: dict) -> str:
    role = "primary" if s["is_primary"] else "alternate (backup)"
    components = ", ".join(s["supplies_components"])
    return (
        f"Supplier {s['name']} (ID {s['id']}) is a Tier-{s['tier']} {role} supplier "
        f"based in {s['country']}. Lead time is {s['lead_time_weeks']} weeks. "
        f"Risk rating: {s['risk_rating']}. Supplies components: {components}."
    )


def component_chunk(c: dict) -> str:
    used_in = ", ".join(c["used_in_subassemblies"])
    return (
        f"Component {c['name']} (ID {c['id']}) is made of {c['material']}. "
        f"Unit cost is ${c['unit_cost_usd']}. "
        f"Used in sub-assemblies: {used_in}."
    )


def subassembly_chunk(sa: dict) -> str:
    into = ", ".join(sa["assembled_into_products"])
    return (
        f"Sub-assembly {sa['name']} (ID {sa['id']}) is integrated into the following "
        f"final products: {into}."
    )


def product_chunk(p: dict) -> str:
    return (
        f"Final product {p['name']} (ID {p['id']}) is part of the {p['program']} program. "
        f"Monthly demand: {p['monthly_demand_units']} units."
    )


def build_chunks(data: dict) -> list[dict]:
    chunks: list[dict] = []
    for s in data["suppliers"]:
        chunks.append({
            "id": f"supplier::{s['id']}",
            "text": supplier_chunk(s),
            "metadata": {"type": "supplier", "entity_id": s["id"], "name": s["name"]},
        })
    for c in data["components"]:
        chunks.append({
            "id": f"component::{c['id']}",
            "text": component_chunk(c),
            "metadata": {"type": "component", "entity_id": c["id"], "name": c["name"]},
        })
    for sa in data["subassemblies"]:
        chunks.append({
            "id": f"subassembly::{sa['id']}",
            "text": subassembly_chunk(sa),
            "metadata": {"type": "subassembly", "entity_id": sa["id"], "name": sa["name"]},
        })
    for p in data["products"]:
        chunks.append({
            "id": f"product::{p['id']}",
            "text": product_chunk(p),
            "metadata": {"type": "product", "entity_id": p["id"], "name": p["name"]},
        })
    return chunks


async def embed_texts(texts: list[str]) -> list[list[float]]:
    embeddings_client = get_embeddings()
    return await embeddings_client.aembed_documents(texts)


async def seed() -> None:
    settings = get_settings()
    data = load_dataset(settings.data_file)
    chunks = build_chunks(data)

    client = chromadb.PersistentClient(
        path=settings.chroma_persist_dir,
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    if settings.chroma_collection in [c.name for c in client.list_collections()]:
        client.delete_collection(settings.chroma_collection)
    collection = client.create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )

    texts = [c["text"] for c in chunks]
    vectors = await embed_texts(texts)

    collection.add(
        ids=[c["id"] for c in chunks],
        documents=texts,
        metadatas=[c["metadata"] for c in chunks],
        embeddings=vectors,
    )
    print(f"Chroma seed complete: {len(chunks)} chunks embedded into '{settings.chroma_collection}'")


if __name__ == "__main__":
    asyncio.run(seed())
