import logging
from functools import lru_cache

import chromadb
from chromadb.config import Settings as ChromaSettings
from neo4j import AsyncGraphDatabase, AsyncDriver

from app.config import get_settings


logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)
logging.getLogger("chromadb.telemetry.product").setLevel(logging.CRITICAL)
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)


@lru_cache(maxsize=1)
def get_neo4j_driver() -> AsyncDriver:
    settings = get_settings()
    return AsyncGraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
        max_connection_pool_size=20,
    )


@lru_cache(maxsize=1)
def get_chroma_collection():
    settings = get_settings()
    client = chromadb.PersistentClient(
        path=settings.chroma_persist_dir,
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    return client.get_collection(settings.chroma_collection)


async def close_neo4j_driver() -> None:
    driver = get_neo4j_driver()
    await driver.close()
    get_neo4j_driver.cache_clear()
