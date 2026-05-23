from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


SupportedClaudeModel = Literal[
    "claude-opus-4-7",
    "claude-sonnet-4-6",
    "claude-haiku-4-5-20251001",
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    anthropic_api_key: SecretStr
    llm_model: SupportedClaudeModel = "claude-opus-4-7"
    llm_temperature: float | None = None
    llm_max_tokens: int = 2048

    openai_api_key: SecretStr
    embedding_model: str = "text-embedding-3-small"

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr
    neo4j_database: str = "neo4j"

    chroma_persist_dir: str = "./chroma_store"
    chroma_collection: str = "supply_chain"

    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "dassault-supply-chain"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    mlflow_enabled: bool = True
    mlflow_tracking_uri: str = "file:./mlruns"
    mlflow_experiment: str = "dassault-supply-chain"

    data_file: Path = Field(default=PROJECT_ROOT / "data" / "supply_chain.json")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
