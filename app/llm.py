from functools import lru_cache

from langchain_anthropic import ChatAnthropic
from langchain_openai import OpenAIEmbeddings

from app.config import get_settings


@lru_cache(maxsize=4)
def get_chat_model(model_override: str | None = None) -> ChatAnthropic:
    settings = get_settings()
    kwargs: dict = {
        "model": model_override or settings.llm_model,
        "max_tokens": settings.llm_max_tokens,
        "api_key": settings.anthropic_api_key.get_secret_value(),
        "timeout": 60,
    }
    if settings.llm_temperature is not None:
        kwargs["temperature"] = settings.llm_temperature
    return ChatAnthropic(**kwargs)


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    settings = get_settings()
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key.get_secret_value(),
    )
