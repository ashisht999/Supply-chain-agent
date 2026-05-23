import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from app.config import get_settings


logger = logging.getLogger("observability")


CLAUDE_PRICING_PER_1M_TOKENS: dict[str, tuple[float, float]] = {
    "claude-opus-4-7": (15.0, 75.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5-20251001": (0.80, 4.0),
}


def compute_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = CLAUDE_PRICING_PER_1M_TOKENS.get(model, (0.0, 0.0))
    return (input_tokens / 1_000_000) * in_price + (output_tokens / 1_000_000) * out_price


@dataclass
class TokenUsage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    per_call: list[dict[str, int]] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost_usd(self) -> float:
        return compute_cost_usd(self.model, self.input_tokens, self.output_tokens)


class TokenCostCallback(BaseCallbackHandler):
    def __init__(self, model: str) -> None:
        self.usage = TokenUsage(model=model)

    def _extract_usage(self, response: LLMResult) -> tuple[int, int]:
        llm_output = response.llm_output or {}
        usage = llm_output.get("usage") or llm_output.get("token_usage") or {}
        in_t = usage.get("input_tokens") or usage.get("prompt_tokens") or 0
        out_t = usage.get("output_tokens") or usage.get("completion_tokens") or 0
        if in_t or out_t:
            return int(in_t), int(out_t)

        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                meta = getattr(msg, "usage_metadata", None) if msg else None
                if meta:
                    in_t += int(meta.get("input_tokens", 0))
                    out_t += int(meta.get("output_tokens", 0))
                    continue
                info = gen.generation_info or {}
                info_usage = info.get("usage") or info.get("usage_metadata") or {}
                in_t += int(info_usage.get("input_tokens", 0))
                out_t += int(info_usage.get("output_tokens", 0))
        return in_t, out_t

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        in_t, out_t = self._extract_usage(response)
        self.usage.input_tokens += in_t
        self.usage.output_tokens += out_t
        self.usage.llm_calls += 1
        self.usage.per_call.append({"input_tokens": in_t, "output_tokens": out_t})


_LANGSMITH_READY = False
_MLFLOW_READY = False


def configure_langsmith() -> bool:
    global _LANGSMITH_READY
    settings = get_settings()
    if not settings.langsmith_tracing or settings.langsmith_api_key is None:
        return False
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    _LANGSMITH_READY = True
    logger.info("LangSmith tracing enabled (project=%s)", settings.langsmith_project)
    return True


def configure_mlflow() -> bool:
    global _MLFLOW_READY
    settings = get_settings()
    if not settings.mlflow_enabled:
        return False
    try:
        import mlflow
    except ImportError:
        logger.warning("mlflow not installed; skipping")
        return False
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)
    _MLFLOW_READY = True
    logger.info(
        "MLflow enabled (uri=%s experiment=%s)",
        settings.mlflow_tracking_uri,
        settings.mlflow_experiment,
    )
    return True


def configure_observability() -> dict[str, bool]:
    return {
        "langsmith": configure_langsmith(),
        "mlflow": configure_mlflow(),
    }


@contextmanager
def mlflow_agent_run(
    *,
    query: str,
    model: str,
    forced_tool: str | None,
    endpoint: str,
) -> Iterator[Any]:
    if not _MLFLOW_READY:
        yield None
        return
    import mlflow

    with mlflow.start_run(run_name=f"agent::{endpoint}") as run:
        mlflow.log_param("model", model)
        mlflow.log_param("query_preview", query[:200])
        mlflow.log_param("query_length", len(query))
        mlflow.log_param("endpoint", endpoint)
        mlflow.log_param("forced_tool", forced_tool or "auto")
        yield run


def log_agent_metrics(
    *,
    usage: TokenUsage,
    total_latency_ms: float,
    tool_latency_ms: float,
    chosen_tool: str,
    router_confidence: float,
    validation_ok: bool,
) -> None:
    if not _MLFLOW_READY:
        return
    import mlflow

    mlflow.log_param("chosen_tool", chosen_tool)
    mlflow.log_metric("input_tokens", usage.input_tokens)
    mlflow.log_metric("output_tokens", usage.output_tokens)
    mlflow.log_metric("total_tokens", usage.total_tokens)
    mlflow.log_metric("llm_calls", usage.llm_calls)
    mlflow.log_metric("cost_usd", usage.cost_usd)
    mlflow.log_metric("total_latency_ms", total_latency_ms)
    mlflow.log_metric("tool_latency_ms", tool_latency_ms)
    mlflow.log_metric("router_confidence", router_confidence)
    mlflow.log_metric("validation_ok", 1.0 if validation_ok else 0.0)


def log_validation_error(error_message: str) -> None:
    if not _MLFLOW_READY:
        return
    import mlflow

    mlflow.log_param("validation_error", error_message[:500])
    mlflow.log_metric("validation_ok", 0.0)


def observability_status() -> dict[str, bool]:
    return {"langsmith": _LANGSMITH_READY, "mlflow": _MLFLOW_READY}
