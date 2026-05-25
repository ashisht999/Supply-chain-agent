from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolName(str, Enum):
    GRAPH = "graph_tool"
    VECTOR = "vector_tool"
    BOTH = "both_tools"
    FINISH = "finish"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class RouterDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chosen_tool: ToolName
    reasoning: str = Field(min_length=10, max_length=600)
    confidence: float = Field(ge=0.0, le=1.0)
    query_signals: list[str] = Field(default_factory=list)


class AffectedProduct(BaseModel):
    model_config = ConfigDict(extra="forbid")

    product_id: str
    product_name: str
    via_subassembly_id: str
    via_subassembly_name: str
    monthly_demand_units: int


class AlternateSupplier(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supplier_id: str
    supplier_name: str
    country: str
    lead_time_weeks: int
    risk_rating: RiskLevel


class SupplyChainImpactResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer_type: Literal["impact_analysis"] = "impact_analysis"
    disrupted_supplier: str
    affected_component_id: str
    affected_component_name: str
    affected_products: list[AffectedProduct]
    alternate_suppliers: list[AlternateSupplier]
    overall_risk: RiskLevel
    summary: str = Field(min_length=20, max_length=1000)


class SemanticAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer_type: Literal["semantic_answer"] = "semantic_answer"
    answer: str = Field(min_length=10, max_length=4000)
    sources: list[str] = Field(default_factory=list)


class ToolExecutionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: ToolName
    latency_ms: float
    raw_result_preview: str = Field(max_length=2000)


class ScratchpadStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    iteration: int
    thought: str
    action: ToolName
    observation_preview: str = Field(max_length=2000)
    tool_latency_ms: float


class TokenUsageRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    cost_usd: float = 0.0


class AgentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    router: RouterDecision
    tool_execution: ToolExecutionRecord
    scratchpad: list[ScratchpadStep] = Field(default_factory=list)
    iterations: int = 0
    finish_reasoning: str | None = None
    final_answer: SupplyChainImpactResponse | SemanticAnswer
    total_latency_ms: float
    token_usage: TokenUsageRecord


class CompareResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    vector_pipeline: AgentResponse
    graph_pipeline: AgentResponse
    verdict: str
    total_cost_usd: float
    total_tokens: int
