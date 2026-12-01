"""API request and response schemas."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=8, ge=1, le=50)

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("query must not be blank")
        return normalized


class SearchHit(BaseModel):
    id: str
    score: float
    text: str
    spec_id: str
    section: str
    source_file: str
    chunk_id: str


class SearchResponse(BaseModel):
    results: list[SearchHit]


class SearchErrorResponse(BaseModel):
    error: str


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=8, ge=1, le=50)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("question must not be blank")
        return normalized


class QueryCitation(BaseModel):
    spec_id: str
    section: str
    source_file: str
    chunk_id: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[QueryCitation]


class QueryErrorResponse(BaseModel):
    error: str


class RcaRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario_id: str | None = None
    question: str = Field(min_length=1)
    top_k: int = Field(default=8, ge=1, le=50)

    @field_validator("scenario_id", "question")
    @classmethod
    def normalize_nonblank(cls, value: str | None) -> str | None:
        if value is None:
            return value
        value = value.strip()
        if not value:
            raise ValueError("value must not be blank")
        return value

    @model_validator(mode="after")
    def require_scenario(self) -> "RcaRequest":
        if self.scenario_id is None:
            raise ValueError("scenario_id is required until typed raw observations are supported")
        return self


class RcaClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    claim_type: Literal["observation", "mechanism", "diagnostic_inference"]
    evidence_ids: list[str] = Field(min_length=1)


class RcaCauseOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: str = Field(min_length=1)
    claim_ids: list[str] = Field(min_length=1)


class RcaModelOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["answered", "abstained"]
    final_fault_categories: list[RcaCauseOutput]
    claims: list[RcaClaim]
    uncertainty_reasons: list[str] = Field(default_factory=list)
    abstention_reason: str | None = None

    @model_validator(mode="after")
    def check_status(self) -> "RcaModelOutput":
        claim_ids = {claim.claim_id for claim in self.claims}
        if len(claim_ids) != len(self.claims):
            raise ValueError("claim IDs must be unique")
        if self.status == "abstained":
            if self.final_fault_categories or self.claims or not self.abstention_reason:
                raise ValueError("abstention needs a reason and empty causes and claims")
            return self
        if any(set(cause.claim_ids) - claim_ids for cause in self.final_fault_categories):
            raise ValueError("each cause must link to existing claims")
        if len({cause.category for cause in self.final_fault_categories}) != len(
            self.final_fault_categories
        ):
            raise ValueError("cause categories must be unique")
        for cause in self.final_fault_categories:
            linked = [claim for claim in self.claims if claim.claim_id in cause.claim_ids]
            if not any(claim.claim_type == "diagnostic_inference" for claim in linked):
                raise ValueError("each cause must link to a diagnostic inference claim")
        if not self.final_fault_categories or self.abstention_reason is not None:
            raise ValueError("answered output needs causes and no abstention reason")
        return self


class EvaluateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    standard: Literal["strict", "lenient"] = "strict"


class HealthResponse(BaseModel):
    status: str = "ok"
    qdrant: str = "unknown"


class StubResponse(BaseModel):
    status: str = "not_implemented"
    detail: str = ""
    week: str = ""


# --- Task 5: reviewed-incident demo -----------------------------------------------------------

class ScenarioSummary(BaseModel):
    """One row of ``GET /scenarios``: a caller-facing incident id and its description."""

    scenario_id: str
    golden_id: str
    description: str = ""


class KpiChannelSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    channel: str
    statistic: Literal["mean", "minimum", "maximum", "median", "standard_deviation", "scalar"]
    value: float
    unit: str | None = None
    baseline_evidence_id: str | None = None


class DetectorSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "invalid", "error", "absent"]
    predicted_label: str | None = None
    model_run_id: str | None = None
    source_modalities: list[Literal["kpi", "text"]] = Field(default_factory=list)


class KpiSummaryResponse(BaseModel):
    """``GET /scenarios/{id}/kpi-summary``: what the KPI time-series detector saw."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    question: str
    kpi_state: Literal["included", "missing", "omitted_by_configuration"]
    channels: list[KpiChannelSummary]
    detector: DetectorSummary | None
    live_detector: DetectorSummary | None = None
    live_detector_agrees: bool | None = None


RcaMode = Literal["replay", "live_llm", "live_slm"]
RcaGenerator = Literal["llm", "slm"]
RcaRetrieval = Literal["snapshot", "live"]


class RcaRunRequest(BaseModel):
    """``POST /rca``. Replay is the default: no API key or GPU needed, evidence checks still run."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str = Field(min_length=1)
    mode: RcaMode = "replay"
    generator: RcaGenerator = "llm"
    retrieval: RcaRetrieval = "snapshot"
    # The saved question and retrieval depth are fixed for a reviewed case; a caller may only
    # resend the same values, never override them (Task 5.1 "Design Decisions").
    question: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)


class RetrievalComparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    live_passage_count: int
    snapshot_passage_count: int
    shared_chunk_ids: int


class RcaRunResponse(BaseModel):
    """``POST /rca`` result: the cited RCA output plus enough provenance to show it is trustworthy."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    scenario_id: str
    mode: RcaMode
    generator_kind: Literal["replay", "live"]
    served_model: str | None = None
    execution_status: Literal["complete", "incomplete", "failed"]
    execution_stage: str | None = None
    execution_reason: str | None = None
    result: RcaModelOutput | None = None
    explanation: str | None = None
    detector_prediction: DetectorSummary | None = None
    citations: list[str] = Field(default_factory=list)
    structural_checks: list[str] = Field(default_factory=list)
    retrieval_comparison: RetrievalComparison | None = None
    timings: dict[str, float | None] = Field(default_factory=dict)
    usage: dict[str, Any] | None = None
    replay_source: dict[str, Any] | None = None


class CitationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    evidence_id: str
    document_id: str
    clause: str
    version: str
    text: str


class ReadyResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ready: bool
    scenarios: list[str] = Field(default_factory=list)
    qdrant: str = "unknown"
    available_modes: list[RcaMode] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class EvaluateSummary(BaseModel):
    """``POST /evaluate``: the frozen Task 4.11 metrics for the 12 reviewed golden cases.

    Served from the sealed v7 report produced by ``cli.report_rca`` -- no score is recomputed here.
    """

    model_config = ConfigDict(extra="forbid")

    standard: Literal["strict", "lenient"]
    evaluation_status: str
    configurations: dict[str, Any]
    retrieval: dict[str, Any]
    output_review: dict[str, Any] | None = None
    human_review_status: str | None = None
