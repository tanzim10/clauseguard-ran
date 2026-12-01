"""Task 5.1: GET /scenarios and GET /scenarios/{id}/kpi-summary.

The KPI summary route answers "what changed": it reads the saved, reviewed evidence packet's
16-channel statistics and the Task 4.2 frozen detector's prediction already stored in it. No KPI
statistic is recomputed here -- the detector and the summarizer both ran once, offline, and their
saved output is what every caller (CLI, API, MCP tool) sees.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from clauseguard.api.schemas import (
    DetectorSummary,
    KpiChannelSummary,
    KpiSummaryResponse,
    ScenarioSummary,
)
from clauseguard.rca.cases import ScenarioNotFound, list_scenarios, load_case

router = APIRouter(tags=["scenarios"])


@router.get("/scenarios", response_model=list[ScenarioSummary])
def scenarios() -> list[ScenarioSummary]:
    """Every reviewed incident a caller may pass as ``scenario_id``."""
    return [
        ScenarioSummary(scenario_id=entry.golden_id, golden_id=entry.golden_id, description=entry.description)
        for entry in list_scenarios()
    ]


@router.get(
    "/scenarios/{scenario_id}/kpi-summary",
    response_model=KpiSummaryResponse,
    responses={404: {"description": "unknown scenario_id"}},
)
def kpi_summary(scenario_id: str) -> KpiSummaryResponse:
    """The 16 KPI channels (mean/min/max) and the frozen detector's prediction for one incident."""
    try:
        case = load_case(scenario_id)
    except ScenarioNotFound as exc:
        raise HTTPException(status_code=404, detail=f"unknown scenario_id: {scenario_id!r}") from exc
    packet = case.packet
    detector = (
        DetectorSummary(
            status=packet.detector_prediction.status,
            predicted_label=packet.detector_prediction.predicted_label,
            model_run_id=packet.detector_prediction.model_run_id,
            source_modalities=packet.detector_prediction.source_modalities,
        )
        if packet.detector_prediction is not None
        else None
    )
    return KpiSummaryResponse(
        scenario_id=scenario_id,
        question=packet.question,
        kpi_state=packet.kpi_state,
        channels=[
            KpiChannelSummary(
                evidence_id=e.evidence_id, channel=e.channel, statistic=e.statistic, value=e.value,
                unit=e.unit, baseline_evidence_id=e.baseline_evidence_id,
            )
            for e in packet.kpi_evidence
        ],
        detector=detector,
        # Task 5.1 ships the saved, frozen detector prediction only; re-running the live XGBoost +
        # Random Forest heads needs their Task 4.2 model artifacts, which are not part of this
        # demo's data bundle. Left for a follow-up (a later Task 5 pass).
        live_detector=None,
        live_detector_agrees=None,
    )
