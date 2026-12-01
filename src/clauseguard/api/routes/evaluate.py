"""Task 5.1: POST /evaluate.

Serves the sealed Task 4.11 evaluation (``report_rca``, v7 manifests) for the 12 reviewed golden
cases: strict/lenient cause agreement, faithfulness, citation support and resource use per run. No
score is recomputed here -- re-running the judge model on every API call would cost money and
cannot change a result that was already reviewed and sealed; this route only reads that sealed
report.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from clauseguard.api.schemas import EvaluateRequest, EvaluateSummary

router = APIRouter(tags=["evaluate"])

REPORTS_DIR = Path(__file__).resolve().parents[4] / "data" / "eval" / "task-4.11-v7"


@router.post("/evaluate", response_model=EvaluateSummary, responses={404: {}})
def evaluate(body: EvaluateRequest) -> EvaluateSummary:
    """The frozen Task 4.11 strict or lenient report for the 12 reviewed golden cases."""
    path = REPORTS_DIR / f"{body.standard}.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"no sealed {body.standard} report at {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    return EvaluateSummary(
        standard=body.standard,
        evaluation_status=report["evaluation_status"],
        configurations=report["configurations"],
        retrieval=report["retrieval"],
        output_review=report.get("human_review"),
        human_review_status=report.get("human_review_status"),
    )
