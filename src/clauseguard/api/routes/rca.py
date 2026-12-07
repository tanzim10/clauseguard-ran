"""Task 5.1: POST /rca and GET /citations/{run_id}/{evidence_id}.

Three run modes share the exact same evidence and the exact same checks (``RcaPipeline``):
- ``replay`` (default): a saved Task 4 generator output, matched by the exact prompt hash. Needs
  no API key or GPU.
- ``live_llm``: the hosted LLM, called now.
- ``live_slm``: the QLoRA adapter, called now. Unavailable (502/503, "pending") until a GPU and an
  adapter path are configured.

Retrieval defaults to the saved snapshot (what the recorded replay output was generated against);
``retrieval=live`` re-queries Qdrant now and runs generation against the fresh passages instead,
shown in ``retrieval_comparison``.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from clauseguard.api.run_store import RunStore, get_run_store
from clauseguard.api.schemas import (
    CitationResponse,
    DetectorSummary,
    RcaRunRequest,
    RcaRunResponse,
    RetrievalComparison,
)
from clauseguard.api.search_service import SearchConfigurationError, SearchService
from clauseguard.config import get_settings
from clauseguard.rca.cases import (
    ScenarioNotFound,
    load_case,
    load_golden,
    load_replay_config,
    load_replay_generator,
    reference_config,
    replay_metadata,
)
from clauseguard.rca.pipeline import ExperimentConfig, GenerationSettings, RcaCase, RcaPipeline
from clauseguard.rca.retrieval import load_snapshot, manifest_for_search, snapshot_case

router = APIRouter(tags=["rca"])


def _validate_fixed_fields(body: RcaRunRequest, golden: dict, case: RcaCase) -> None:
    """A reviewed case's question and retrieval depth are fixed; a caller may only resend them."""
    if body.question is not None and body.question.strip() != golden["question"].strip():
        raise HTTPException(status_code=422, detail="question does not match the saved case; omit it to use the "
                                                     "saved question")
    saved_top_k = case.manifest["search"]["top_k"]
    if body.top_k is not None and body.top_k != saved_top_k:
        raise HTTPException(status_code=422, detail=f"top_k does not match this case's retrieval depth "
                                                     f"({saved_top_k}); omit it to use the saved depth")
    if body.mode == "replay" and body.retrieval == "live":
        raise HTTPException(status_code=422, detail="mode=replay always uses the saved snapshot; "
                                                     "retrieval=live needs mode=live_llm or live_slm")


def _live_case(case: RcaCase, tmp_dir: Path) -> tuple[RcaCase, int]:
    service = SearchService()
    try:
        manifest = manifest_for_search(case.manifest, service)
    except SearchConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    snapshot = snapshot_case(case.packet, manifest, service, case_id=case.case_id)
    path = tmp_dir / f"live-{snapshot.snapshot_id}.json"
    path.write_text(snapshot.model_dump_json(), encoding="utf-8")
    return case.model_copy(update={"snapshot_path": path, "manifest": manifest}), len(snapshot.passages)


def _retrieval_comparison(case: RcaCase, live_case: RcaCase, live_count: int) -> RetrievalComparison:
    saved = load_snapshot(case.snapshot_path, case.manifest)
    live = load_snapshot(live_case.snapshot_path, live_case.manifest)
    shared = {p.chunk_id for p in saved.passages} & {p.chunk_id for p in live.passages}
    return RetrievalComparison(live_passage_count=live_count, snapshot_passage_count=len(saved.passages),
                              shared_chunk_ids=len(shared))


def _live_config(base: ExperimentConfig, *, configuration: str, model_id: str,
                 generation: GenerationSettings) -> ExperimentConfig:
    """A fresh, re-validated config: same taxonomy/prompt version as ``base``, new generator settings."""
    data = base.model_dump(mode="json")
    data.update(configuration=configuration, run_kind="exploratory", model_id=model_id,
               generation=generation.model_dump(mode="json"), revisions=0, label_guided=False,
               fallback_models=())
    return ExperimentConfig.model_validate(data)


def _build_generator_and_config(body: RcaRunRequest, scenario_id: str):
    settings = get_settings()
    base = reference_config(scenario_id)
    if body.mode == "replay":
        generator = load_replay_generator(scenario_id, body.generator)
        config = load_replay_config(scenario_id, body.generator)
        return generator, config, None
    if body.mode == "live_llm":
        from clauseguard.llm.clients import LLMRouter

        model_id = settings.rca_live_llm_model_id
        generator = LLMRouter(settings=settings, models=(model_id,))
        config = _live_config(base, configuration="base_llm_full", model_id=model_id,
                              generation=GenerationSettings())
        return generator, config, None
    if body.mode == "live_slm":
        if not settings.rca_live_slm_adapter_path:
            return None, None, "pending: no QLoRA adapter is configured (set RCA_LIVE_SLM_ADAPTER_PATH)"
        from clauseguard.llm.local import LocalGenerator, adapter_sha256

        adapter_path = Path(settings.rca_live_slm_adapter_path)
        model_id = f"{settings.rca_live_slm_base_model}+adapter:{adapter_sha256(adapter_path)}"
        generator = LocalGenerator(base_model=settings.rca_live_slm_base_model, adapter=adapter_path)
        config = _live_config(base, configuration="adapted_slm_full", model_id=model_id,
                              generation=GenerationSettings(max_tokens=3000))
        return generator, config, None
    raise HTTPException(status_code=422, detail=f"unknown mode {body.mode!r}")


@router.post("/rca", response_model=RcaRunResponse, responses={404: {}, 422: {}, 503: {}})
def run_rca(
    body: RcaRunRequest,
    store: Annotated[RunStore, Depends(get_run_store)],
) -> RcaRunResponse:
    try:
        case = load_case(body.scenario_id)
        golden = load_golden(body.scenario_id)
    except ScenarioNotFound as exc:
        raise HTTPException(status_code=404, detail=f"unknown scenario_id: {body.scenario_id!r}") from exc
    _validate_fixed_fields(body, golden, case)

    generator, config, pending_reason = _build_generator_and_config(body, body.scenario_id)
    if pending_reason is not None:
        raise HTTPException(status_code=503, detail=pending_reason)

    retrieval_comparison = None
    tmp_ctx = tempfile.TemporaryDirectory()
    try:
        if body.retrieval == "live":
            live_case, live_count = _live_case(case, Path(tmp_ctx.name))
            retrieval_comparison = _retrieval_comparison(case, live_case, live_count)
            case = live_case

        pipeline = RcaPipeline(generator=generator)
        record = pipeline.run_rca(case, config)
        if body.retrieval == "live":
            store.save_live_retrieval(record.run_id, case)
    finally:
        tmp_ctx.cleanup()

    store.save(record)
    response = record.response
    replay_source = replay_metadata(body.scenario_id, body.generator) if body.mode == "replay" else None
    detector = None
    if response.detector_prediction is not None:
        detector = DetectorSummary(
            status=response.detector_prediction.status, predicted_label=response.detector_prediction.predicted_label,
            model_run_id=response.detector_prediction.model_run_id,
            source_modalities=response.detector_prediction.source_modalities)
    return RcaRunResponse(
        run_id=record.run_id, scenario_id=body.scenario_id, mode=body.mode,
        generator_kind=record.generator_kind or ("replay" if body.mode == "replay" else "live"),
        served_model=record.served_model, execution_status=response.execution_status,
        execution_stage=response.execution_stage, execution_reason=response.execution_reason,
        result=response.result, explanation=response.explanation, detector_prediction=detector,
        citations=sorted({eid for claim in (response.result.claims if response.result else [])
                          for eid in claim.evidence_ids if eid.startswith("S")}),
        structural_checks=[f"{c.check_id}:{c.status}" for c in response.structural_checks],
        retrieval_comparison=retrieval_comparison, timings=record.timings, usage=record.usage,
        replay_source=replay_source,
    )


@router.get(
    "/citations/{run_id}/{evidence_id}",
    response_model=CitationResponse,
    responses={404: {"description": "unknown run_id or evidence_id"}},
)
def get_citation(
    run_id: str,
    evidence_id: str,
    store: Annotated[RunStore, Depends(get_run_store)],
) -> CitationResponse:
    """The exact specification passage a claim in a saved run's result cited."""
    record = store.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"unknown run_id: {run_id!r}")
    projected = record.projected_packet
    if projected is None:
        raise HTTPException(status_code=404, detail=f"run {run_id!r} has no projected evidence packet")
    passage = next((p for p in projected.specification_evidence if p.evidence_id == evidence_id), None)
    if passage is None:
        raise HTTPException(status_code=404, detail=f"evidence_id {evidence_id!r} is not a citation in run "
                                                     f"{run_id!r}")
    return CitationResponse(run_id=run_id, evidence_id=evidence_id, document_id=passage.document_id,
                            clause=passage.clause, version=passage.version, text=passage.text)
