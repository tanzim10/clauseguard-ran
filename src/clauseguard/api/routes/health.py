"""GET /health (liveness) and GET /ready (Task 5.1: data, retrieval and available run modes)."""

from __future__ import annotations

import httpx
from fastapi import APIRouter, Response

from clauseguard.api.schemas import HealthResponse, ReadyResponse
from clauseguard.api.search_service import SearchConfigurationError, SearchService
from clauseguard.config import get_settings
from clauseguard.rca.cases import list_scenarios

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness probe; optionally pings Qdrant."""
    settings = get_settings()
    qdrant_status = "unknown"
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{settings.qdrant_url.rstrip('/')}/readyz")
            qdrant_status = "ok" if resp.status_code == 200 else f"status_{resp.status_code}"
    except httpx.HTTPError:
        qdrant_status = "unreachable"
    return HealthResponse(status="ok", qdrant=qdrant_status)


@router.get("/ready", response_model=ReadyResponse)
async def ready(response: Response) -> ReadyResponse:
    """Whether the service can actually serve a scenario: data, Qdrant and which run modes work."""
    settings = get_settings()
    reasons: list[str] = []

    try:
        scenarios = [entry.golden_id for entry in list_scenarios()]
    except (OSError, ValueError, KeyError) as exc:
        scenarios = []
        reasons.append(f"no scenario data: {exc}")

    qdrant_status = "unreachable"
    retrieval_ready = False
    try:
        retrieval = SearchService(settings=settings).provenance(settings.retrieval_top_k)
        if retrieval["mode"] == "bm25":
            qdrant_status = "not_required"
            retrieval_ready = True
        else:
            async with httpx.AsyncClient(timeout=2.0) as client:
                url = settings.qdrant_url.rstrip("/")
                resp = await client.get(f"{url}/collections/{retrieval['collection']}")
                qdrant_status = "ok" if resp.status_code == 200 else f"status_{resp.status_code}"
                retrieval_ready = qdrant_status == "ok"
    except SearchConfigurationError as exc:
        reasons.append(str(exc))
    except httpx.HTTPError as exc:
        reasons.append(f"qdrant unreachable: {exc}")

    modes: list[str] = []
    if scenarios:
        modes.append("replay")
    if settings.nvidia_api_key:
        modes.append("live_llm")
    else:
        reasons.append("live_llm unavailable: no NVIDIA_API_KEY")
    if settings.rca_live_slm_adapter_path:
        modes.append("live_slm")
    else:
        reasons.append("live_slm pending: no RCA_LIVE_SLM_ADAPTER_PATH (needs a GPU)")

    ok = bool(scenarios) and retrieval_ready
    if not ok:
        response.status_code = 503
    return ReadyResponse(ready=ok, scenarios=scenarios, qdrant=qdrant_status,
                        available_modes=modes, reasons=reasons)
