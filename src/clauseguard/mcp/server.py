"""Task 5.2: the MCP connector -- three tools over the Task 5.1 FastAPI service.

Each tool is a thin HTTP client; no business logic lives here, so a provider's assistant and the
demo UI (Task 5.3) see exactly the same evidence and the same checks as the CLI. Transport is
stdio by default: the host starts this module as a subprocess and talks to it over stdin/stdout,
so every log line goes to stderr -- stdout carries MCP protocol frames only.

Configuration (environment variables):
    CLAUSEGUARD_API_URL    base URL of the FastAPI service (default http://localhost:8000)
    CLAUSEGUARD_TIMEOUT    request timeout in seconds (default 60)
    CLAUSEGUARD_API_TOKEN  optional bearer token for a gateway in front of the API
"""

from __future__ import annotations

import logging
import os
import sys
import time
from typing import Any, Literal

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

logger = logging.getLogger("clauseguard.mcp")

DEFAULT_API_URL = "http://localhost:8000"
DEFAULT_TIMEOUT_SECONDS = 60.0


def _api_url() -> str:
    return os.environ.get("CLAUSEGUARD_API_URL", DEFAULT_API_URL).rstrip("/")


def _timeout() -> float:
    try:
        return float(os.environ.get("CLAUSEGUARD_TIMEOUT", DEFAULT_TIMEOUT_SECONDS))
    except ValueError:
        return DEFAULT_TIMEOUT_SECONDS


def _headers() -> dict[str, str]:
    token = os.environ.get("CLAUSEGUARD_API_TOKEN", "")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _error_detail(response: httpx.Response) -> str:
    if response.headers.get("content-type", "").startswith("application/json"):
        try:
            return str(response.json().get("detail", response.text))
        except ValueError:
            pass
    return response.text


def _make_http_client() -> httpx.AsyncClient:
    """A real async HTTP client against ``CLAUSEGUARD_API_URL``; tests override this seam."""
    return httpx.AsyncClient(base_url=_api_url(), timeout=_timeout(), headers=_headers())


async def call_api(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    """One HTTP call to the FastAPI service; logs name, status and round-trip time to stderr."""
    started = time.monotonic()
    try:
        async with _make_http_client() as client:
            response = await client.request(method, path, **kwargs)
    except httpx.HTTPError as exc:
        elapsed_ms = (time.monotonic() - started) * 1000
        logger.error("call_failed method=%s path=%s elapsed_ms=%.0f error=%s", method, path, elapsed_ms, exc)
        raise ToolError(f"could not reach the ClauseGuardRAN API at {_api_url()}{path}: {exc}") from exc
    elapsed_ms = (time.monotonic() - started) * 1000
    logger.info("call method=%s path=%s status=%s elapsed_ms=%.0f", method, path, response.status_code, elapsed_ms)
    if response.status_code >= 400:
        raise ToolError(f"{method} {path} returned {response.status_code}: {_error_detail(response)}")
    return response.json()


mcp = MCPServer(
    name="clauseguardran",
    instructions=(
        "Evidence-backed O-RAN fault investigation for reviewed incidents: KPI window summaries, "
        "cited root-cause analysis and 3GPP specification search. Every result names its run mode "
        "(replay or live) and its run_id; a result's citations can be opened exactly with the API's "
        "/citations/{run_id}/{evidence_id} route."
    ),
)


@mcp.tool()
async def summarize_kpi_window(scenario_id: str) -> dict[str, Any]:
    """KPI channel statistics (mean/min/max) and the frozen detector's prediction for one incident.

    Call this first, when an incident is opened, to show what changed.
    """
    return await call_api("GET", f"/scenarios/{scenario_id}/kpi-summary")


@mcp.tool()
async def run_rca(scenario_id: str, mode: Literal["replay", "live_llm"] = "replay") -> dict[str, Any]:
    """A cited root-cause explanation for one reviewed incident.

    ``replay`` (default) replays the saved, reviewed generator output for this incident's exact
    evidence (no API key or GPU needed). ``live_llm`` calls the hosted model now, over the same
    saved evidence, and needs the API's model key; it can take about two minutes. The result names
    its run_id, its mode and the citations it used.
    """
    return await call_api("POST", "/rca", json={"scenario_id": scenario_id, "mode": mode})


@mcp.tool()
async def search_o_ran_specs(query: str, top_k: int = 8) -> dict[str, Any]:
    """Search indexed O-RAN / 3GPP specification passages for a free-text query."""
    return await call_api("POST", "/search", json={"query": query, "top_k": top_k})


def main() -> None:
    """Console entrypoint (``clauseguard-mcp``): stdio transport, all logging on stderr."""
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    mcp.run()


if __name__ == "__main__":
    main()
