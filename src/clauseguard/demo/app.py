"""Task 5.3: the demo host. It serves Ask Copilot / Incident RCA and calls the three MCP tools.

The browser never talks to the ClauseGuardRAN API or the connector directly. This host starts the
packaged ``clauseguard-mcp`` connector as a stdio subprocess for the lifetime of the app, calls its
tools for the engineer's actions, and fetches citation text from the API on the engineer's behalf.
Service credentials (``CLAUSEGUARD_API_TOKEN``) stay in this process.

Configuration is the connector's: ``CLAUSEGUARD_API_URL``, ``CLAUSEGUARD_TIMEOUT``,
``CLAUSEGUARD_API_TOKEN``. Run with ``make demo``.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters
from pydantic import BaseModel

from clauseguard.mcp import server as connector

logger = logging.getLogger("clauseguard.demo")

STATIC_DIR = Path(__file__).parent / "static"
LIVE_TIMEOUT_SECONDS = 240.0
DEMO_TICKET = "rca_001"  # the reviewed incident; the ticket is resolved to a scenario id here
_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


class TicketBody(BaseModel):
    ticket: str = DEMO_TICKET


class RcaBody(BaseModel):
    ticket: str = DEMO_TICKET
    mode: Literal["replay", "live_llm"] = "replay"


class SearchBody(BaseModel):
    query: str
    top_k: int = 8


class _NoCacheStaticFiles(StaticFiles):
    """Demo assets change often; ask browsers to revalidate instead of reusing a stale copy."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def connector_params() -> StdioServerParameters:
    """Start the packaged connector as a child process that inherits the API settings."""
    env = dict(os.environ)
    env.setdefault("CLAUSEGUARD_TIMEOUT", str(LIVE_TIMEOUT_SECONDS))  # a live model call can take ~2 min
    return StdioServerParameters(command=sys.executable, args=["-m", "clauseguard.mcp.server"], env=env)


def _summarize(tool: str, data: dict[str, Any]) -> str:
    if tool == "summarize_kpi_window":
        detector = (data.get("detector") or {}).get("predicted_label") or "no detector result"
        return f"{len(data.get('channels', []))} channel statistics · {detector}"
    if tool == "run_rca":
        return f"{data.get('execution_status')} · mode {data.get('mode')} · {len(data.get('citations', []))} citations"
    return f"{len(data.get('results', []))} passages"


def create_app(
    *,
    mcp_target: Any = None,
    api_client_factory: Callable[[], httpx.AsyncClient] | None = None,
) -> FastAPI:
    """``mcp_target`` and ``api_client_factory`` are test seams; defaults use the real connector."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with Client(mcp_target or connector_params()) as client:
            app.state.mcp = client
            yield

    app = FastAPI(title="ClauseGuardRAN demo", lifespan=lifespan, docs_url=None, redoc_url=None)
    make_api_client = api_client_factory or connector._make_http_client

    async def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        data: dict[str, Any] | None = None
        error: str | None = None
        try:
            result = await app.state.mcp.call_tool(name, arguments, read_timeout_seconds=LIVE_TIMEOUT_SECONDS)
            if result.is_error:
                error = " ".join(getattr(part, "text", "") for part in result.content) or "tool error"
            else:
                data = result.structured_content
        except Exception as exc:  # noqa: BLE001 - any failure (dead subprocess, timeout) is shown to the engineer
            error = f"{type(exc).__name__}: {exc}"
        elapsed_ms = round((time.monotonic() - started) * 1000)
        outcome = f"error: {error}" if error else _summarize(name, data or {})
        logger.info("tool=%s ok=%s elapsed_ms=%s", name, error is None, elapsed_ms)
        activity = {
            "tool": name, "input": arguments, "ok": error is None, "outcome": outcome,
            "elapsed_ms": elapsed_ms, "at": datetime.now(UTC).strftime("%H:%M:%S"),
        }
        return {"ok": error is None, "data": data, "error": error, "activity": activity}

    def resolve(ticket: str) -> str:
        if ticket != DEMO_TICKET:
            raise HTTPException(status_code=404, detail=f"unknown ticket: {ticket!r}")
        return DEMO_TICKET

    @app.get("/api/ticket")
    async def ticket() -> dict[str, Any]:
        description = ""
        try:
            async with make_api_client() as client:
                response = await client.get("/scenarios")
                response.raise_for_status()
                description = next(
                    (row.get("description", "") for row in response.json()
                     if row.get("scenario_id") == DEMO_TICKET), "")
        except (httpx.HTTPError, ValueError):
            logger.warning("could not read the scenario registry from the API")
        return {"ticket": DEMO_TICKET, "description": description}

    @app.post("/api/tools/kpi")
    async def kpi(body: TicketBody) -> dict[str, Any]:
        return await call_tool("summarize_kpi_window", {"scenario_id": resolve(body.ticket)})

    @app.post("/api/tools/rca")
    async def rca(body: RcaBody) -> dict[str, Any]:
        return await call_tool("run_rca", {"scenario_id": resolve(body.ticket), "mode": body.mode})

    @app.post("/api/tools/search")
    async def search(body: SearchBody) -> dict[str, Any]:
        query = body.query.strip()
        if not query:
            raise HTTPException(status_code=422, detail="query must not be blank")
        return await call_tool("search_o_ran_specs", {"query": query, "top_k": max(1, min(body.top_k, 50))})

    @app.get("/api/citations/{run_id}/{evidence_id}")
    async def citation(run_id: str, evidence_id: str) -> dict[str, Any]:
        if not (_ID.match(run_id) and _ID.match(evidence_id)):
            raise HTTPException(status_code=422, detail="invalid run or evidence id")
        try:
            async with make_api_client() as client:
                response = await client.get(f"/citations/{run_id}/{evidence_id}")
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"could not reach the API: {exc}") from exc
        if response.status_code >= 400:
            raise HTTPException(status_code=response.status_code, detail=connector._error_detail(response))
        return response.json()

    @app.get("/")
    async def index() -> HTMLResponse:
        # Version each asset URL by file time so a browser never reuses a stale copy after an edit.
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        for name in ("app.js", "style.css", "tailwind-config.js"):
            version = int((STATIC_DIR / name).stat().st_mtime)
            html = html.replace(f'/static/{name}"', f'/static/{name}?v={version}"')
        return HTMLResponse(html, headers={"Cache-Control": "no-cache"})

    app.mount("/static", _NoCacheStaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
