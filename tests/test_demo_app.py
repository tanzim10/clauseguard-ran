"""Task 5.3: the demo host (``clauseguard.demo.app``).

The host's MCP session runs in-process against either the real connector (routed into the real
FastAPI app over ASGI) or a fixture MCP server, so no network, port or subprocess is needed.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from clauseguard.api.main import create_app as create_api
from clauseguard.demo.app import STATIC_DIR, create_app
from clauseguard.mcp import server as connector


@pytest.fixture
def real_host(monkeypatch):
    transport = httpx.ASGITransport(app=create_api())
    factory = lambda: httpx.AsyncClient(transport=transport, base_url="http://testserver")
    monkeypatch.setattr(connector, "_make_http_client", factory)
    with TestClient(create_app(mcp_target=connector.mcp, api_client_factory=factory)) as client:
        yield client


def _fixture_server(search_result=None, fail=False) -> MCPServer:
    fake = MCPServer(name="fixture")

    @fake.tool()
    async def summarize_kpi_window(scenario_id: str) -> dict[str, Any]:
        return {"scenario_id": scenario_id, "question": "q", "kpi_state": "included", "channels": [],
                "detector": None}

    @fake.tool()
    async def run_rca(scenario_id: str, mode: str = "replay") -> dict[str, Any]:
        return {"mode": mode, "citations": []}

    @fake.tool()
    async def search_o_ran_specs(query: str, top_k: int = 8) -> dict[str, Any]:
        if fail:
            raise ToolError("could not reach the ClauseGuardRAN API")
        return search_result if search_result is not None else {"results": []}

    return fake


def test_serves_ask_copilot_and_assets(real_host):
    page = real_host.get("/")
    assert page.status_code == 200 and "Ask about a radio fault" in page.text
    for name in ("app.js", "style.css", "tailwind-config.js"):
        assert real_host.get(f"/static/{name}").status_code == 200
    assert "/static/app.js?v=" in page.text
    assert real_host.get("/static/app.js").headers["cache-control"] == "no-cache"
    assert (STATIC_DIR / "index.html").is_file()


def test_kpi_action_returns_measurements_and_activity(real_host):
    body = real_host.post("/api/tools/kpi", json={"ticket": "rca_001"}).json()
    assert body["ok"] is True
    ul_snr_mean = next(c for c in body["data"]["channels"] if c["evidence_id"] == "K46")
    assert ul_snr_mean["channel"] == "UL_SNR" and 14 < ul_snr_mean["value"] < 15
    assert body["activity"]["tool"] == "summarize_kpi_window"
    assert body["activity"]["input"] == {"scenario_id": "rca_001"}
    assert body["activity"]["elapsed_ms"] >= 0


def test_unknown_ticket_is_rejected_on_the_host(real_host):
    assert real_host.post("/api/tools/rca", json={"ticket": "rca_999"}).status_code == 404


def test_rca_then_citation_roundtrip(real_host):
    rca = real_host.post("/api/tools/rca", json={"ticket": "rca_001"}).json()
    assert rca["ok"] and rca["data"]["mode"] == "replay" and rca["data"]["citations"]
    run_id, evidence_id = rca["data"]["run_id"], rca["data"]["citations"][0]
    cited = real_host.get(f"/api/citations/{run_id}/{evidence_id}")
    assert cited.status_code == 200 and cited.json()["text"]
    assert real_host.get(f"/api/citations/{run_id}/S999").status_code == 404
    assert real_host.get("/api/citations/bad%20id/S1").status_code == 422


def test_ticket_description_comes_from_the_registry(real_host):
    body = real_host.get("/api/ticket").json()
    assert body["ticket"] == "rca_001" and "Uplink SNR" in body["description"]


def test_search_returns_passages():
    hit = {"id": "1", "score": 0.9, "text": "t", "spec_id": "TS 1", "section": "2", "source_file": "f",
           "chunk_id": "c"}
    with TestClient(create_app(mcp_target=_fixture_server({"results": [hit]}))) as client:
        body = client.post("/api/tools/search", json={"query": "interference"}).json()
    assert body["ok"] and body["activity"]["outcome"] == "1 passages"


def test_empty_search_is_ok_with_no_passages():
    with TestClient(create_app(mcp_target=_fixture_server())) as client:
        body = client.post("/api/tools/search", json={"query": "nothing"}).json()
    assert body["ok"] and body["data"]["results"] == []


def test_blank_search_is_rejected():
    with TestClient(create_app(mcp_target=_fixture_server())) as client:
        assert client.post("/api/tools/search", json={"query": "   "}).status_code == 422


def test_tool_error_becomes_a_retryable_failure_with_activity():
    with TestClient(create_app(mcp_target=_fixture_server(fail=True))) as client:
        body = client.post("/api/tools/search", json={"query": "x"}).json()
        again = client.post("/api/tools/kpi", json={"ticket": "rca_001"}).json()
    assert body["ok"] is False and "could not reach" in body["error"]
    assert body["activity"]["ok"] is False and body["activity"]["outcome"].startswith("error:")
    assert again["ok"] is True  # one failed call does not break the session


def test_rca_mode_is_passed_to_the_tool():
    with TestClient(create_app(mcp_target=_fixture_server())) as client:
        live = client.post("/api/tools/rca", json={"ticket": "rca_001", "mode": "live_llm"}).json()
        default = client.post("/api/tools/rca", json={"ticket": "rca_001"}).json()
        bad = client.post("/api/tools/rca", json={"ticket": "rca_001", "mode": "live_slm"})
    assert live["data"]["mode"] == "live_llm" and live["activity"]["input"]["mode"] == "live_llm"
    assert default["data"]["mode"] == "replay"
    assert bad.status_code == 422
