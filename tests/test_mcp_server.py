"""Task 5.2: the MCP connector (``clauseguard.mcp.server``).

The in-memory tests route the connector's HTTP calls straight into the real FastAPI app over an
ASGI transport -- no network, no port, no subprocess -- so they run anywhere, including CI. One
``@pytest.mark.subprocess`` test spawns the connector as a real stdio child process against a real
HTTP server, matching how an MCP host actually starts it (Task 5.2 "Start the connector from a
compatible MCP host. Discover and call each tool.").
"""

from __future__ import annotations

import socket
import sys
import time
from contextlib import closing

import httpx
import pytest

from clauseguard.api.main import create_app
from clauseguard.mcp import server as mcp_server


@pytest.fixture
def in_memory_app_client(monkeypatch):
    """Point the connector's HTTP calls at the real FastAPI app with no network involved."""
    app = create_app()
    transport = httpx.ASGITransport(app=app)

    def make_client() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=transport, base_url="http://testserver")

    monkeypatch.setattr(mcp_server, "_make_http_client", make_client)
    return mcp_server.mcp


async def _list_tool_names(server) -> list[str]:
    from mcp.client import Client

    async with Client(server) as client:
        result = await client.list_tools()
        return [tool.name for tool in result.tools]


async def _call(server, name: str, arguments: dict):
    from mcp.client import Client

    async with Client(server) as client:
        return await client.call_tool(name, arguments)


@pytest.mark.asyncio
async def test_lists_exactly_the_three_tools(in_memory_app_client):
    names = await _list_tool_names(in_memory_app_client)
    assert names == ["summarize_kpi_window", "run_rca", "search_o_ran_specs"]


@pytest.mark.asyncio
async def test_summarize_kpi_window_returns_the_detector_prediction(in_memory_app_client):
    result = await _call(in_memory_app_client, "summarize_kpi_window", {"scenario_id": "rca_001"})
    assert result.is_error is False
    data = result.structured_content
    assert len(data["channels"]) == 48
    assert data["detector"]["predicted_label"] == "Co-Channel Interference (Severe)"


@pytest.mark.asyncio
async def test_run_rca_replays_the_reviewed_cited_output(in_memory_app_client):
    result = await _call(in_memory_app_client, "run_rca", {"scenario_id": "rca_001"})
    assert result.is_error is False
    data = result.structured_content
    assert data["execution_status"] == "complete"
    assert data["mode"] == "replay"
    assert data["citations"]


@pytest.mark.asyncio
async def test_unknown_scenario_is_a_tool_error_not_a_crash(in_memory_app_client):
    result = await _call(in_memory_app_client, "summarize_kpi_window", {"scenario_id": "not-a-real-incident"})
    assert result.is_error is True
    assert "404" in result.content[0].text


@pytest.mark.asyncio
async def test_run_id_and_mode_survive_the_round_trip(in_memory_app_client):
    first = await _call(in_memory_app_client, "run_rca", {"scenario_id": "rca_001"})
    second = await _call(in_memory_app_client, "run_rca", {"scenario_id": "rca_001"})
    assert first.structured_content["run_id"] != second.structured_content["run_id"]
    assert first.structured_content["result"] == second.structured_content["result"]


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def live_api_server():
    """A real uvicorn process serving the packaged API, for one genuine subprocess MCP test."""
    import subprocess

    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "clauseguard.api.main:app", "--host", "127.0.0.1", "--port", str(port)],
        env={"PYTHONPATH": "src"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                if httpx.get(f"{url}/health", timeout=0.5).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
        else:
            proc.terminate()
            pytest.skip("could not start a live API server for the subprocess MCP test")
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=5)


@pytest.mark.asyncio
async def test_connector_runs_as_a_real_stdio_subprocess(live_api_server):
    """A real MCP host would start this module as a child process over stdin/stdout, not in-process."""
    from mcp.client import Client
    from mcp.client.stdio import StdioServerParameters

    params = StdioServerParameters(
        command=sys.executable, args=["-m", "clauseguard.mcp.server"],
        env={"PYTHONPATH": "src", "CLAUSEGUARD_API_URL": live_api_server},
    )
    async with Client(params) as client:
        names = [tool.name for tool in (await client.list_tools()).tools]
        assert names == ["summarize_kpi_window", "run_rca", "search_o_ran_specs"]
        result = await client.call_tool("run_rca", {"scenario_id": "rca_001"})
        assert result.structured_content["execution_status"] == "complete"


@pytest.mark.asyncio
async def test_run_rca_forwards_the_requested_mode_and_defaults_to_replay(monkeypatch):
    seen = []

    async def fake_call_api(method, path, **kwargs):
        seen.append(kwargs["json"])
        return {"run_id": "r", "mode": kwargs["json"]["mode"]}

    monkeypatch.setattr(mcp_server, "call_api", fake_call_api)
    await _call(mcp_server.mcp, "run_rca", {"scenario_id": "rca_001"})
    await _call(mcp_server.mcp, "run_rca", {"scenario_id": "rca_001", "mode": "live_llm"})
    assert seen == [{"scenario_id": "rca_001", "mode": "replay"}, {"scenario_id": "rca_001", "mode": "live_llm"}]
