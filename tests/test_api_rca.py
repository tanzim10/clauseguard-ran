"""Task 5.1: the packaged FastAPI routes for the reviewed-incident demo.

Replay-mode calls touch no network (the generator is a saved recording and retrieval replays a
sealed snapshot file), so these run anywhere, including CI with no Qdrant and no API keys.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from clauseguard.api.main import create_app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("RCA_LIVE_SLM_ADAPTER_PATH", raising=False)
    return TestClient(create_app())


def test_list_scenarios_includes_the_reviewed_case(client):
    response = client.get("/scenarios")
    assert response.status_code == 200
    assert any(row["golden_id"] == "rca_001" for row in response.json())


def test_kpi_summary_has_48_channels_and_the_frozen_detector_prediction(client):
    response = client.get("/scenarios/rca_001/kpi-summary")
    assert response.status_code == 200
    body = response.json()
    assert len(body["channels"]) == 48
    assert body["detector"]["predicted_label"] == "Co-Channel Interference (Severe)"
    assert body["live_detector"] is None  # not wired in this pass; uses the frozen Task 4.2 prediction in the bundle


def test_kpi_summary_unknown_scenario_is_404(client):
    assert client.get("/scenarios/not-a-real-incident/kpi-summary").status_code == 404


@pytest.mark.parametrize("generator", ["llm", "slm"])
def test_replay_rca_completes_and_matches_the_reviewed_output(client, generator):
    response = client.post("/rca", json={"scenario_id": "rca_001", "mode": "replay", "generator": generator})
    assert response.status_code == 200
    body = response.json()
    assert body["execution_status"] == "complete"
    assert body["generator_kind"] == "replay"
    assert body["result"]["status"] == "answered"
    assert [c["category"] for c in body["result"]["final_fault_categories"]] == ["Co-Channel Interference (Severe)"]
    assert body["citations"]  # at least one S-id cited
    assert body["run_id"]


def test_replay_run_is_reproducible(client):
    # run_id also covers wall-clock timing, so two calls get different ids; the cited result and
    # evidence (what run_id's sibling result_sha256 seals) must still be identical.
    first = client.post("/rca", json={"scenario_id": "rca_001"}).json()
    second = client.post("/rca", json={"scenario_id": "rca_001"}).json()
    assert first["run_id"] != second["run_id"]
    assert first["result"] == second["result"]
    assert first["citations"] == second["citations"]


def test_citation_returns_the_exact_passage_a_run_cited(client):
    run = client.post("/rca", json={"scenario_id": "rca_001"}).json()
    evidence_id = run["citations"][0]
    response = client.get(f"/citations/{run['run_id']}/{evidence_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["evidence_id"] == evidence_id
    assert body["document_id"]
    assert body["text"]


def test_citation_unknown_run_is_404(client):
    assert client.get("/citations/not-a-real-run/S1").status_code == 404


def test_citation_unknown_evidence_id_is_404(client):
    run = client.post("/rca", json={"scenario_id": "rca_001"}).json()
    assert client.get(f"/citations/{run['run_id']}/S999").status_code == 404


def test_rca_rejects_a_scenario_it_does_not_know(client):
    response = client.post("/rca", json={"scenario_id": "not-a-real-incident"})
    assert response.status_code == 404


def test_rca_rejects_a_question_that_does_not_match_the_saved_case(client):
    response = client.post("/rca", json={"scenario_id": "rca_001", "question": "a different question"})
    assert response.status_code == 422


def test_rca_rejects_a_top_k_that_does_not_match_the_saved_retrieval_depth(client):
    response = client.post("/rca", json={"scenario_id": "rca_001", "top_k": 50})
    assert response.status_code == 422


def test_rca_rejects_live_retrieval_combined_with_replay_mode(client):
    response = client.post("/rca", json={"scenario_id": "rca_001", "mode": "replay", "retrieval": "live"})
    assert response.status_code == 422


def test_live_slm_is_pending_with_no_adapter_configured(client):
    response = client.post("/rca", json={"scenario_id": "rca_001", "mode": "live_slm"})
    assert response.status_code == 503
    assert "pending" in response.json()["detail"]


def test_ready_reports_scenarios_and_available_modes_without_qdrant(client, monkeypatch):
    # Point at an address nothing listens on, so this assertion never depends on a running Qdrant.
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:1")
    response = client.get("/ready")
    body = response.json()
    assert body["scenarios"] == ["rca_001"]
    assert "replay" in body["available_modes"]
    assert "live_slm" not in body["available_modes"]


def test_evaluate_returns_404_without_sealed_report_files(client):
    response = client.post("/evaluate", json={"standard": "strict"})
    assert response.status_code == 404
