"""Exercise one release through search, citations, and RCA replay."""

import json
from contextlib import closing
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from clauseguard.api.main import create_app
from clauseguard.api.routes.query import get_llm_router
from clauseguard.api.routes.search import get_search_service
from clauseguard.api.run_store import RunStore
from clauseguard.api.search_service import (
    SearchConfigurationError,
    SearchDependencyError,
    SearchService,
)
from clauseguard.cli.run_eval import main as run_eval
from clauseguard.config import Settings
from clauseguard.rca.cases import load_case
from clauseguard.rca.retrieval import (
    load_snapshot,
    manifest_for_search,
    replay,
    save_snapshot,
    snapshot_case,
)
from clauseguard.retrieval.fusion import fuse
from clauseguard.retrieval.index_release import load_release, publish_release, sqlite_path
from clauseguard.retrieval.qdrant_store import search

DOCUMENTS = {"TS 38.413": {"filename": "ngap.pdf", "version": "18.0.0"}}


def chunk(chunk_id, section, body):
    return {
        "id": chunk_id,
        "text": body,
        "metadata": {
            "chunk_id": chunk_id, "spec_id": "TS 38.413", "section": section, "source_file": "ngap.pdf",
        },
    }


@pytest.fixture
def release(tmp_path):
    chunks = [
        chunk("setup", "8.6.1", "An NG-SETUP message establishes an NG interface."),
        chunk("handover", "8.4.1", "The handover procedure moves a device to another cell."),
    ]
    settings = Settings(_env_file=None, embedding_dimensions=2, qdrant_collection="specs")
    with closing(QdrantClient(":memory:", force_disable_check_same_thread=True)) as client:
        path = publish_release(tmp_path, "fixture", DOCUMENTS, chunks, [[0, 1], [1, 0]], [], settings, client=client)
        yield settings.model_copy(update={"retrieval_release_manifest": str(path)}), client


def test_lexical_signals_and_cited_answer(release):
    settings, _ = release
    embedder = Mock(side_effect=AssertionError("BM25 called the embedder"))
    service = SearchService(settings.model_copy(update={"retrieval_mode": "bm25"}), embedder=embedder)
    for query in ('8.6.1', 'NG-SETUP', 'NG', '"8.6.1" OR (missing)*'):
        assert service.search(query, 2)[0].chunk_id == "setup"
    assert service.search("() ***", 2) == []

    router = Mock()
    router.generate.return_value = '{"answer":"It establishes an NG interface.","evidence_ids":["E1"]}'
    app = create_app()
    app.dependency_overrides[get_search_service] = lambda: service
    app.dependency_overrides[get_llm_router] = lambda: router
    with TestClient(app) as http:
        hits = http.post("/search", json={"query": "8.6.1", "top_k": 2})
        assert hits.status_code == 200
        answer = http.post("/query", json={"question": "What does NG-SETUP do?", "top_k": 2})
        assert answer.status_code == 200
        assert answer.json()["citations"][0]["chunk_id"] == "setup"
        miss = http.post("/query", json={"question": "zzzzzz", "top_k": 2})
        assert miss.json() == {"answer": "not found", "citations": []}
    assert router.generate.call_count == 1
    embedder.assert_not_called()


def test_hybrid_fusion_and_rca_replay(release, tmp_path):
    settings, client = release
    service = SearchService(
        settings.model_copy(update={"retrieval_mode": "hybrid"}),
        embedder=lambda *args, **kwargs: [[1, 0]],
        qdrant_search=partial(search, client=client),
    )
    assert [hit.chunk_id for hit in service.search("NG-SETUP", 2)] == ["setup", "handover"]
    assert [hit.chunk_id for hit in service.search("zzzzzz", 2)] == ["handover", "setup"]
    case = load_case("rca_001")
    manifest = manifest_for_search(case.manifest, service)
    snapshot = snapshot_case(case.packet, manifest, service, case_id=case.case_id)
    assert snapshot.state == "completed"
    path = save_snapshot(snapshot, tmp_path)
    store = RunStore(tmp_path / "runs")
    store.save_live_retrieval("hybrid-run", case.model_copy(update={"snapshot_path": path, "manifest": manifest}))
    artifact = json.loads((store.directory / "retrieval" / "hybrid-run.json").read_text())
    path.write_text(json.dumps(artifact["snapshot"]))
    packet, _ = replay(case.packet, load_snapshot(path, artifact["manifest"]))
    assert packet.specification_evidence[0].document_id == "TS 38.413"
    rejected = snapshot_case(case.packet, case.manifest, service, case_id=case.case_id)
    assert rejected.state == "failed" and rejected.stage == "configuration"


def test_fusion_ties_and_conflicts(release):
    settings, _ = release
    service = SearchService(settings.model_copy(update={"retrieval_mode": "bm25"}))
    setup = service.search("NG-SETUP", 1)[0]
    handover = service.search("handover", 1)[0]
    assert [hit.chunk_id for hit in fuse(([setup, setup], [handover]), 2)] == ["handover", "setup"]
    with pytest.raises(ValueError, match="conflicting citation data"):
        fuse(([setup], [setup.model_copy(update={"text": "Other text"})]), 2)


def test_release_is_not_published_if_verification_fails(release, tmp_path):
    settings, client = release
    old_manifest = Path(settings.retrieval_release_manifest)
    original = load_release(old_manifest)
    assert old_manifest.parent.stat().st_mode & 0o755 == 0o755
    with pytest.MonkeyPatch.context() as patch, pytest.raises(ValueError, match="inventories"):
        patch.setattr(client, "scroll", lambda *args, **kwargs: ([], None))
        publish_release(
            tmp_path, "new", DOCUMENTS, [chunk("new", "1", "text")], [[1, 0]], [], settings, client=client,
        )
    assert list(tmp_path.glob("release-*/manifest.json")) == [old_manifest]
    assert load_release(old_manifest) == original


def test_invalid_release(release):
    settings, _ = release
    manifest = Path(settings.retrieval_release_manifest)
    with sqlite_path(manifest).open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(SearchConfigurationError, match="cannot load"):
        SearchService(settings).search("NG-SETUP", 1)


def test_hybrid_dependency_error_is_not_an_empty_result(release):
    settings, _ = release
    service = SearchService(
        settings.model_copy(update={"retrieval_mode": "hybrid"}),
        embedder=Mock(side_effect=ConnectionError),
    )
    with pytest.raises(SearchDependencyError):
        service.search("NG-SETUP", 1)


def test_bm25_cli_without_provider_key(release, golden, tmp_path, monkeypatch):
    settings, _ = release
    monkeypatch.setenv("NVIDIA_API_KEY", "")
    monkeypatch.setenv("RETRIEVAL_RELEASE_MANIFEST", settings.retrieval_release_manifest)
    output_root = tmp_path / "eval"
    assert run_eval([
        "retrieval", "--retrieval-mode", "bm25", "--golden-dir", str(golden.golden_dir),
        "--corpus-manifest", str(golden.corpus_manifest), "--scenario-release", str(golden.scenario_release),
        "--output-root", str(output_root),
    ]) == 0
    run_file, = output_root.glob("*/run.json")
    record = json.loads(run_file.read_text())
    metrics = json.loads(run_file.with_name("metrics.json").read_text())
    assert record["settings"]["retrieval"]["mode"] == "bm25"
    assert record["settings"]["retrieval"]["release_id"] == load_release(
        Path(settings.retrieval_release_manifest)
    ).release_id
    assert metrics["search_latency_ms"]["sample_size"] == record["rows"]["ok"]
