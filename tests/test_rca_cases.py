"""Task 5.1: the shared scenario registry and case loader (``rca/cases.py``)."""

import pytest

from clauseguard.rca.cases import (
    ScenarioNotFound,
    list_scenarios,
    load_case,
    load_golden,
    load_replay_config,
    load_replay_generator,
    reference_config,
    replay_metadata,
    resolve_scenario,
)


def test_golden_and_vendor_ids_resolve_to_the_same_case():
    assert resolve_scenario("rca_001").golden_id == "rca_001"
    assert resolve_scenario("INC-2026-0142").golden_id == "rca_001"


def test_unknown_scenario_raises():
    with pytest.raises(ScenarioNotFound):
        resolve_scenario("not-a-real-incident")
    with pytest.raises(ScenarioNotFound):
        load_case("not-a-real-incident")


def test_list_scenarios_has_no_duplicate_golden_ids():
    entries = list_scenarios()
    golden_ids = [entry.golden_id for entry in entries]
    assert golden_ids == list(dict.fromkeys(golden_ids))
    assert "rca_001" in golden_ids


def test_load_case_returns_the_reviewed_evidence_packet():
    case = load_case("rca_001")
    assert case.case_id == "rca_001"
    assert len(case.packet.kpi_evidence) == 48
    assert len(case.audits) == 48
    # Not yet replayed: the saved packet carries no specification evidence of its own.
    assert case.packet.specification_evidence == []
    assert case.snapshot_path.is_file()
    assert case.manifest["manifest_sha256"]


def test_load_case_is_identical_for_the_vendor_id_and_the_golden_id():
    assert load_case("rca_001").packet == load_case("INC-2026-0142").packet


def test_load_golden_has_the_case_question_and_acceptable_conclusions():
    golden = load_golden("rca_001")
    assert golden["id"] == "rca_001"
    assert golden["question"]
    assert golden["acceptable_conclusions"]


@pytest.mark.parametrize("label", ["llm", "slm"])
def test_replay_generator_answers_only_its_own_recorded_prompt(label):
    load_replay_generator("rca_001", label)  # must not raise: a recording exists for this label
    config = load_replay_config("rca_001", label)
    assert config.model_id
    meta = replay_metadata("rca_001", label)
    assert meta["served_model"] == config.model_id
    assert meta["source_run_id"]


def test_reference_config_carries_the_cases_taxonomy():
    config = reference_config("rca_001")
    assert config.taxonomy.taxonomy_id == "telecomts-v1-jamming"
    assert config.prompt_version == "rca-prompt-v2"


def test_missing_replay_recording_is_a_scenario_error():
    with pytest.raises(ScenarioNotFound):
        load_replay_generator("rca_001", "kpi_summary_rag")  # type: ignore[arg-type]
