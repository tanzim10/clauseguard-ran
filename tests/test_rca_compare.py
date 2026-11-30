"""Task 4.11: frozen run manifest, cohort and paired check over FIXTURE run directories.

Run directories are produced by ``run_rca`` on ``tests/fixtures/rca_pipeline`` with recorded raw
outputs (no live calls). Runs whose model has no recording fail at generation, after the prompt
is recorded, which is all the paired check reads.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from clauseguard.cli import compare_rca, run_rca
from clauseguard.eval import rca_compare
from clauseguard.eval.rca_compare import (
    RESULT_EXCLUDED,
    CohortError,
    CompareError,
    ComparisonSpec,
    cohort,
    load_runs,
    load_source_cases,
    paired_check,
    records_by_label,
    verify_against_manifest,
)
from clauseguard.eval.release import ReleaseReport
from clauseguard.rca.evidence import _digest
from clauseguard.rca.pipeline import RcaRunRecord
from clauseguard.rca.prompts import build_rca_messages, prompt_sha256

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "rca_pipeline"
GOLDEN = ROOT / "data" / "golden"
HOSTED = "nvidia/nemotron-3.5-lightning-30b-a3b"  # the model the fixture recordings name
LOCAL = "Qwen/Qwen3.5-4B"
ADAPTED = f"{LOCAL}+adapter:{'a' * 64}"
CASES = ("rca_fx_001", "rca_fx_002", "rca_fx_003", "rca_fx_004")


def _run(output: Path, *extra: str) -> Path:
    argv = ["--manifest", str(FIXTURES / "retrieval-manifest.json"), "--packets", str(FIXTURES / "packets.jsonl"),
            "--audits", str(FIXTURES / "audits.jsonl"), "--run-dir", str(FIXTURES / "snapshots"),
            "--replay", str(FIXTURES / "recordings"), "--policy", str(GOLDEN / "rca_policy.json"),
            "--output", str(output), *extra]
    assert run_rca.main(argv) == 0
    return output


@pytest.fixture(scope="module")
def run_dirs(tmp_path_factory):
    root = tmp_path_factory.mktemp("compare")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("NVIDIA_API_KEY", "")
        patch.chdir(root)
        return {
            "base_llm_full": _run(root / "base", "--model", HOSTED),
            "adapted_slm_full": _run(root / "adapted", "--configuration", "adapted_slm_full", "--model", ADAPTED),
            "untuned_control": _run(root / "control", "--model", LOCAL),
            "kpi_summary_rag": _run(root / "kpi", "--configuration", "kpi_summary_rag", "--model", HOSTED),
            "control_short": _run(root / "control_short", "--model", LOCAL, "--max-tokens", "2048"),
            "kpi_no_normal": _run(root / "kpi_no_normal", "--configuration", "kpi_summary_rag", "--model", HOSTED,
                                  "--disallow-normal"),
        }


@pytest.fixture
def policy(tmp_path):
    """Synthetic policy over the fixture cases, shaped like data/golden/rca_policy.json."""
    minimal = json.loads((GOLDEN / "rca_policy.json").read_text())["minimal_question"]
    splits = {"rca_fx_001": "test", "rca_fx_002": "dev", "rca_fx_003": "test", "rca_fx_004": "dev"}
    configurations = {
        "kpi_text_base": {"eligible": True, "text_state": "missing"},
        "kpi_text_slm": {"eligible": True, "text_state": "missing"},
        "text_rag": {"eligible": False, "reason": "no_approved_text"},
        "kpi_minimal_text_rag": {"eligible": True, "text_state": "omitted_by_configuration"},
    }
    value = {"version": "1", "minimal_question": minimal,
             "cases": {case: {"scenario_id": f"fixture-{case}", "configurations": configurations,
                              "membership": {"split": split}} for case, split in splits.items()}}
    path = tmp_path / "rca_policy.json"
    path.write_text(json.dumps(value))
    return path


def _spec(dirs, policy, *, sources=False, **overrides):
    runs = [
        {"label": "base_llm_full", "configuration": "base_llm_full", "role": "reference",
         "run_dir": str(dirs["base_llm_full"]), "model_id": HOSTED},
        {"label": "adapted_slm_full", "configuration": "adapted_slm_full", "role": "adapted",
         "run_dir": str(dirs["adapted_slm_full"]), "model_id_prefix": f"{LOCAL}+adapter:", "local": True},
        {"label": "text_rag", "configuration": "text_rag", "role": "ablation"},
        {"label": "kpi_summary_rag", "configuration": "kpi_summary_rag", "role": "ablation",
         "run_dir": str(dirs["kpi_summary_rag"]), "model_id": HOSTED},
        {"label": "untuned_control", "configuration": "base_llm_full", "role": "control",
         "run_dir": str(dirs["untuned_control"]), "model_id": LOCAL, "local": True},
    ]
    value = {"version": "test-1", "runs": runs, "golden_dir": str(GOLDEN), "policy_file": str(policy),
             "corpus_manifest": str(ROOT / "data" / "corpus" / "manifest.csv"),
             "scenario_release": str(ROOT / "data" / "scenarios" / "release")}
    if sources:
        value.update(retrieval_manifest=str(FIXTURES / "retrieval-manifest.json"),
                     packets=str(FIXTURES / "packets.jsonl"), audits=str(FIXTURES / "audits.jsonl"),
                     snapshot_run_dir=str(FIXTURES / "snapshots"))
    value.update(overrides)
    return ComparisonSpec.model_validate(value)


def _copy(dirs, tmp_path, label):
    copied = dict(dirs)
    copied[label] = Path(shutil.copytree(dirs[label], tmp_path / label))
    return copied


def _rewrite(run_dir: Path, case_id: str, change, *, reseal: bool = True) -> None:
    """Apply ``change`` to the listed record of a case; ``reseal`` recomputes its result hash and run ID."""
    index = json.loads((run_dir / "index.json").read_text())
    row = next(row for row in index["runs"] if row["case_id"] == case_id)
    path = run_dir / "runs" / f"{row['run_id']}.json"
    record = json.loads(path.read_text())
    change(record)
    if reseal:
        body = RcaRunRecord.model_validate(record).model_dump(mode="json")
        body["result_sha256"] = _digest({k: v for k, v in body.items() if k not in RESULT_EXCLUDED})
        body["run_id"] = _digest({k: v for k, v in body.items() if k != "run_id"})
        path.unlink()
        path = run_dir / "runs" / f"{body['run_id']}.json"
        row["run_id"], record = body["run_id"], body
        (run_dir / "index.json").write_text(json.dumps(index))
    path.write_text(json.dumps(record))


def _check(spec, policy_path, **kwargs):
    policy = rca_compare.load_policy(policy_path)
    return paired_check(spec, records_by_label(load_runs(spec)), policy=policy, **kwargs)


def _fields(report):
    return {(v["case_id"], tuple(v["runs"]), v["field"]) for v in report["violations"]}


def test_identical_prompts_and_a_correct_projection_pass(run_dirs, policy):
    report = _check(_spec(run_dirs, policy), policy)
    assert report["ok"], report["violations"]
    assert report["base_source"] == "reference_record"
    assert set(report["runs"]) == {"base_llm_full", "adapted_slm_full", "kpi_summary_rag", "untuned_control"}
    assert report["cases"]["rca_fx_001"]["pairs"]["base_llm_full|untuned_control"]["verdict"] == "pass"
    assert report["cases"]["rca_fx_003"]["base_snapshot_state"] == "failed"

    records = records_by_label(load_runs(_spec(run_dirs, policy)))
    full = records["base_llm_full"]["rca_fx_001"]
    assert full.prompt_sha256 == records["untuned_control"]["rca_fx_001"].prompt_sha256
    assert records["kpi_summary_rag"]["rca_fx_001"].prompt_sha256 != full.prompt_sha256


def test_paired_check_rebuilds_every_prompt_from_the_source_cases(run_dirs, policy):
    spec = _spec(run_dirs, policy, sources=True)
    report = _check(spec, policy, source_cases=load_source_cases(spec))
    assert report["ok"], report["violations"]
    assert report["base_source"] == "assembled_source_cases"


def test_unexpected_prompt_difference_between_full_and_control_is_rejected(run_dirs, policy, tmp_path):
    dirs = _copy(run_dirs, tmp_path, "untuned_control")

    def change(record):
        record["messages"][1]["content"] += "\nExtra instruction."
        record["prompt_sha256"] = prompt_sha256(record["messages"])

    _rewrite(dirs["untuned_control"], "rca_fx_001", change)
    report = _check(_spec(dirs, policy), policy)
    found = _fields(report)
    assert not report["ok"]
    assert ("rca_fx_001", ("base_llm_full", "untuned_control"), "prompt_sha256") in found
    assert ("rca_fx_001", ("adapted_slm_full", "untuned_control"), "messages") in found
    assert not any(field.startswith("integrity") for _, _, field in found)  # a consistent edit
    pair = report["cases"]["rca_fx_001"]["pairs"]["base_llm_full|untuned_control"]
    assert pair["verdict"] == "fail" and "prompt_sha256" in pair["fields"]
    assert report["cases"]["rca_fx_004"]["pairs"]["base_llm_full|untuned_control"]["verdict"] == "pass"


@pytest.mark.parametrize("sources", [False, True])
def test_tampered_kpi_summary_projection_is_rejected(run_dirs, policy, tmp_path, sources):
    dirs = _copy(run_dirs, tmp_path, "kpi_summary_rag")

    def change(record):
        from clauseguard.rca.contracts import EvidencePacket

        packet = EvidencePacket.model_validate(record["projected_packet"])
        packet = packet.model_copy(update={"question": "Which cause explains the KPI changes?"})
        record["projected_packet"] = packet.model_dump(mode="json")
        record["projected_packet_sha256"] = _digest(record["projected_packet"])
        categories = record["config"]["taxonomy"]["labels"] + ["normal"]
        record["messages"] = build_rca_messages(packet, categories, record["prompt_version"])
        record["prompt_sha256"] = prompt_sha256(record["messages"])

    _rewrite(dirs["kpi_summary_rag"], "rca_fx_004", change)
    spec = _spec(dirs, policy, sources=sources)
    report = _check(spec, policy, source_cases=load_source_cases(spec))
    found = {field for case, runs, field in _fields(report) if case == "rca_fx_004"}
    assert {"recompute.projected_packet_sha256", "recompute.prompt_sha256", "recompute.messages"} <= found
    assert not any(field.startswith("integrity") for field in found)
    assert report["cases"]["rca_fx_004"]["runs"]["kpi_summary_rag"] == "fail"
    assert report["cases"]["rca_fx_001"]["runs"]["kpi_summary_rag"] == "pass"


def test_hash_only_tamper_is_an_integrity_violation(run_dirs, policy, tmp_path):
    dirs = _copy(run_dirs, tmp_path, "kpi_summary_rag")
    _rewrite(dirs["kpi_summary_rag"], "rca_fx_001", lambda r: r.update(prompt_sha256="0" * 64), reseal=False)
    found = {field for case, runs, field in _fields(_check(_spec(dirs, policy), policy)) if case == "rca_fx_001"}
    assert {"integrity.prompt_sha256", "integrity.result_sha256", "integrity.run_id"} <= found


def test_ablation_with_a_different_category_list_is_rejected(run_dirs, policy):
    dirs = {**run_dirs, "kpi_summary_rag": run_dirs["kpi_no_normal"]}
    found = _fields(_check(_spec(dirs, policy), policy))
    assert ("rca_fx_001", ("base_llm_full", "kpi_summary_rag"), "taxonomy") in found
    assert not any(field.startswith("recompute") for _, _, field in found)  # self-consistent, caught by pairing


def test_generation_setting_difference_between_control_and_adapted_is_rejected(run_dirs, policy):
    dirs = {**run_dirs, "untuned_control": run_dirs["control_short"]}
    report = _check(_spec(dirs, policy), policy)
    found = _fields(report)
    assert ("rca_fx_001", ("adapted_slm_full", "untuned_control"), "generation.max_tokens") in found
    # Only control and adapted must share generation settings; the hosted reference may differ.
    assert not any(field.startswith("generation") and "base_llm_full" in runs for _, runs, field in found)


def test_validation_rules_and_run_kind_must_match_across_runs(run_dirs, policy):
    """Review 4.11: a looser numeric policy or other checks version changes outcomes, not prompts."""
    spec = _spec(run_dirs, policy)
    records = records_by_label(load_runs(spec))
    runs = {run.label: run for run in spec.runs}
    reference, control = records["base_llm_full"]["rca_fx_001"], records["untuned_control"]["rca_fx_001"]
    assert rca_compare._pair_fields(runs["base_llm_full"], runs["untuned_control"], reference, control) == []
    other_kind = "scored" if control.config.run_kind == "exploratory" else "exploratory"
    loose = control.model_copy(update={
        "checks_version": "rca-checks-v0", "contract_version": "rca-v0",
        "config": control.config.model_copy(update={"run_kind": other_kind, "numeric_policy": "record",
                                                    "revisions": 1, "label_guided": True,
                                                    "fallback_models": ("other/model",)})})
    fields = {name for name, _, _ in rca_compare._pair_fields(runs["base_llm_full"], runs["untuned_control"],
                                                              reference, loose)}
    assert {"checks_version", "contract_version", "config.run_kind", "config.numeric_policy", "config.revisions",
            "config.label_guided", "config.fallback_models"} <= fields
    found = _fields(paired_check(spec, {**records, "untuned_control": {**records["untuned_control"],
                                                                        "rca_fx_001": loose}}, policy=None))
    assert ("rca_fx_001", ("base_llm_full", "untuned_control"), "config.numeric_policy") in found


def test_model_identity_is_checked_per_record(run_dirs, policy):
    spec = _spec(run_dirs, policy)
    runs = [run.model_copy(update={"model_id": "other/model"}) if run.label == "untuned_control" else run
            for run in spec.runs]
    found = _fields(_check(spec.model_copy(update={"runs": tuple(runs)}), policy))
    assert ("rca_fx_001", ("untuned_control",), "model.model_id") in found


def test_cohort_excludes_text_rag_by_policy_and_keeps_pre_prompt_failures(run_dirs, policy):
    spec = _spec(run_dirs, policy)
    report = cohort(spec, records_by_label(load_runs(spec)), rca_compare.load_policy(policy))
    assert report["ineligible_runs"] == {"text_rag": "policy_ineligible_for_every_case"}
    assert "text_rag" not in report["eligible_runs"]
    for case in CASES:
        assert report["cases"][case]["runs"]["text_rag"]["reason"] == "policy_ineligible:no_approved_text"
    assert report["common"] == list(CASES)
    assert report["common_by_split"] == {"dev": ["rca_fx_002", "rca_fx_004"], "test": ["rca_fx_001", "rca_fx_003"]}
    failed = report["cases"]["rca_fx_003"]["runs"]["base_llm_full"]
    assert failed["status"] == "included" and failed["failed_before_prompt"]
    counts = report["status_counts"]["base_llm_full"]
    assert counts["cases"] == 4 and counts["failed_before_prompt"] == 2


def test_cohort_drops_a_case_with_a_missing_record(run_dirs, policy):
    spec = _spec(run_dirs, policy)
    records = records_by_label(load_runs(spec))
    del records["untuned_control"]["rca_fx_001"]
    report = cohort(spec, records, rca_compare.load_policy(policy))
    assert report["cases"]["rca_fx_001"]["runs"]["untuned_control"]["reason"] == "missing_run_record"
    assert report["common_by_split"]["test"] == ["rca_fx_003"]


def test_empty_common_test_set_fails_loudly(run_dirs, policy):
    value = json.loads(policy.read_text())
    for case in value["cases"].values():
        case["membership"]["split"] = "dev"
    policy.write_text(json.dumps(value))
    spec = _spec(run_dirs, policy)
    with pytest.raises(CohortError, match="common test set is empty") as error:
        cohort(spec, records_by_label(load_runs(spec)), value)
    assert error.value.report["common_by_split"] == {"dev": list(CASES), "test": []}
    assert not error.value.report["ok"]


def _stub_release(_paths):
    return ReleaseReport()


def test_manifest_pins_runs_and_verify_detects_a_changed_config(run_dirs, policy, tmp_path):
    spec = _spec(run_dirs, policy, sources=True)
    manifest = rca_compare.freeze_run_manifest(spec, tmp_path / "manifest.json", frozen_on="2026-11-26",
                                               eval_policy_sha256="e" * 64, judge={"model": "judge/x"},
                                               release_checker=_stub_release)
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest
    assert manifest["golden"]["release_id"] == json.loads((GOLDEN / "manifest.json").read_text())["release_id"]
    assert manifest["golden"]["check"]["ok"] and manifest["eval_policy_sha256"] == "e" * 64
    assert manifest["policy"]["minimal_question"] and not manifest["policy"]["matches_golden_manifest"]
    sealed = json.loads((FIXTURES / "retrieval-manifest.json").read_text())["manifest_sha256"]
    assert manifest["retrieval"]["manifest_sha256"] == [sealed]
    control, adapted = manifest["runs"]["untuned_control"], manifest["runs"]["adapted_slm_full"]
    assert control["local"]["revision"] == rca_compare.QWEN35_4B_REVISION and control["adapter_sha256"] is None
    assert adapted["adapter_sha256"] == "a" * 64 and adapted["local"]["base_model"] == LOCAL
    assert manifest["runs"]["text_rag"]["status"] == "not_run"
    assert verify_against_manifest(manifest)["ok"]

    report = verify_against_manifest(manifest, {"untuned_control": run_dirs["control_short"]})
    paths = {m["path"] for m in report["mismatches"]}
    assert not report["ok"]
    assert {"runs.untuned_control.config_sha256", "runs.untuned_control.generation.max_tokens"} <= paths

    edited = {**manifest, "frozen_on": "2026-12-01"}
    assert "manifest_sha256" in {m["path"] for m in verify_against_manifest(edited)["mismatches"]}
    with pytest.raises(FileExistsError):
        rca_compare.freeze_run_manifest(spec, tmp_path / "manifest.json", frozen_on="x",
                                        release_checker=_stub_release)


def test_freeze_with_the_real_golden_policy_and_release_check(run_dirs, policy, tmp_path):
    spec = _spec(run_dirs, policy, policy_file=None)
    manifest = rca_compare.build_run_manifest(spec, frozen_on="2026-11-26")
    assert manifest["policy"]["path"] == str(GOLDEN / "rca_policy.json")
    assert manifest["policy"]["matches_golden_manifest"]
    assert manifest["golden"]["check"]["ok"], manifest["golden"]["check"]["problems"]


def test_freeze_refuses_a_run_that_does_not_fit_the_spec(run_dirs, policy, tmp_path):
    spec = _spec(run_dirs, policy)
    runs = [run.model_copy(update={"run_dir": run_dirs["base_llm_full"]}) if run.label == "kpi_summary_rag" else run
            for run in spec.runs]
    with pytest.raises(CompareError, match="configuration"):
        rca_compare.build_run_manifest(spec.model_copy(update={"runs": tuple(runs)}), frozen_on="x",
                                       release_checker=_stub_release)


def test_spec_rejects_inconsistent_roles(run_dirs, policy):
    with pytest.raises(ValueError, match="role"):
        ComparisonSpec.model_validate({"version": "1", "runs": [
            {"label": "x", "configuration": "kpi_summary_rag", "role": "reference"}]})


def test_cli_check_freeze_and_verify(run_dirs, policy, tmp_path, monkeypatch, capsys):
    spec = _spec(run_dirs, policy, sources=True)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(spec.model_dump_json())
    monkeypatch.setattr(rca_compare, "check_release", _stub_release)
    manifest_path = tmp_path / "manifest.json"
    assert compare_rca.main(["freeze", "--spec", str(spec_path), "--output", str(manifest_path),
                             "--frozen-on", "2026-11-26", "--judge-model", "judge/x"]) == 0
    assert json.loads(manifest_path.read_text())["judge"] == {"model": "judge/x"}
    judge_policy = tmp_path / "policy.json"
    judge_policy.write_text(json.dumps({"judge": {"model": "judge/x", "prompt_version": "rca-judge-v1",
                                                  "prompt_sha256": "p" * 64}}))
    sealed = tmp_path / "sealed.json"
    assert compare_rca.main(["freeze", "--spec", str(spec_path), "--output", str(sealed), "--frozen-on",
                             "2026-11-26", "--judge-model", "judge/x", "--judge-policy", str(judge_policy)]) == 0
    assert json.loads(sealed.read_text())["judge"]["prompt_version"] == "rca-judge-v1"
    with pytest.raises(SystemExit):
        compare_rca.main(["freeze", "--spec", str(spec_path), "--output", str(tmp_path / "x.json"),
                          "--frozen-on", "2026-11-26", "--judge-model", "other", "--judge-policy", str(judge_policy)])
    assert compare_rca.main(["verify", "--manifest", str(manifest_path)]) == 0
    assert compare_rca.main(["verify", "--manifest", str(manifest_path),
                             "--run", f"untuned_control={run_dirs['control_short']}"]) == 1
    out = tmp_path / "check.json"
    assert compare_rca.main(["check", "--spec", str(spec_path), "--output", str(out),
                             "--manifest", str(manifest_path)]) == 0
    result = json.loads(out.read_text())
    assert result["ok"] and result["cohort"]["common_by_split"]["test"] == ["rca_fx_001", "rca_fx_003"]
    assert set(result["load_notes"]) <= set(result["paired"]["runs"])  # loader notes are reported, not fatal
    assert compare_rca.main(["check", "--spec", str(spec_path), "--output", str(out)]) == 2  # never overwritten

    bad = _spec({**run_dirs, "untuned_control": run_dirs["control_short"]}, policy)
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(bad.model_dump_json())
    assert compare_rca.main(["check", "--spec", str(bad_path), "--output", str(tmp_path / "bad-check.json")]) == 1
    capsys.readouterr()


def test_report_reads_real_check_and_manifest_output(run_dirs, policy, tmp_path, monkeypatch, capsys):
    """Review 4.11: report_rca must read what compare_rca check/freeze actually write, not a guessed shape."""
    from clauseguard.cli import eval_rca
    from clauseguard.eval.rca_report import (
        ReportInputs,
        build_report,
        load_config,
        load_optional,
        render_markdown,
    )

    monkeypatch.setattr(rca_compare, "check_release", _stub_release)
    evals = {label: tmp_path / f"eval-{label}"
             for label in ("base_llm_full", "adapted_slm_full", "untuned_control", "kpi_summary_rag")}
    for label, out in evals.items():
        assert eval_rca.main(["--runs", str(run_dirs[label]), "--output", str(out), "--no-judge",
                              "--policy-file", str(policy)]) == 0
    metrics = json.loads((evals["base_llm_full"] / "metrics.json").read_text())
    policy_sha, references_sha = metrics["policy_sha256"], metrics["references_sha256"]
    spec_path, manifest_path, check_path = tmp_path / "spec.json", tmp_path / "manifest.json", tmp_path / "check.json"
    spec_path.write_text(_spec(run_dirs, policy, sources=True).model_dump_json())
    assert compare_rca.main(["freeze", "--spec", str(spec_path), "--output", str(manifest_path),
                             "--frozen-on", "2026-11-26", "--eval-policy-sha256", policy_sha,
                             "--references-sha256", references_sha]) == 0
    assert compare_rca.main(["check", "--spec", str(spec_path), "--output", str(check_path),
                             "--manifest", str(manifest_path)]) == 0
    capsys.readouterr()

    def report(check, manifest):
        configs = [load_config(label, path) for label, path in evals.items()]
        return build_report(ReportInputs(configs, tmp_path / "report", check=check, manifest=manifest))

    out = report(load_optional(check_path), load_optional(manifest_path))
    check, manifest = out["cohort"]["check"], out["cohort"]["manifest"]
    assert check["passed"] is True and check["paired_ok"] is True and check["violations"] == []
    assert check["verify"] == {"ok": True, "mismatches": []}
    assert check["cohort"]["common_by_split"]["test"] == ["rca_fx_001", "rca_fx_003"]
    assert {(e["label"], e["reason"]) for e in check["exclusions"]} == {("text_rag", "policy_ineligible:no_approved_text")}
    assert manifest["matches_check"] is True and manifest["not_run"] == ["text_rag"]
    assert all(run == {"in_manifest": True, "records_match": True, "eval_policy_matches": True,
                       "references_match": True}
               for run in manifest["runs"].values())
    assert out["ineligible"] == [{"label": "text_rag", "split": "all", "eligible": False,
                                  "reason": "policy_ineligible:no_approved_text (4 cases)"}]
    assert out["warnings"] == [] and out["references_agree"] is True

    # A failed check, a different manifest and a run the manifest did not freeze all surface as warnings.
    failed = json.loads(check_path.read_text())
    failed["ok"] = failed["paired"]["ok"] = False
    failed["paired"]["violations"] = [{"case_id": "rca_fx_001", "runs": ["x"], "field": "f", "values": {}}]
    frozen = json.loads(manifest_path.read_text())
    frozen["runs"]["untuned_control"]["records"]["rca_fx_001"] = "another-run"
    frozen["manifest_sha256"] = "other"
    bad = report(failed, frozen)
    assert bad["cohort"]["check"]["passed"] is False and bad["cohort"]["manifest"]["matches_check"] is False
    assert bad["cohort"]["manifest"]["runs"]["untuned_control"]["records_match"] is False
    text = render_markdown(bad)
    assert "paired check did not pass" in text and "1 violations" in text
    assert "not the one the paired check verified" in text and "untuned_control: the evaluated runs" in text


def test_freeze_seals_the_references_hash(run_dirs, policy, tmp_path, monkeypatch, capsys):
    """Review 4.11: the manifest seals the evaluation references too, not only the eval policy."""
    spec_path, manifest_path = tmp_path / "spec.json", tmp_path / "manifest.json"
    spec_path.write_text(_spec(run_dirs, policy).model_dump_json())
    monkeypatch.setattr(rca_compare, "check_release", _stub_release)
    assert compare_rca.main(["freeze", "--spec", str(spec_path), "--output", str(manifest_path),
                             "--frozen-on", "2026-11-26", "--references-sha256", "r" * 64]) == 0
    capsys.readouterr()
    manifest = json.loads(manifest_path.read_text())
    assert manifest["references_sha256"] == "r" * 64
    assert verify_against_manifest(manifest)["ok"]
    edited = {**manifest, "references_sha256": "x" * 64}
    assert "manifest_sha256" in {m["path"] for m in verify_against_manifest(edited)["mismatches"]}
