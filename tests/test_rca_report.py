"""Task 4.11: side-by-side RCA report from per-configuration evaluation outputs (no live calls)."""

import json
from pathlib import Path

from rca_eval_helpers import make_record, write_runs

from clauseguard.cli import eval_rca, report_rca
from clauseguard.eval.rca_report import ReportInputs, build_report, load_config, render_markdown

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "golden"
ADAPTER = "Qwen/Qwen3.5-4B+adapter:abc"


def local(case_id, **kwargs):
    record = make_record(case_id, model=ADAPTER, **kwargs)
    record["usage"] = {"prompt_tokens": 900, "completion_tokens": 300, "latency_seconds": 20.0,
                       "peak_gpu_memory_bytes": 3 * 2**30, "adapter_sha256": "abc"}
    return record | {"result_sha256": f"h-{case_id}"}


def evaluated(tmp_path, label, records, overlay):
    write_runs(tmp_path / f"runs-{label}", records)
    assert eval_rca.main(["--runs", str(tmp_path / f"runs-{label}"), "--output", str(tmp_path / f"eval-{label}"),
                          "--rca-rows", str(GOLDEN / "rca.jsonl"), "--annotations", str(GOLDEN / "annotations.jsonl"),
                          "--policy-file", str(GOLDEN / "rca_policy.json"), "--overlay", str(overlay), "--no-judge"]) == 0
    return tmp_path / f"eval-{label}"


def setup(tmp_path):
    overlay = tmp_path / "overlay.json"
    # rca_001 is dev and rca_006 is test in the golden policy.
    overlay.write_text(json.dumps({
        "rca_001": {"acceptable_sets": [["Co-Channel Interference (Severe)"]], "approved_by": "R"},
        "rca_006": {"abstention_acceptable": True, "approved_by": "R", "rationale": "no single fault"}}))
    base = evaluated(tmp_path, "base", [make_record("rca_001") | {"result_sha256": "h1"},
                                        make_record("rca_006") | {"result_sha256": "h2"}], overlay)
    adapted = evaluated(tmp_path, "adapted", [local("rca_001", claims=[
        {"claim_id": "C1", "claim_type": "observation", "evidence_ids": ["K9"], "text": "x"},
        {"claim_id": "C2", "claim_type": "mechanism", "evidence_ids": ["S1"], "text": "y"},
        {"claim_id": "C3", "claim_type": "diagnostic_inference", "evidence_ids": ["K1", "S1"], "text": "z"}]),
        local("rca_006", outcome="abstained")], overlay)
    return base, adapted


def test_report_table_has_split_rows_ineligible_row_baselines_and_counts(tmp_path):
    base, adapted = setup(tmp_path)
    configs = [load_config("base", base), load_config("adapted", adapted)]
    report = build_report(ReportInputs(configs, tmp_path / "report", ineligible={"text_rag": "no approved incident text (12/12)"},
                                       check={"ok": True, "paired": {"ok": True, "violations": []},
                                              "cohort": {"ok": True, "cases": {}},
                                              "verify": {"ok": True, "manifest_sha256": "m", "mismatches": []}},
                                       manifest={"manifest_sha256": "m"}))
    rows = {(r["label"], r["split"]): r for r in report["comparison"]}
    assert set(rows) == {(label, split) for label in ("base", "adapted") for split in ("all", "test", "dev")}
    base_all, adapted_all = rows[("base", "all")], rows[("adapted", "all")]
    assert (base_all["answered"], base_all["abstained"], base_all["failed"]) == (2, 0, 0)
    assert base_all["exact_cause_set_accuracy_exploratory"] == {"status": "available", "value": 0.5,
                                                                      "numerator": 1, "denominator": 2}
    assert adapted_all["exact_cause_set_accuracy_exploratory"]["numerator"] == 2
    assert rows[("adapted", "test")]["exact_cause_set_accuracy_exploratory"]["denominator"] == 1
    assert rows[("adapted", "dev")]["citation_coverage"] == {"value": 2 / 3, "numerator": 2, "denominator": 3}
    assert adapted_all["peak_gpu_memory"][0]["peak_bytes"] == 3 * 2**30
    assert adapted_all["latency_seconds"][0] == {"generator": ADAPTER, "source": "model", "mean": 20.0,
                                                 "median": 20.0, "count": 2}
    assert base_all["peak_gpu_memory"][0]["peak_bytes"] is None and base_all["latency_seconds"][0]["source"] == "wall_clock"
    assert base_all["tokens"] == {"prompt": 2000, "completion": 400}
    assert report["ineligible"] == [{"label": "text_rag", "split": "all", "eligible": False,
                                     "reason": "no approved incident text (12/12)"}]
    baselines = {(r["label"], r["split"]): r for r in report["baselines"]}
    assert baselines[("baseline: always_abstain", "all")]["exact_cause_set_accuracy_exploratory"]["numerator"] == 1
    assert report["cohort"]["same_cases_in_every_configuration"] is True
    assert report["cohort"]["check"]["passed"] is True and report["cohort"]["manifest"]["matches_check"] is True
    assert report["reference_provenance"]["cases"]["rca_006"]["rationale"] == "no single fault"
    assert report["retrieval"]["status"] == "not_run" and report["human_review"] == {"status": "not provided"}
    errors = [e for e in report["errors"] if e["label"] == "adapted" and e["tag"] == "citation_mismatch"]
    assert errors[0]["claims"] == ["C1"] and errors[0]["evidence_ids"] == ["K9"]
    assert errors[0]["run_record"].endswith(".json")
    assert any("abstention-only" in item for item in report["limitations"])
    assert any("Qwen3.5-4B" in item for item in report["limitations"])
    assert any("(1 dev, 1 test cases)" in item for item in report["limitations"])

    markdown = render_markdown(report)
    assert "| text_rag | all | ineligible: no approved incident text (12/12) |" in markdown
    assert "0.500 (1/2)" in markdown and "3.00 GiB (2 runs)" in markdown
    assert "baseline: always_abstain" in markdown and "## Limitations" in markdown


def test_missing_optional_inputs_and_zero_denominators_degrade_to_unavailable(tmp_path):
    base, _ = setup(tmp_path)
    metrics = json.loads((base / "metrics.json").read_text())
    del metrics["by_split"]
    (base / "metrics.json").write_text(json.dumps(metrics))
    report = build_report(ReportInputs([load_config("base", base)], tmp_path / "report"))
    split = next(r for r in report["comparison"] if r["split"] == "test")
    assert "before rca-eval-v2" in split["unavailable_reason"]
    assert report["cohort"]["check"] == "not provided" and report["cohort"]["manifest"] == "not provided"
    faithfulness = report["comparison"][0]["provisional_faithfulness"]
    assert faithfulness == {"value": None, "numerator": 0, "denominator": 0}
    # Without judgments faithfulness reads "not run"; a zero denominator elsewhere (the always-abstain baseline's
    # unanswerable dev cases) still reads as unavailable with its counts.
    dev = next(line for line in render_markdown(report).splitlines()
               if line.startswith("| baseline: always_abstain | dev |"))
    assert "unavailable (0/0)" in dev


def test_cli_report_with_review_and_review_template(tmp_path):
    base, adapted = setup(tmp_path)
    configs = ["--config", f"base={base}", "--config", f"adapted={adapted}"]
    template = tmp_path / "review.jsonl"
    assert report_rca.main(["review-template", *configs, "--output", str(template)]) == 0
    rows = [json.loads(line) for line in template.read_text().splitlines()]
    assert len(rows) == 4 and {r["label"] for r in rows} == {"base", "adapted"}
    rows[0].update(reviewer="R", reviewed_on="2026-11-26", verdict="correct")
    template.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "report"
    assert report_rca.main(["report", *configs, "--ineligible", "text_rag=no approved incident text",
                            "--review", str(template), "--output", str(out)]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["human_review_status"] == "partial" and report["human_review"]["completed"] == 1
    assert report["human_review"]["coverage"] == {"value": 0.25, "numerator": 1, "denominator": 4}
    assert "## Review of the final outputs" in (out / "report.md").read_text()
    assert report_rca.main(["report", *configs, "--output", str(out)]) == 2


def test_cli_rejects_a_review_with_a_changed_result_hash(tmp_path):
    base, _ = setup(tmp_path)
    review = tmp_path / "review.jsonl"
    assert report_rca.main(["review-template", "--config", f"base={base}", "--output", str(review)]) == 0
    rows = [json.loads(line) | {"result_sha256": "stale"} for line in review.read_text().splitlines()]
    review.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert report_rca.main(["report", "--config", f"base={base}", "--review", str(review),
                            "--output", str(tmp_path / "r")]) == 2


def test_different_overlays_are_detected_even_though_the_eval_policy_hash_agrees(tmp_path):
    """Review 4.11: the eval policy hash does not cover the overlay, so references are hashed on their own."""
    base, _ = setup(tmp_path)
    other = tmp_path / "other-overlay.json"
    other.write_text(json.dumps({"rca_001": {"abstention_acceptable": True, "approved_by": "R"},
                                 "rca_006": {"abstention_acceptable": True, "approved_by": "R"}}))
    changed = evaluated(tmp_path, "changed", [make_record("rca_001") | {"result_sha256": "h1"},
                                              make_record("rca_006") | {"result_sha256": "h2"}], other)
    report = build_report(ReportInputs([load_config("base", base), load_config("changed", changed)],
                                       tmp_path / "report"))
    assert report["policy_versions_agree"] is True and report["references_agree"] is False
    assert "scored against different references" in render_markdown(report)
    same = build_report(ReportInputs([load_config("base", base), load_config("again", base)], tmp_path / "r2"))
    assert same["references_agree"] is True and same["warnings"] == []


def test_report_warns_when_a_configuration_was_scored_against_other_references_than_sealed(tmp_path):
    """Review 4.11: the manifest seals references_sha256 and the report compares every configuration with it."""
    base, adapted = setup(tmp_path)
    configs = [load_config("base", base), load_config("adapted", adapted)]
    sealed = json.loads((base / "metrics.json").read_text())["references_sha256"]
    report = build_report(ReportInputs(configs, tmp_path / "r1", manifest={"references_sha256": sealed}))
    assert {run["references_match"] for run in report["cohort"]["manifest"]["runs"].values()} == {True}
    assert not any("references other than" in w for w in report["warnings"])
    other = build_report(ReportInputs(configs, tmp_path / "r2", manifest={"references_sha256": "x" * 64}))
    assert other["cohort"]["manifest"]["runs"]["base"]["references_match"] is False
    assert any("base: scored against references other than" in w for w in other["warnings"])
    unsealed = build_report(ReportInputs(configs, tmp_path / "r3", manifest={}))
    assert unsealed["cohort"]["manifest"]["runs"]["base"]["references_match"] is None


def test_table_splits_exact_answers_from_accepted_abstentions_and_flags_the_oracle_baseline(tmp_path):
    """Review 4.11: rca_006 is an accepted abstention; it must not read as an identified cause set."""
    _, adapted = setup(tmp_path)
    report = build_report(ReportInputs([load_config("adapted", adapted)], tmp_path / "report"))
    row = next(r for r in report["comparison"] if r["split"] == "all")
    assert row["exact_answered_exploratory"]["numerator"] == 1
    assert row["accepted_abstention_exploratory"]["numerator"] == 1
    assert row["exact_cause_set_accuracy_exploratory"]["numerator"] == 2
    abstain = next(r for r in report["baselines"] if r["label"] == "baseline: always_abstain" and r["split"] == "all")
    assert abstain["exact_answered_exploratory"]["numerator"] == 0
    assert abstain["accepted_abstention_exploratory"]["numerator"] == 1
    markdown = render_markdown(report)
    assert "Exact answered" in markdown and "Accepted abstentions" in markdown
    assert "oracle" in markdown


def test_generation_settings_and_completions_at_the_token_cap_are_shown(tmp_path):
    """Review 4.11: hosted and local runs may use different max_tokens; the cap and its hits must be visible."""
    base, _ = setup(tmp_path)
    overlay = tmp_path / "overlay.json"
    capped = local("rca_001")
    capped["config"]["generation"]["max_tokens"] = 300  # completion_tokens is 300: the run hit its cap
    other = evaluated(tmp_path, "local", [capped, local("rca_006", outcome="abstained")], overlay)
    report = build_report(ReportInputs([load_config("base", base), load_config("local", other)], tmp_path / "report"))
    generation = report["configurations"]["local"]["generation"]
    assert generation["models"] == [ADAPTER]
    assert {s["max_tokens"] for s in generation["settings"]} == {300, 16384}
    assert generation["max_tokens_reached"] == {"value": 0.5, "numerator": 1, "denominator": 2}
    assert report["configurations"]["base"]["generation"]["max_tokens_reached"]["numerator"] == 0
    assert any("max_tokens" in item and "differ" in item for item in report["limitations"])
    markdown = render_markdown(report)
    assert "## Generation settings" in markdown and "0.500 (1/2)" in markdown
    same = build_report(ReportInputs([load_config("base", base)], tmp_path / "r2"))
    assert not any("max_tokens" in item and "differ" in item for item in same["limitations"])


def test_correct_abstention_headline_uses_the_fixed_unanswerable_denominator(tmp_path):
    base, adapted = setup(tmp_path)
    report = build_report(ReportInputs([load_config("base", base), load_config("adapted", adapted)], tmp_path / "r"))
    decisions = {d["label"]: d for d in report["decisions"]}
    assert decisions["adapted"]["correct_abstention_unanswerable"] == {"value": 1.0, "numerator": 1, "denominator": 1}
    assert decisions["base"]["correct_abstention_unanswerable"] == {"value": 0.0, "numerator": 0, "denominator": 1}
    abstain = next(r for r in report["baselines"] if r["label"] == "baseline: always_abstain" and r["split"] == "all")
    assert abstain["correct_abstention_unanswerable"]["denominator"] == 1
    markdown = render_markdown(report)
    assert "Correct abstention (unanswerable cases)" in markdown and "secondary" in markdown


def test_judge_metrics_read_not_run_without_judgments(tmp_path):
    base, _ = setup(tmp_path)  # evaluated with --no-judge
    report = build_report(ReportInputs([load_config("base", base)], tmp_path / "r"))
    row = report["comparison"][0]
    assert row["judging"] == "not_run" and row["provisional_faithfulness"]["denominator"] == 0
    from clauseguard.eval.rca_report import COMPARISON_HEADER

    line = next(line for line in render_markdown(report).splitlines() if line.startswith("| base | all |"))
    cells = dict(zip(COMPARISON_HEADER, line.strip("| ").split(" | "), strict=True))
    assert cells["Provisional faithfulness"] == "not run" and cells["Judgment coverage"] == "not run"


def test_baselines_and_set_size_use_the_union_of_cases_not_the_first_configuration(tmp_path):
    """Review 4.11: a first configuration with fewer cases must not shrink the baselines or the stated size."""
    _, adapted = setup(tmp_path)
    overlay = tmp_path / "overlay.json"
    partial = evaluated(tmp_path, "partial", [make_record("rca_001") | {"result_sha256": "h1"}], overlay)
    report = build_report(ReportInputs([load_config("partial", partial), load_config("adapted", adapted)],
                                       tmp_path / "r"))
    abstain = next(r for r in report["baselines"] if r["label"] == "baseline: always_abstain" and r["split"] == "all")
    assert abstain["runs"] == 2
    assert any("(1 dev, 1 test cases; union" in item for item in report["limitations"])


def test_baselines_are_shown_per_reference_hash_when_references_differ(tmp_path):
    base, _ = setup(tmp_path)
    other = tmp_path / "other-overlay.json"
    other.write_text(json.dumps({"rca_001": {"abstention_acceptable": True, "approved_by": "R"},
                                 "rca_006": {"abstention_acceptable": True, "approved_by": "R"}}))
    changed = evaluated(tmp_path, "changed", [make_record("rca_001") | {"result_sha256": "h1"},
                                              make_record("rca_006") | {"result_sha256": "h2"}], other)
    report = build_report(ReportInputs([load_config("base", base), load_config("changed", changed)], tmp_path / "r"))
    hashes = {json.loads((d / "metrics.json").read_text())["references_sha256"] for d in (base, changed)}
    rows = [r for r in report["baselines"] if r["label"].startswith("baseline: always_abstain") and r["split"] == "all"]
    assert {r["references_sha256"] for r in rows} == hashes
    assert {tuple(r["configurations"]) for r in rows} == {("base",), ("changed",)}
    assert sorted(r["correct_abstention"]["numerator"] for r in rows) == [1, 2]
    assert any("baselines are shown per reference hash" in w for w in report["warnings"])


def test_record_links_are_short_relative_paths_or_absolute():
    from clauseguard.eval.rca_report import record_link

    assert record_link(Path("/data/x/runs/r1.json"), Path("/data/x/report")) == "../runs/r1.json"
    assert record_link(Path("/data/runs/r1.json"), Path("/other/report")) == "/data/runs/r1.json"


def test_record_links_resolve_a_relative_report_directory(tmp_path, monkeypatch):
    from clauseguard.eval.rca_report import record_link

    monkeypatch.chdir(tmp_path)
    assert record_link(tmp_path / "runs" / "r1.json", Path("report")) == "../runs/r1.json"


def test_review_status_defaults_to_pending():
    from clauseguard.eval.rca_report import _review_status

    assert _review_status(None) == "pending"
    assert _review_status({"status": "complete", "reviewers": ["Jane Doe"]}) == "complete"


def test_shared_retrieval_uses_the_spec_qa_cohort_not_the_mixed_headline():
    from clauseguard.eval.rca_report import retrieval_block

    def ret(mrr, n):
        return {"retrieval": {"denominators": {"answerable": n}, "headline": {"mrr": mrr, "clause_recall@5": mrr}}}

    metrics = {"retrieval": ret(0.29, 10)["retrieval"], "cohorts": {"split": {"test": ret(0.29, 10)},
               "type": {"spec_qa": ret(0.42, 3), "rca": ret(0.24, 7)}}}
    block = retrieval_block({"status": "included", "source": "x", "metrics": metrics}, [])
    assert block["headline"]["mrr"] == 0.42 and block["rows"] == 3 and block["scope"] == "spec_qa rows, test split"
    assert block["rca_headline"]["mrr"] == 0.24 and block["rca_rows"] == 7


def test_resources_section_shows_stage_latency_gpu_and_client_rss_per_split(tmp_path):
    """Issue #76: per-stage latency, peak GPU memory and client process RSS for every configuration and split."""
    overlay = tmp_path / "overlay.json"
    overlay.write_text(json.dumps({"rca_001": {"acceptable_sets": [["Co-Channel Interference (Severe)"]], "approved_by": "R"}}))
    hosted = make_record("rca_001") | {"result_sha256": "h1"}
    hosted["timings"] |= {"assembly": 0.25, "projection": 0.01, "prompt": 0.02}
    gpu = local("rca_006", outcome="abstained")
    gpu["timings"] |= {"assembly": 0.5, "render": 0.03}
    gpu["resources"] = {"peak_rss": 2 * 2**20, "peak_rss_unit": "kilobytes", "scope": "whole process, not this run alone"}
    report = build_report(ReportInputs([load_config("hosted", evaluated(tmp_path, "hosted", [hosted], overlay)),
                                        load_config("gpu", evaluated(tmp_path, "gpu", [gpu], overlay))], tmp_path / "r"))
    rows = {(r["label"], r["split"]): r for r in report["resources"]}
    assert set(rows) == {(label, split) for label in ("hosted", "gpu") for split in ("all", "test", "dev")}
    hosted_all = rows[("hosted", "all")]
    stages = hosted_all["stages"]["live"]
    assert stages["assembly"] == {"count": 1, "mean": 0.25, "median": 0.25, "max": 0.25}
    assert stages["render"]["count"] == 0
    assert hosted_all["peak_gpu_memory"] == "unavailable: provider supplies no measurement"
    assert hosted_all["client_rss_bytes"] == 100_000_000 and "whole client process" in hosted_all["client_rss_scope"]
    gpu_all = rows[("gpu", "all")]
    assert gpu_all["peak_gpu_memory"]["peak_bytes"] == 3 * 2**30
    assert gpu_all["client_rss_bytes"] == 2 * 2**30
    assert rows[("gpu", "dev")]["unavailable_reason"] == "no runs of this split"
    markdown = render_markdown(report)
    assert "## Resources" in markdown
    assert "retrieval at snapshot time (replayed, not re-run)" in markdown and "snapshot replay and assembly" in markdown
    assert "2.00 GiB" in markdown and "unavailable: provider supplies no measurement" in markdown
    assert any("wall clock" in item and "transport retries" in item and "not comparable" in item
               for item in report["limitations"])
