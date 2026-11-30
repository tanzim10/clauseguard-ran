"""Task 4.8: identification, structure, support, status, resource and error-tag scoring."""

import json

from rca_eval_helpers import CLAIMS, make_record

from clauseguard.eval.rca_eval import (
    CaseReference,
    EvalPolicy,
    EvaluationInputs,
    case_rows,
    evaluate,
    identification,
    judge_metrics,
    match_case,
    ratio,
    resources,
    status_block,
    structure,
)
from clauseguard.eval.rca_judge import ClaimJudgment, JudgePolicy
from clauseguard.eval.rca_runs import view_from_record

POLICY = EvalPolicy()
SEVERE, MILD = "Co-Channel Interference (Severe)", "Co-Channel Interference (Mild)"


def ref(case_id="rca_001", sets=((SEVERE,),), exploratory=False, **extra):
    return CaseReference(case_id=case_id, approved=bool(sets), answerable=True if sets else None,
                         acceptable_sets=tuple(frozenset(s) for s in sets), exploratory=exploratory, **extra)


def view(case_id="rca_001", **kwargs):
    return view_from_record(make_record(case_id, **kwargs))


def judgment(v, claim_id, decision=None, status="judged", model="judge/b"):
    claim = next(c for c in v.claims if c["claim_id"] == claim_id)
    from clauseguard.eval.rca_judge import claim_sha256
    return ClaimJudgment(run_id=v.run_id, case_id=v.case_id, claim_id=claim_id, claim_sha256=claim_sha256(claim),
                         status=status, decision=decision, judge_model=model, prompt_sha256="p", seconds=2.0,
                         prompt_tokens=10, completion_tokens=5)


def test_ratio_with_zero_denominator_is_unavailable():
    assert ratio(0, 0)["value"] is None and ratio(1, 4)["value"] == 0.25


def test_exact_match_uses_any_alternative_set_and_does_not_merge_them():
    sets = [frozenset({SEVERE}), frozenset({MILD, "Antenna Failure"})]
    assert match_case(frozenset({SEVERE}), sets).exact
    assert match_case(frozenset({MILD, "Antenna Failure"}), sets).exact
    assert not match_case(frozenset({SEVERE, MILD}), sets).exact


def test_pooled_counts_use_the_best_overlapping_set_and_multi_cause_partial_credit():
    sets = [frozenset({SEVERE, "Antenna Failure"})]
    match = match_case(frozenset({SEVERE, MILD}), sets)
    assert (match.tp, match.fp, match.fn, match.exact) == (1, 1, 1, False)


def test_failures_and_false_abstentions_are_wrong_and_add_false_negatives():
    views = [view("rca_001"), view("rca_002", outcome="abstained"),
             view("rca_003", status="failed", stage="generation", reason="down")]
    refs = {c: ref(c) for c in ("rca_001", "rca_002", "rca_003")}
    result = identification(views, refs, POLICY, exploratory=False)
    pooled = result["with_failures"]
    assert pooled["exact_cause_set_accuracy"] == {"value": 1 / 3, "numerator": 1, "denominator": 3}
    assert pooled["cause_recall"]["denominator"] == 3 and pooled["cause_precision"]["denominator"] == 1
    assert result["successful_only"]["cases"] == 2
    assert result["successful_only"]["exact_cause_set_accuracy"]["numerator"] == 1


def test_normal_is_an_ordinary_category_and_empty_prediction_is_never_exact():
    normal = view(causes=[{"category": "normal", "claim_ids": ["C1", "C2", "C3"]}])
    assert identification([normal], {"rca_001": ref(sets=(("normal",),))}, POLICY, False)["with_failures"]["exact_cause_set_accuracy"]["numerator"] == 1
    assert not match_case(frozenset(), [frozenset({"normal"})]).exact
    assert not match_case(frozenset({SEVERE}), [frozenset({"normal"})]).exact


def test_declared_category_mappings_apply_and_unmapped_categories_do_not_match():
    policy = EvalPolicy(category_mappings={"CCI Severe": SEVERE})
    mapped = view(causes=[{"category": "CCI Severe", "claim_ids": ["C1", "C2", "C3"]}])
    other = view("rca_002", causes=[{"category": "cci severe", "claim_ids": ["C1", "C2", "C3"]}])
    refs = {"rca_001": ref(), "rca_002": ref("rca_002")}
    out = identification([mapped, other], refs, policy, False)["with_failures"]
    assert out["exact_cause_set_accuracy"]["numerator"] == 1


def test_missing_approved_references_block_scored_identification_but_not_structure_or_support():
    views = [view()]
    refs = {"rca_001": ref(sets=(), exploratory=True)}
    out = identification(views, refs, POLICY, exploratory=False)
    assert out["status"] == "blocked" and "expected_causes is empty" in out["reason"]
    judgments = [judgment(views[0], c["claim_id"], "fully_supported") for c in CLAIMS]
    report = evaluate(EvaluationInputs(views, refs, judgments))
    assert report["identification"]["scored"]["status"] == "blocked"
    assert report["structure"]["successful_only"]["citation_coverage"]["value"] == 1.0
    assert report["support"]["provisional_faithfulness"]["value"] == 1.0
    assert report["human_review_status"] == "pending" and report["evaluation_status"] == "exploratory_provisional"


def test_exploratory_and_scored_cases_are_reported_separately():
    views = [view("rca_001"), view("rca_002")]
    refs = {"rca_001": ref("rca_001", exploratory=False), "rca_002": ref("rca_002", exploratory=True)}
    assert identification(views, refs, POLICY, False)["with_failures"]["cases"] == 1
    assert identification(views, refs, POLICY, True)["with_failures"]["cases"] == 1


def test_claim_free_abstention_adds_nothing_so_coverage_is_unavailable_not_perfect():
    out = structure([view(outcome="abstained")], POLICY)["successful_only"]
    assert out["citation_coverage"]["value"] is None and out["cause_link_coverage"]["value"] is None


def test_invalid_claim_links_lower_citation_and_cause_link_coverage():
    bad = [dict(CLAIMS[0], evidence_ids=["K99"]), CLAIMS[1], dict(CLAIMS[2], evidence_ids=["K1", "K1"])]
    out = structure([view(claims=bad)], POLICY)["successful_only"]
    assert out["citation_coverage"] == {"value": 1 / 3, "numerator": 1, "denominator": 3}
    assert out["cause_link_coverage"]["numerator"] == 0


def test_structure_with_failures_includes_parsed_validation_failures():
    failed = view("rca_002", status="failed", stage="validation", reason="numeric.v2")
    out = structure([view(), failed], POLICY)
    assert out["successful_only"]["runs"] == 1 and out["with_failures"]["runs"] == 2


def test_judge_metrics_count_only_fully_supported_and_keep_failures_visible():
    v = view()
    judgments = [judgment(v, "C1", "fully_supported"), judgment(v, "C2", "cannot_determine"),
                 judgment(v, "C3", status="malformed")]
    out = judge_metrics([v], judgments, POLICY)
    assert out["judgment_coverage"] == {"value": 2 / 3, "numerator": 2, "denominator": 3}
    assert out["provisional_faithfulness"] == {"value": 0.5, "numerator": 1, "denominator": 2}
    assert out["provisional_supported_coverage"]["value"] is None
    assert out["provisional_supported_coverage"]["unavailable_reason"] == "judging is incomplete"
    assert out["status_counts"] == {"judged": 2, "malformed": 1} and out["decision_counts"]["cannot_determine"] == 1


def test_complete_judging_gives_supported_coverage_and_failed_judging_is_not_supported():
    v = view()
    full = [judgment(v, c["claim_id"], "fully_supported") for c in CLAIMS]
    assert judge_metrics([v], full, POLICY)["provisional_supported_coverage"]["value"] == 1.0
    none = [judgment(v, c["claim_id"], status="judge_failed") for c in CLAIMS]
    out = judge_metrics([v], none, POLICY)
    assert out["provisional_faithfulness"]["value"] is None and out["status_counts"] == {"judge_failed": 3}


def test_status_block_separates_answered_abstained_failed_and_stages():
    views = [view("rca_001"), view("rca_002", outcome="abstained"),
             view("rca_003", status="failed", stage="generation", reason="x"),
             view("rca_004", status="failed", stage="validation", reason="y")]
    out = status_block(views, {"rca_001": ref("rca_001"), "rca_002": ref("rca_002")})
    assert (out["answered"], out["abstained"], out["failed"]) == (1, 1, 2)
    assert out["failed_by_stage"] == {"generation": 1, "validation": 1}
    assert out["false_abstention"]["numerator"] == 1 and out["false_abstention"]["denominator"] == 2
    assert out["correct_abstention"]["value"] is None


def test_correct_abstention_is_measured_only_on_declared_unanswerable_fixtures():
    fixture = CaseReference(case_id="fx_1", approved=True, answerable=False, acceptable_sets=(), exploratory=False, fixture=True)
    out = status_block([view("fx_1", outcome="abstained")], {"fx_1": fixture})
    assert out["correct_abstention"] == {"value": 1.0, "numerator": 1, "denominator": 1}
    assert out["false_abstention"]["value"] is None


def test_resources_keep_pipeline_judge_and_memory_scopes_apart():
    v = view(seconds=12.0)
    j = [judgment(v, "C1", "fully_supported")]
    out = resources([v, view("rca_002", generator_kind="replay")], j, {"concurrency": 1})
    assert out["pipeline"]["by_generator_kind"]["live"]["seconds"]["generation"]["mean"] == 12.0
    assert "replay_loading" in out["pipeline"]["by_generator_kind"]["replay"]["seconds"]
    assert out["pipeline"]["hosted_model_memory"].startswith("unavailable") and out["pipeline"]["gpu_memory"].startswith("unavailable")
    assert out["judge"]["seconds"]["total"] == 2.0 and out["judge"]["prompt_tokens"] == 10
    assert out["pipeline"]["completion_tokens"] == 400


def test_error_tags_carry_evidence_and_semantic_tags_are_provisional():
    expected = (("3GPP TS 32.425", "A.9"), ("3GPP TS 38.300", "10.4"))
    reference = ref(expected_clauses=expected, annotated_clauses=frozenset(expected), sets=((MILD,),))
    v = view()
    rows = case_rows([v], {"rca_001": reference}, [judgment(v, "C2", "unsupported"), judgment(v, "C1", "fully_supported")], POLICY)
    tags = {(t["tag"], t["provisional"]): t["evidence"] for t in rows[0]["tags"]}
    assert tags[("retrieval_miss", False)]["clauses_absent_from_packet"] == [["3GPP TS 38.300", "10.4"]]
    assert tags[("citation_mismatch", True)] == {"judge_decisions": {"C2": "unsupported"}}
    assert ("generation_miss", False) not in tags


def test_generation_miss_needs_approved_reference_and_supplied_evidence():
    supplied = (("3GPP TS 32.425", "A.9"),)
    reference = ref(expected_clauses=supplied, annotated_clauses=frozenset(supplied), sets=((MILD,),))
    rows = case_rows([view()], {"rca_001": reference}, [], POLICY)
    assert [t["tag"] for t in rows[0]["tags"]] == ["generation_miss"]
    unapproved = ref(expected_clauses=supplied, annotated_clauses=frozenset(supplied), sets=())
    assert case_rows([view()], {"rca_001": unapproved}, [], POLICY)[0]["tags"] == []


def test_execution_failure_and_undetermined_abstention_tags():
    rows = case_rows([view(status="failed", stage="generation", reason="down"), view("rca_002", outcome="abstained")],
                     {"rca_001": ref(sets=()), "rca_002": ref("rca_002", sets=())}, [], POLICY)
    assert rows[0]["tags"][0]["tag"] == "execution_failure" and rows[0]["tags"][0]["evidence"]["stage"] == "generation"
    assert rows[1]["tags"][0]["tag"] == "undetermined"


def test_evaluation_is_deterministic_and_the_policy_hash_changes_with_the_rules():
    inputs = EvaluationInputs([view()], {"rca_001": ref()}, [], POLICY, JudgePolicy())
    assert json.dumps(evaluate(inputs), sort_keys=True) == json.dumps(evaluate(inputs), sort_keys=True)
    assert EvalPolicy(category_mappings={"a": "b"}).sha256 != POLICY.sha256


def test_references_are_not_part_of_the_generator_packet():
    packet = json.dumps(make_record()["projected_packet"])
    for field in ("expected_causes", "acceptable_conclusions", "expected_citations", "source_labels", "rca_label"):
        assert field not in packet


def test_judge_equal_to_a_generator_model_is_recorded_as_a_blocker():
    v = view(model="same/model")
    out = evaluate(EvaluationInputs([v], {"rca_001": ref()}, [judgment(v, "C1", "fully_supported", model="same/model")]))
    assert any("also a generator" in b for b in out["blockers"])


def test_support_block_counts_splits_and_discloses_prior_test_exposure():
    from clauseguard.eval.rca_eval import support_block

    refs = {"rca_001": ref("rca_001", split="dev", family="f1"), "rca_002": ref("rca_002", split="test", family="f1")}
    out = support_block([view("rca_001"), view("rca_002")], refs)
    assert out["by_split"] == {"dev": 1, "test": 1} and out["recording_families"] == 1
    assert "already run and read" in out["test_exposure"] and "not a frozen test comparison" in out["test_exposure"]


# ------------------------------------------------- Task 4.11: overlay abstention, resources


def abstaining(case_id="rca_001", reason="insufficient_mechanism"):
    record = make_record(case_id, outcome="abstained")
    record["parsed_output"]["abstention_reason"] = reason
    return view_from_record(record)


def abstention_only(case_id="rca_001", reasons=(), **extra):
    return CaseReference(case_id=case_id, approved=True, answerable=False, acceptable_sets=(), exploratory=True,
                         abstention_acceptable=True, allowed_abstention_reasons=tuple(reasons),
                         approval_source="overlay", **extra)


def test_match_case_without_acceptable_sets_does_not_crash():
    assert match_case(frozenset(), []).exact is False
    out = match_case(frozenset({SEVERE, MILD}), [])
    assert (out.exact, out.tp, out.fp, out.fn) == (False, 0, 2, 0)


def test_abstention_only_reference_accepts_abstention_and_rejects_any_answer():
    refs = {"rca_001": abstention_only("rca_001"), "rca_002": abstention_only("rca_002")}
    out = identification([abstaining("rca_001"), view("rca_002")], refs, POLICY, exploratory=True)["with_failures"]
    assert out["exact_cause_set_accuracy"] == {"value": 0.5, "numerator": 1, "denominator": 2}
    assert out["cause_precision"] == {"value": 0.0, "numerator": 0, "denominator": 1}
    assert out["cause_recall"] == {"value": None, "numerator": 0, "denominator": 0} and out["cause_f1"]["value"] is None


def test_accepted_abstention_alone_adds_no_counts_and_never_divides_by_zero():
    out = identification([abstaining()], {"rca_001": abstention_only()}, POLICY, exploratory=True)["with_failures"]
    assert out["exact_cause_set_accuracy"]["value"] == 1.0
    assert out["cause_precision"]["value"] is None and out["cause_recall"]["value"] is None
    assert out["cause_f1"]["value"] is None


def test_sets_with_abstention_acceptable_accept_either_answer_or_abstention():
    def both(case_id):
        return ref(case_id, exploratory=True, abstention_acceptable=True)

    refs = {c: both(c) for c in ("rca_001", "rca_002")}
    out = identification([view("rca_001"), abstaining("rca_002")], refs, POLICY, exploratory=True)["with_failures"]
    assert out["exact_cause_set_accuracy"]["numerator"] == 2
    assert (out["cause_precision"]["numerator"], out["cause_recall"]["denominator"]) == (1, 1)


def test_abstention_with_a_reason_outside_the_allowed_list_is_a_false_abstention():
    reasons = ("conflicting_evidence", "insufficient_mechanism", "insufficient_incident_evidence")
    refs = {"rca_001": abstention_only("rca_001", reasons), "rca_002": abstention_only("rca_002", reasons),
            "rca_003": ref("rca_003", abstention_acceptable=True, allowed_abstention_reasons=reasons)}
    views = [abstaining("rca_001"), abstaining("rca_002", "no_spec_evidence"), abstaining("rca_003")]
    assert identification(views, refs, POLICY, True)["with_failures"]["exact_cause_set_accuracy"]["numerator"] == 1
    assert identification(views, refs, POLICY, False)["with_failures"]["exact_cause_set_accuracy"]["numerator"] == 1
    status = status_block(views, refs)
    assert status["false_abstention"] == {"value": 1 / 3, "numerator": 1, "denominator": 3}
    assert status["correct_abstention"] == {"value": 2 / 3, "numerator": 2, "denominator": 3}
    assert status["correct_abstention_by_reference"]["unanswerable"]["denominator"] == 2
    assert status["abstention_reasons"] == {"insufficient_mechanism": 2, "no_spec_evidence": 1}


def test_unanswerable_fixture_follows_its_allowed_reasons():
    fixture = CaseReference(case_id="fx_1", approved=True, answerable=False, acceptable_sets=(), exploratory=False,
                            fixture=True, allowed_abstention_reasons=("conflicting_evidence",))
    out = status_block([abstaining("fx_1")], {"fx_1": fixture})
    assert out["correct_abstention"] == {"value": 0.0, "numerator": 0, "denominator": 1}


def test_accepted_abstention_is_not_a_generation_miss_and_abstention_only_rows_do_not_crash():
    supplied = (("3GPP TS 32.425", "A.9"),)
    reference = ref(expected_clauses=supplied, annotated_clauses=frozenset(supplied), abstention_acceptable=True)
    rows = case_rows([abstaining()], {"rca_001": reference}, [], POLICY)
    assert rows[0]["tags"] == [] and rows[0]["exact"] is True and rows[0]["abstention_accepted"] is True
    failed = view("rca_002", status="failed", stage="generation", reason="down")
    row = case_rows([failed], {"rca_002": abstention_only("rca_002")}, [], POLICY)[0]
    assert row["exact"] is False and row["tags"][0]["tag"] == "execution_failure"


def test_overlay_provenance_is_reported_and_an_unsigned_overlay_approval_is_a_blocker():
    signed = abstention_only("rca_001", approved_by="reviewer A", approved_on="2026-11-26", rationale="mixed KPIs",
                             split="test")
    unsigned = abstention_only("rca_002", split="dev")
    report = evaluate(EvaluationInputs([abstaining("rca_001"), abstaining("rca_002")],
                                       {"rca_001": signed, "rca_002": unsigned}))
    provenance = report["reference_provenance"]
    assert provenance["by_source"] == {"overlay": 2} and provenance["abstention_only"] == 2
    assert provenance["cases"]["rca_001"]["approved_by"] == "reviewer A"
    assert report["cases"][0]["reference"]["rationale"] == "mixed KPIs" and report["cases"][0]["split"] == "test"
    assert any("without approved_by: rca_002" in b for b in report["blockers"])
    assert report["policy_version"] == "rca-eval-v2"
    assert report["identification"]["exploratory"]["with_failures"]["exact_cause_set_accuracy"]["numerator"] == 2
    assert set(report["by_split"]) == {"dev", "test"} and report["by_split"]["test"]["cases"] == 1


def test_reference_baselines_score_always_abstain_and_the_source_label():
    refs = {"rca_001": abstention_only("rca_001", split="test", source_label=SEVERE),
            "rca_002": ref("rca_002", exploratory=True, split="test", source_label=SEVERE),
            "rca_003": ref("rca_003", exploratory=True, split="dev", source_label=MILD)}
    baselines = evaluate(EvaluationInputs([view(c) for c in refs], refs))["baselines"]
    abstain = baselines["always_abstain"]["overall"]["identification"]["exploratory"]["with_failures"]
    label = baselines["source_label"]["overall"]["identification"]["exploratory"]["with_failures"]
    assert abstain["exact_cause_set_accuracy"] == {"value": 1 / 3, "numerator": 1, "denominator": 3}
    assert label["exact_cause_set_accuracy"] == {"value": 1 / 3, "numerator": 1, "denominator": 3}
    assert baselines["always_abstain"]["by_split"]["test"]["status"]["correct_abstention"]["numerator"] == 1


def test_resources_report_local_gpu_latency_and_tokens_per_generator():
    def local(case_id, peak, latency, adapter):
        record = make_record(case_id, model=f"Qwen/Qwen3.5-4B+adapter:{adapter}" if adapter else "Qwen/Qwen3.5-4B")
        record["usage"] = {"prompt_tokens": 900, "completion_tokens": 300, "latency_seconds": latency,
                           "peak_gpu_memory_bytes": peak, "adapter_sha256": adapter}
        return view_from_record(record)

    views = [local("rca_001", 5 * 2**30, 20.0, "abc"), local("rca_002", 6 * 2**30, 30.0, "abc"),
             local("rca_003", 4 * 2**30, 10.0, None), view("rca_004")]
    out = resources(views, [], {})["pipeline"]
    adapted = out["by_generator"]["Qwen/Qwen3.5-4B+adapter:abc"]
    assert adapted["latency_seconds"]["mean"] == 25.0 and adapted["peak_gpu_memory"]["peak_bytes"] == 6 * 2**30
    assert "not per case" in adapted["peak_gpu_memory"]["scope"] and adapted["adapter_sha256"] == ["abc"]
    assert adapted["tokens"] == {"prompt_tokens": 1800, "completion_tokens": 600, "runs_with_usage": 2}
    hosted = out["by_generator"]["gen/model-a"]
    assert hosted["latency_seconds"].startswith("unavailable") and hosted["peak_gpu_memory"].startswith("unavailable")
    assert out["gpu_memory"]["peak_bytes"] == 6 * 2**30 and "live" in out["by_generator_kind"]


def test_disallowed_abstention_on_a_case_with_sets_is_false_and_misses_correct_abstention():
    reference = ref(abstention_acceptable=True, allowed_abstention_reasons=("conflicting_evidence",))
    out = status_block([abstaining(reason="no_spec_evidence")], {"rca_001": reference})
    assert out["false_abstention"] == {"value": 1.0, "numerator": 1, "denominator": 1}
    assert out["correct_abstention"] == {"value": 0.0, "numerator": 0, "denominator": 1}


def test_overlay_entry_rejects_inconsistent_abstention_reasons():
    """Review 4.11: allowed reasons need abstention_acceptable, must be contract reasons and must not repeat."""
    import pytest
    from pydantic import ValidationError

    from clauseguard.eval.rca_eval import OverlayEntry

    ok = OverlayEntry(abstention_acceptable=True, allowed_abstention_reasons=["conflicting_evidence"])
    assert ok.allowed_abstention_reasons == ["conflicting_evidence"]
    with pytest.raises(ValidationError, match="abstention_acceptable"):
        OverlayEntry(allowed_abstention_reasons=["conflicting_evidence"])
    with pytest.raises(ValidationError, match="not an abstention reason"):
        OverlayEntry(abstention_acceptable=True, allowed_abstention_reasons=["no_evidence"])
    with pytest.raises(ValidationError, match="duplicate"):
        OverlayEntry(abstention_acceptable=True,
                     allowed_abstention_reasons=["conflicting_evidence", "conflicting_evidence"])


def test_exact_cause_set_accuracy_is_split_into_exact_answers_and_accepted_abstentions():
    """Review 4.11: the combined exact figure counts accepted abstentions; both parts are reported apart."""
    refs = {"rca_001": ref("rca_001", exploratory=True, abstention_acceptable=True),
            "rca_002": ref("rca_002", exploratory=True, abstention_acceptable=True),
            "rca_003": abstention_only("rca_003")}
    views = [view("rca_001"), abstaining("rca_002"), view("rca_003")]
    out = identification(views, refs, POLICY, exploratory=True)["with_failures"]
    assert out["exact_cause_set_accuracy"] == {"value": 2 / 3, "numerator": 2, "denominator": 3}
    assert out["exact_answered"] == {"value": 1 / 3, "numerator": 1, "denominator": 3}
    assert out["accepted_abstention"] == {"value": 1 / 3, "numerator": 1, "denominator": 3}


def test_pipeline_resources_count_completions_that_reached_max_tokens():
    """Review 4.11: a completion at its token cap may be truncated; runs without usage are not counted."""
    capped = make_record("rca_001")
    capped["usage"]["completion_tokens"] = 16384
    no_usage = make_record("rca_003", status="failed", stage="retrieval")
    no_usage["usage"] = {}
    out = resources([view_from_record(capped), view("rca_002"), view_from_record(no_usage)], [], {})["pipeline"]
    assert out["max_tokens_reached"] == {"value": 0.5, "numerator": 1, "denominator": 2}


def test_reference_baselines_keep_the_fixed_denominator_correct_abstention():
    refs = {"rca_001": abstention_only("rca_001", split="test"), "rca_002": ref("rca_002", exploratory=True, split="test")}
    status = evaluate(EvaluationInputs([view(c) for c in refs], refs))["baselines"]["always_abstain"]["overall"]["status"]
    assert status["correct_abstention_by_reference"]["unanswerable"] == {"value": 1.0, "numerator": 1, "denominator": 1}


def test_client_peak_rss_is_normalised_to_bytes_from_its_unit():
    """Issue #76: Linux ru_maxrss is kilobytes; it was reported as bytes. Unknown units are unavailable."""
    def rss(case_id, value, unit):
        record = make_record(case_id)
        record["resources"] = {"peak_rss": value, "peak_rss_unit": unit, "scope": "whole process, not this run alone"}
        return view_from_record(record)

    out = resources([rss("rca_001", 9_695_468, "kilobytes"), rss("rca_002", 100_000_000, "bytes")], [], {})["pipeline"]
    assert out["client_process_peak_rss_bytes"] == 9_695_468 * 1024
    assert out["client_process_peak_rss"]["runs_measured"] == 2 and out["client_process_peak_rss"]["reason"] is None
    assert out["client_process_peak_rss"]["source_units"] == ["bytes", "kilobytes"]
    assert "whole client process" in out["client_memory_scope"]
    only_bytes = resources([rss("rca_001", 100_000_000, "bytes")], [], {})["pipeline"]
    assert only_bytes["client_process_peak_rss_bytes"] == 100_000_000
    unknown = resources([rss("rca_001", 5, "pages"), view_from_record(make_record("rca_002") | {"resources": {}})],
                        [], {})["pipeline"]
    assert unknown["client_process_peak_rss_bytes"] is None
    assert unknown["client_process_peak_rss"]["reason"].startswith("unavailable") and "pages" in unknown["client_process_peak_rss"]["reason"]
    assert unknown["client_process_peak_rss"]["runs_unmeasured"] == 2


def test_pipeline_seconds_hold_every_recorded_stage():
    """Issue #76: retrieval, replay/assembly, projection, prompt, render, generation, validation and total."""
    record = make_record("rca_001", seconds=4.0)
    record["timings"] |= {"assembly": 0.2, "projection": 0.01, "prompt": 0.02, "render": 0.03}
    out = resources([view_from_record(record), view("rca_002", seconds=6.0)], [], {})["pipeline"]
    seconds = out["by_generator_kind"]["live"]["seconds"]
    assert list(seconds) == ["retrieval_at_snapshot_time", "assembly", "projection", "prompt", "render",
                             "generation", "validation", "total"]
    assert seconds["assembly"] == {"count": 1, "mean": 0.2, "median": 0.2, "max": 0.2}
    assert seconds["generation"]["count"] == 2 and seconds["generation"]["mean"] == 5.0
