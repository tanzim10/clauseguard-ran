"""Task 4.11: human review records checked against the saved runs."""

import csv
import json

import pytest
from rca_eval_helpers import make_record, write_runs

from clauseguard.eval.rca_review import (
    CaseReview,
    ReviewError,
    load_reviews,
    review_targets,
    summarize_reviews,
    write_review_template,
)


def record(case_id, run_id, digest):
    return make_record(case_id, run_id=run_id) | {"result_sha256": digest}


@pytest.fixture
def targets(tmp_path):
    write_runs(tmp_path / "base", [record("rca_001", "run-b1", "h-b1"), record("rca_002", "run-b2", "h-b2")])
    write_runs(tmp_path / "adapted", [record("rca_001", "run-a1", "h-a1")])
    return review_targets({"base": [tmp_path / "base"], "adapted": [tmp_path / "adapted"]})


def review(case_id="rca_001", run_id="run-b1", digest="h-b1", label="base", **extra):
    return {"case_id": case_id, "run_id": run_id, "result_sha256": digest, "label": label, "reviewer": "R",
            "reviewed_on": "2026-11-26", "verdict": "correct", "cause_verdict": "correct",
            "citation_verdict": "partially_correct", "notes": ""} | extra


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_valid_reviews_load_and_summarize_per_label_and_verdict(tmp_path, targets):
    path = write_jsonl(tmp_path / "review.jsonl", [
        review(), review("rca_002", "run-b2", "h-b2", verdict="incorrect", cause_verdict="incorrect"),
        review("rca_001", "run-a1", "h-a1", label="adapted", verdict=None, cause_verdict=None, citation_verdict=None,
               reviewer=None, reviewed_on=None)])
    summary = summarize_reviews(load_reviews(path, targets))
    assert summary["rows"] == 3 and summary["completed"] == 2 and summary["reviewers"] == ["R"]
    base = summary["by_label"]["base"]
    assert base["verdict"] == {"correct": 1, "partially_correct": 0, "incorrect": 1, "cannot_judge": 0}
    assert base["citation_verdict"]["partially_correct"] == 2
    assert summary["by_label"]["adapted"]["pending"] == 1


def test_unknown_run_id_is_rejected(tmp_path, targets):
    path = write_jsonl(tmp_path / "review.jsonl", [review(run_id="run-zz")])
    with pytest.raises(ReviewError, match="unknown run_id run-zz"):
        load_reviews(path, targets)


def test_changed_result_hash_is_rejected(tmp_path, targets):
    path = write_jsonl(tmp_path / "review.jsonl", [review(digest="stale")])
    with pytest.raises(ReviewError, match="result_sha256 of run run-b1 changed"):
        load_reviews(path, targets)


def test_wrong_case_wrong_label_and_duplicates_are_rejected(tmp_path, targets):
    path = write_jsonl(tmp_path / "review.jsonl", [review(case_id="rca_002"), review("rca_001", "run-a1", "h-a1"),
                                                   review(), review()])
    with pytest.raises(ReviewError) as exc:
        load_reviews(path, targets)
    message = str(exc.value)
    assert "is case rca_001, not rca_002" in message and "not part of configuration 'base'" in message
    assert "duplicate review" in message


def test_a_verdict_needs_a_reviewer_and_a_date():
    with pytest.raises(ValueError):
        CaseReview.model_validate(review(reviewer=None))
    with pytest.raises(ValueError):
        CaseReview.model_validate(review(verdict="maybe"))


@pytest.mark.parametrize("suffix", [".jsonl", ".csv"])
def test_blank_template_lists_every_run_loads_as_pending_and_is_never_overwritten(tmp_path, targets, suffix):
    path = write_review_template(targets, tmp_path / f"template{suffix}")
    reviews = load_reviews(path, targets)
    assert sorted((r.label, r.run_id) for r in reviews) == [("adapted", "run-a1"), ("base", "run-b1"), ("base", "run-b2")]
    assert not any(r.completed for r in reviews)
    if suffix == ".csv":
        assert next(csv.DictReader(path.open()))["result_sha256"] == "h-a1"
    with pytest.raises(FileExistsError):
        write_review_template(targets, path)


def test_review_status_follows_coverage_of_the_evaluated_runs(tmp_path, targets):
    blank = load_reviews(write_review_template(targets, tmp_path / "t.jsonl"), targets)
    assert summarize_reviews(blank, targets)["status"] == "pending"
    full = [review(), review("rca_002", "run-b2", "h-b2"), review("rca_001", "run-a1", "h-a1", label="adapted")]
    summary = summarize_reviews(load_reviews(write_jsonl(tmp_path / "r.jsonl", full), targets), targets)
    assert summary["status"] == "complete" and summary["coverage"]["value"] == 1.0
    assert summary["by_label"]["base"]["coverage"] == {"value": 1.0, "numerator": 2, "denominator": 2}
