"""Human review of final RCA runs (Task 4.11).

A review row judges one saved run of one configuration. It names the run by `run_id` and the
`result_sha256` it saw, so a review can never be silently attached to a rerun: loading checks
every row against the saved run records and refuses unknown runs and changed results.

A blank template (JSONL or CSV) lists the runs to review; rows without a verdict stay pending.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from clauseguard.eval.rca_runs import load_run_records, read_run_files

VERDICTS = ("correct", "partially_correct", "incorrect", "cannot_judge")
Verdict = Literal["correct", "partially_correct", "incorrect", "cannot_judge"]
FIELDS = ("label", "case_id", "run_id", "result_sha256", "reviewer", "reviewed_on", "verdict", "cause_verdict",
          "citation_verdict", "notes")


class ReviewError(ValueError):
    """A review file is malformed or does not match the saved runs."""


class CaseReview(BaseModel):
    """One reviewer's verdict on one saved run; the verdict fields stay empty until reviewed."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    run_id: str
    result_sha256: str
    label: str | None = None
    reviewer: str | None = None
    reviewed_on: date | None = None
    verdict: Verdict | None = None
    cause_verdict: Verdict | None = None
    citation_verdict: Verdict | None = None
    notes: str = ""

    @field_validator("label", "reviewer", "reviewed_on", "verdict", "cause_verdict", "citation_verdict", mode="before")
    @classmethod
    def _blank_is_none(cls, value: Any) -> Any:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("notes", mode="before")
    @classmethod
    def _notes_text(cls, value: Any) -> Any:
        return "" if value is None else value

    @model_validator(mode="after")
    def _complete_when_judged(self) -> CaseReview:
        if self.verdict is None and (self.cause_verdict or self.citation_verdict):
            raise ValueError("cause_verdict or citation_verdict given without an overall verdict")
        if self.verdict is not None and (not self.reviewer or self.reviewed_on is None):
            raise ValueError("a verdict needs a reviewer and reviewed_on")
        return self

    @property
    def completed(self) -> bool:
        return self.verdict is not None

    @property
    def key(self) -> tuple[str, str]:
        return self.case_id, self.label or self.run_id


@dataclass(frozen=True)
class ReviewTarget:
    """One evaluated run that a reviewer may judge."""

    label: str | None
    case_id: str
    run_id: str
    result_sha256: str | None
    path: Path


def review_targets(runs: Mapping[str, Sequence[Path | str]], run_ids: Sequence[str] | None = None) -> list[ReviewTarget]:
    """The surviving run of every case per configuration label (as the evaluator chooses it)."""
    targets = []
    for label, directories in runs.items():
        paths = {view.run_id: file for directory in directories for file, view in read_run_files(directory)}
        for view in load_run_records(directories):
            if run_ids is None or view.run_id in run_ids:
                targets.append(ReviewTarget(label, view.case_id, view.run_id, view.result_sha256, paths[view.run_id]))
    return targets


def eval_run_directories(eval_dir: Path | str) -> tuple[list[Path], list[str]]:
    """Run directories and evaluated run IDs recorded in an `eval_rca` output (`eval.json`)."""
    path = Path(eval_dir) / "eval.json"
    if not path.is_file():
        raise ReviewError(f"{path} does not exist")
    doc = json.loads(path.read_text())
    return [Path(d) for d in doc.get("run_directories", [])], list(doc.get("run_ids", []))


def targets_from_eval_dirs(configs: Mapping[str, Path | str]) -> list[ReviewTarget]:
    """Review targets for every labelled evaluation directory, limited to the runs it evaluated."""
    targets = []
    for label, eval_dir in configs.items():
        directories, run_ids = eval_run_directories(eval_dir)
        missing = [str(d) for d in directories if not d.exists()]
        if missing or not directories:
            raise ReviewError(f"{label}: run directories not found: {missing or 'none recorded in eval.json'}")
        targets += review_targets({label: directories}, run_ids)
    return targets


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    raise ReviewError(f"{path}: a review file is .jsonl or .csv")


def load_reviews(path: Path | str, targets: Sequence[ReviewTarget]) -> list[CaseReview]:
    """Load and check a review file against the saved runs; every problem is reported at once."""
    known: dict[str, list[ReviewTarget]] = {}
    for target in targets:
        known.setdefault(target.run_id, []).append(target)
    reviews, errors, seen = [], [], set()
    for number, row in enumerate(_read_rows(Path(path)), start=1):
        try:
            review = CaseReview.model_validate(row)
        except ValidationError as exc:
            errors.append(f"row {number}: {exc.errors()[0]['msg']} ({exc.errors()[0]['loc']})")
            continue
        errors += [f"row {number}: {problem}" for problem in _mismatches(review, known.get(review.run_id, []))]
        if review.key in seen:
            errors.append(f"row {number}: duplicate review for {review.key}")
        seen.add(review.key)
        reviews.append(review)
    if errors:
        raise ReviewError("; ".join(errors))
    return reviews


def _mismatches(review: CaseReview, candidates: Sequence[ReviewTarget]) -> list[str]:
    if not candidates:
        return [f"unknown run_id {review.run_id}"]
    matching = [t for t in candidates if review.label is None or t.label == review.label]
    if not matching:
        return [f"run {review.run_id} is not part of configuration {review.label!r}"]
    target = matching[0]
    problems = []
    if target.case_id != review.case_id:
        problems.append(f"run {review.run_id} is case {target.case_id}, not {review.case_id}")
    if target.result_sha256 != review.result_sha256:
        problems.append(f"result_sha256 of run {review.run_id} changed (saved {target.result_sha256})")
    return problems


def summarize_reviews(reviews: Sequence[CaseReview], targets: Sequence[ReviewTarget] | None = None) -> dict[str, Any]:
    """Verdict counts and coverage per configuration label; pending rows are counted, never guessed.

    With `targets`, coverage is completed reviews over evaluated runs and the status is `pending`
    (none completed), `partial` or `complete` (every evaluated run has a completed review).
    """
    labels = sorted({r.label or "unlabelled" for r in reviews} | {t.label or "unlabelled" for t in targets or ()})
    by_label: dict[str, Any] = {}
    for label in labels:
        mine = [r for r in reviews if (r.label or "unlabelled") == label]
        done = [r for r in mine if r.completed]
        runs = None if targets is None else sum((t.label or "unlabelled") == label for t in targets)
        by_label[label] = {
            "rows": len(mine),
            "completed": len(done),
            "pending": len(mine) - len(done),
            "coverage": _coverage(len(done), runs),
            **{name: {v: sum(getattr(r, name) == v for r in done) for v in VERDICTS}
               for name in ("verdict", "cause_verdict", "citation_verdict")},
        }
    completed = sum(r.completed for r in reviews)
    runs = None if targets is None else len(targets)
    return {
        "status": "pending" if not completed else "complete" if runs is not None and completed >= runs else "partial",
        "rows": len(reviews),
        "completed": completed,
        "coverage": _coverage(completed, runs),
        "reviewers": sorted({r.reviewer for r in reviews if r.reviewer}),
        "by_label": by_label,
        "unjudged_parts": dict(Counter(name for r in reviews if r.completed
                                       for name in ("cause_verdict", "citation_verdict") if getattr(r, name) is None)),
    }


def _coverage(completed: int, runs: int | None) -> dict[str, Any]:
    if runs is None:
        return {"value": None, "numerator": completed, "denominator": None, "unavailable_reason": "runs not given"}
    return {"value": completed / runs if runs else None, "numerator": completed, "denominator": runs}


def write_review_template(targets: Sequence[ReviewTarget], path: Path | str) -> Path:
    """A blank review file (.jsonl or .csv) with one pending row per run; never overwrites."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; a review template is written to a new file")
    if path.suffix not in (".jsonl", ".csv"):
        raise ReviewError(f"{path}: a review file is .jsonl or .csv")
    rows = [{"label": t.label, "case_id": t.case_id, "run_id": t.run_id, "result_sha256": t.result_sha256 or "",
             "reviewer": None, "reviewed_on": None, "verdict": None, "cause_verdict": None,
             "citation_verdict": None, "notes": ""} for t in sorted(targets, key=lambda t: (t.label or "", t.case_id))]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    else:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows({k: "" if v is None else v for k, v in row.items()} for row in rows)
    return path
