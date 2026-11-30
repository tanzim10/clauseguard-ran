"""CLI: side-by-side report of final RCA configurations and the human-review template (Task 4.11).

    python -m clauseguard.cli.report_rca report --config base=artifacts/rca_eval/base \\
        --config adapted=artifacts/rca_eval/adapted --ineligible "text_rag=no approved incident text (12/12)" \\
        [--check check.json] [--manifest manifest.json] [--review review.jsonl] \\
        [--retrieval-eval artifacts/eval/<run>] --output artifacts/rca_report/<name>
    python -m clauseguard.cli.report_rca review-template --config base=artifacts/rca_eval/base \\
        --output artifacts/rca_review/review.csv

`report` reads the `eval_rca` outputs (metrics.json, eval.json) and writes report.json and
report.md to a new directory. A review file is checked against the saved runs first. Exit
status: 0 on success, 2 when the inputs are unusable.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from clauseguard.eval.rca_eval import retrieval_section
from clauseguard.eval.rca_report import (
    ReportInputs,
    build_report,
    load_config,
    load_optional,
    write_report,
)
from clauseguard.eval.rca_review import (
    ReviewError,
    load_reviews,
    summarize_reviews,
    targets_from_eval_dirs,
    write_review_template,
)
from clauseguard.eval.rca_runs import RunRecordError


def _pair(text: str) -> tuple[str, str]:
    label, sep, value = text.partition("=")
    if not sep or not label.strip() or not value.strip():
        raise argparse.ArgumentTypeError(f"expected label=value, got {text!r}")
    return label.strip(), value.strip()


def _configs(pairs: Sequence[tuple[str, str]]) -> dict[str, Path]:
    configs: dict[str, Path] = {}
    for label, path in pairs:
        if label in configs:
            raise ValueError(f"configuration {label!r} is given twice")
        configs[label] = Path(path)
    return configs


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare final RCA configurations and manage the human review.")
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("report", help="write report.json and report.md")
    report.add_argument("--config", type=_pair, action="append", required=True, metavar="LABEL=EVAL_DIR",
                        help="an eval_rca output directory per configuration label; repeat")
    report.add_argument("--ineligible", type=_pair, action="append", default=[], metavar="LABEL=REASON",
                        help="a configuration that was not run, with its reason; repeat")
    report.add_argument("--check", type=Path, help="`compare_rca check` output (ok, cohort, paired.violations, verify)")
    report.add_argument("--manifest", type=Path, help="`compare_rca freeze` run manifest JSON")
    report.add_argument("--review", type=Path, help="human review file (.jsonl or .csv), checked against the saved runs")
    report.add_argument("--retrieval-eval", type=Path, help="run_eval directory for shared spec_qa Recall@k and MRR")
    report.add_argument("--output", type=Path, required=True, help="new directory")
    template = commands.add_parser("review-template", help="write a blank review file for the evaluated runs")
    template.add_argument("--config", type=_pair, action="append", required=True, metavar="LABEL=EVAL_DIR")
    template.add_argument("--output", type=Path, required=True, help="new .jsonl or .csv file")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        configs = _configs(args.config)
        if args.command == "review-template":
            path = write_review_template(targets_from_eval_dirs(configs), args.output)
            print(f"review template: {path}")
            return 0
        if args.output.exists():
            raise FileExistsError("output directory exists; a report goes to a new directory")
        review = None
        if args.review:
            targets = targets_from_eval_dirs(configs)
            review = summarize_reviews(load_reviews(args.review, targets), targets)
        report = build_report(ReportInputs(
            configs=[load_config(label, path) for label, path in configs.items()], output_dir=args.output,
            ineligible=dict(args.ineligible), check=load_optional(args.check), manifest=load_optional(args.manifest),
            review_summary=review, retrieval=retrieval_section(args.retrieval_eval) if args.retrieval_eval else None))
    except (FileExistsError, FileNotFoundError, ReviewError, RunRecordError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    write_report(report, args.output)
    print(f"report: {args.output / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
