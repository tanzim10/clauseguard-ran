"""CLI: freeze, verify and check the final RCA comparison runs (Task 4.11).

    python -m clauseguard.cli.compare_rca freeze --spec comparison.json --output manifest.json \\
        --frozen-on 2026-11-26 [--eval-policy-sha256 SHA] [--references-sha256 SHA] [--judge-model ID]
        [--judge-policy POLICY_JSON]
    python -m clauseguard.cli.compare_rca verify --manifest manifest.json [--run LABEL=DIR ...]
    python -m clauseguard.cli.compare_rca check --spec comparison.json --output check.json [--manifest manifest.json]

`freeze` writes the sealed run manifest. `verify` reports every difference between that manifest
and the run directories now. `check` writes the cohort and the paired check (plus `verify` when a
manifest is given) to one JSON file. No generator is called.

Exit status: 0 when everything passes, 1 on violations, mismatches or an empty common test set,
2 when the command could not start.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from clauseguard.eval.rca_compare import (
    CohortError,
    CompareError,
    cohort,
    freeze_run_manifest,
    load_policy,
    load_run_manifest,
    load_runs,
    load_source_cases,
    load_spec,
    paired_check,
    records_by_label,
    verify_against_manifest,
    write_json,
)

START_ERRORS = (OSError, ValueError, KeyError, ValidationError)


def _run_dirs(values: Sequence[str]) -> dict[str, Path]:
    pairs = {}
    for value in values:
        label, sep, directory = value.partition("=")
        if not sep or not label or not directory:
            raise ValueError(f"--run takes LABEL=DIR, got {value!r}")
        pairs[label] = Path(directory)
    return pairs


def _freeze(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    judge = {"model": args.judge_model} if args.judge_model else None
    if args.judge_policy:
        judge = json.loads(args.judge_policy.read_text(encoding="utf-8"))["judge"]
        if args.judge_model and judge.get("model") != args.judge_model:
            raise SystemExit(f"--judge-model {args.judge_model} differs from the policy judge {judge.get('model')}")
    manifest = freeze_run_manifest(spec, args.output, frozen_on=args.frozen_on,
                                   eval_policy_sha256=args.eval_policy_sha256, judge=judge,
                                   references_sha256=args.references_sha256)
    print(json.dumps({"output": str(args.output), "manifest_sha256": manifest["manifest_sha256"],
                      "golden_check_ok": manifest["golden"]["check"]["ok"]}, indent=2, sort_keys=True))
    return 0


def _verify(args: argparse.Namespace) -> int:
    report = verify_against_manifest(load_run_manifest(args.manifest), _run_dirs(args.run))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


def _check(args: argparse.Namespace) -> int:
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; a check is written to a new file")
    spec = load_spec(args.spec)
    policy = load_policy(spec.policy_path)
    runs = load_runs(spec)
    records = records_by_label(runs)
    result: dict[str, Any] = {"spec_version": spec.version,
                              "load_notes": {label: run.notes for label, run in runs.items() if run.notes}}
    try:
        result["cohort"] = cohort(spec, records, policy)
    except CohortError as exc:
        result["cohort"] = {**exc.report, "ok": False, "error": str(exc)}
    result["paired"] = paired_check(spec, records, policy=policy, source_cases=load_source_cases(spec))
    if args.manifest:
        checked = {run.label: run.run_dir for run in spec.runs if run.run_dir is not None}
        result["verify"] = verify_against_manifest(load_run_manifest(args.manifest), checked,
                                                   labels=[run.label for run in spec.runs])
    result["ok"] = (result["cohort"].get("ok", True) and result["paired"]["ok"]
                    and result.get("verify", {}).get("ok", True))
    write_json(args.output, result)
    print(json.dumps({"output": str(args.output), "ok": result["ok"],
                      "violations": len(result["paired"]["violations"]),
                      "common_test": result["cohort"].get("common_by_split", {}).get("test")},
                     indent=2, sort_keys=True))
    return 0 if result["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze", help="write the sealed run manifest")
    freeze.add_argument("--spec", type=Path, required=True, help="comparison spec JSON")
    freeze.add_argument("--output", type=Path, required=True, help="new manifest file")
    freeze.add_argument("--frozen-on", required=True, help="freeze date, e.g. 2026-11-26")
    freeze.add_argument("--eval-policy-sha256", help="evaluation policy hash sealed with the manifest")
    freeze.add_argument("--references-sha256",
                        help="evaluation references hash (metrics.json references_sha256) sealed with the manifest")
    freeze.add_argument("--judge-model", help="judge model identity sealed with the manifest")
    freeze.add_argument("--judge-policy", type=Path,
                        help="an eval_rca policy.json; its judge block (model, rubric version and hash) is sealed")
    freeze.set_defaults(handler=_freeze)
    verify = sub.add_parser("verify", help="compare run directories with a frozen manifest")
    verify.add_argument("--manifest", type=Path, required=True)
    verify.add_argument("--run", action="append", default=[], help="LABEL=DIR overriding the recorded path")
    verify.set_defaults(handler=_verify)
    check = sub.add_parser("check", help="cohort and paired check")
    check.add_argument("--spec", type=Path, required=True, help="comparison spec JSON")
    check.add_argument("--output", type=Path, required=True, help="new check report file")
    check.add_argument("--manifest", type=Path, help="also verify against this frozen manifest")
    check.set_defaults(handler=_check)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except CompareError as exc:
        print(f"compare_rca {args.command} failed: {exc}", file=sys.stderr)
        return 2
    except START_ERRORS as exc:
        print(f"compare_rca {args.command} could not start: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
