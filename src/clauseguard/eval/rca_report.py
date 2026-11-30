"""Side-by-side report of the final RCA configurations (Task 4.11).

Reads what earlier steps saved and recomputes nothing that has a score: the `metrics.json` and
`eval.json` that `eval_rca` writes per configuration, optional paired-check/cohort and run-manifest
documents (any dict; missing keys degrade to "not provided"), an optional human review and an
optional spec_qa retrieval evaluation. It writes `report.json` and `report.md`.

Every ratio is shown with its numerator and denominator; a zero denominator is unavailable.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from clauseguard.eval.rca_eval import format_ratio
from clauseguard.eval.rca_review import ReviewError, eval_run_directories
from clauseguard.eval.rca_runs import RunRecordError, read_run_files

REPORT_VERSION = "rca-report-v1"
SPLITS = ("test", "dev")
EXAMPLES_PER_TAG = 3
LIMITATIONS = (
    "Faithfulness comes from one LLM judge and is provisional; it is not a human verdict.",
    ("Prior test exposure: the test cases were run and read while the Task 4.7 prompt and checks were developed, so "
     "this is a frozen comparison on exposed cases, not a clean held-out test."),
    ("Every configuration shares the same retrieval snapshots, so Recall@k and MRR are reported once; retrieval "
     "differences cannot explain differences between configurations."),
    "The local model is Qwen3.5-4B (base and LoRA-adapted), not the Qwen3-8B named in the plan.",
    ("Peak GPU memory is torch.cuda.max_memory_allocated of the whole generating process, not a per-case figure; "
     "hosted models report neither memory nor model latency."),
    "With revisions enabled, tokens and latency hold the last generation call of a run only.",
    ("Hosted generation time is wall clock around the provider call, including transport retries; local "
     "generation time is in-process model time. The two are not comparable as model speed."),
)
# metrics.json seconds key -> label in the Resources table, in pipeline order.
STAGE_LABELS = (("retrieval_at_snapshot_time", "retrieval at snapshot time (replayed, not re-run)"),
                ("assembly", "snapshot replay and assembly"), ("projection", "projection"), ("prompt", "prompt"),
                ("render", "render"), ("generation", "generation"), ("replay_loading", "replay loading"),
                ("validation", "validation"), ("total", "total"))
HOSTED_GPU = "unavailable: provider supplies no measurement"


@dataclass
class ConfigResult:
    """One evaluated configuration: its `metrics.json` and where its run records live."""

    label: str
    eval_dir: Path
    metrics: dict[str, Any]
    run_files: dict[str, Path] = field(default_factory=dict)
    note: str | None = None
    run_ids: list[str] | None = None


def load_config(label: str, eval_dir: Path | str) -> ConfigResult:
    """Read one `eval_rca` output; run record paths are optional (links degrade to a note)."""
    eval_dir = Path(eval_dir)
    metrics_path = eval_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"{label}: {metrics_path} does not exist")
    result = ConfigResult(label, eval_dir, json.loads(metrics_path.read_text()))
    try:
        directories, result.run_ids = eval_run_directories(eval_dir)
        result.run_files = {view.run_id: file for d in directories if d.exists() for file, view in read_run_files(d)}
        missing = [str(d) for d in directories if not d.exists()]
        if missing:
            result.note = f"run directories not found, their records are not linked: {missing}"
    except (ReviewError, RunRecordError) as exc:
        result.note = f"run record links unavailable: {exc}"
    return result


def load_optional(source: Mapping[str, Any] | Path | str | None) -> dict[str, Any] | None:
    if source is None:
        return None
    if isinstance(source, Mapping):
        return dict(source)
    return json.loads(Path(source).read_text())


# ------------------------------------------------------------------------- table rows


def _identification_cell(block: Mapping[str, Any], key: str = "exact_cause_set_accuracy") -> dict[str, Any]:
    """One exploratory identification ratio: the combined exact figure, or its exact-answered or abstention part."""
    exploratory = (block.get("identification") or {}).get("exploratory") or {}
    if exploratory.get("status") != "available":
        return {"status": exploratory.get("status", "unavailable"), "reason": exploratory.get("reason")}
    value = exploratory["with_failures"].get(key)
    if value is None:
        return {"status": "unavailable", "reason": f"metrics.json has no {key} (written before the split)"}
    return {"status": "available", **value}


def _identification_cells(block: Mapping[str, Any]) -> dict[str, Any]:
    """Exact answers, accepted abstentions and their sum (the combined exact cause-set accuracy)."""
    return {"exact_answered_exploratory": _identification_cell(block, "exact_answered"),
            "accepted_abstention_exploratory": _identification_cell(block, "accepted_abstention"),
            "exact_cause_set_accuracy_exploratory": _identification_cell(block)}


def _unanswerable(status: Mapping[str, Any]) -> Any:
    """Correct abstention over the unanswerable cases: a fixed denominator, the headline figure."""
    return (status.get("correct_abstention_by_reference") or {}).get("unanswerable")


def _generators(resources: Mapping[str, Any]) -> dict[str, Any]:
    return (resources or {}).get("by_generator") or {}


def _latency(resources: Mapping[str, Any]) -> list[dict[str, Any]]:
    out = []
    for model, gen in _generators(resources).items():
        stats = gen.get("latency_seconds")
        source = "model"
        if not isinstance(stats, dict):
            stats, source = gen.get("generation_wall_seconds") or {}, "wall_clock"
        out.append({"generator": model, "source": source, "mean": stats.get("mean"), "median": stats.get("median"),
                    "count": stats.get("count", 0)})
    return out


def _gpu(resources: Mapping[str, Any]) -> list[dict[str, Any]]:
    out = []
    for model, gen in _generators(resources).items():
        peak = gen.get("peak_gpu_memory")
        out.append({"generator": model, "peak_bytes": peak.get("peak_bytes"), "runs_measured": peak.get("runs_measured")}
                   if isinstance(peak, dict) else {"generator": model, "peak_bytes": None, "reason": peak})
    return out


def judging_ran(metrics: Mapping[str, Any]) -> bool:
    """False for an evaluation without judgments (--no-judge): its judge ratios are 0/N, not a measurement."""
    judge = (metrics.get("resources") or {}).get("judge")
    if isinstance(judge, Mapping) and "judgments" in judge:
        return bool(judge["judgments"])
    return bool(set((metrics.get("support") or {}).get("status_counts") or {}) - {"not_judged"})


def metrics_row(label: str, split: str, block: Mapping[str, Any], resources: Mapping[str, Any] | None,
                judged: bool = True) -> dict[str, Any]:
    """One comparison row from an evaluation block (the top level of metrics.json or one of its splits)."""
    status, structure = block.get("status") or {}, (block.get("structure") or {}).get("successful_only") or {}
    support = block.get("support") or {}
    resources = resources or {}
    return {
        "label": label, "split": split, "eligible": True,
        "runs": status.get("runs"), "answered": status.get("answered"), "abstained": status.get("abstained"),
        "failed": status.get("failed"),
        **_identification_cells(block),
        "citation_coverage": structure.get("citation_coverage"),
        "cause_link_coverage": structure.get("cause_link_coverage"),
        "judging": "run" if judged else "not_run",
        "provisional_faithfulness": support.get("provisional_faithfulness"),
        "judgment_coverage": support.get("judgment_coverage"),
        "latency_seconds": _latency(resources),
        "peak_gpu_memory": _gpu(resources),
        "tokens": {"prompt": resources.get("prompt_tokens"), "completion": resources.get("completion_tokens")},
    }


def config_rows(config: ConfigResult) -> list[dict[str, Any]]:
    """The all-cases row and a row per test/dev split; a missing split block reads as unavailable."""
    metrics = config.metrics
    judged = judging_ran(metrics)
    rows = [metrics_row(config.label, "all", metrics, (metrics.get("resources") or {}).get("pipeline"), judged)]
    splits = metrics.get("by_split") or {}
    for split in SPLITS:
        block = splits.get(split)
        rows.append(metrics_row(config.label, split, block, block.get("resources"), judged) if block else
                    {"label": config.label, "split": split, "eligible": True,
                     "unavailable_reason": "no runs of this split" if "by_split" in metrics else
                     "metrics.json has no by_split block (written before rca-eval-v2)"})
    return rows


def _peak_gpu(resources: Mapping[str, Any]) -> Any:
    gpu = resources.get("gpu_memory")
    if isinstance(gpu, Mapping):
        return dict(gpu)
    locations = {g.get("location") for g in _generators(resources).values()}
    if locations and "local" not in locations:
        return HOSTED_GPU
    return gpu or "unavailable: not recorded"


def resources_row(label: str, split: str, resources: Mapping[str, Any]) -> dict[str, Any]:
    """Per-stage seconds by generator kind, peak GPU memory and client process peak RSS for one block."""
    rss = resources.get("client_process_peak_rss")
    return {
        "label": label, "split": split,
        "stages": {kind: {key: block["seconds"][key] for key, _ in STAGE_LABELS if key in block.get("seconds", {})}
                   for kind, block in (resources.get("by_generator_kind") or {}).items()},
        "peak_gpu_memory": _peak_gpu(resources),
        "client_rss_bytes": resources.get("client_process_peak_rss_bytes") if isinstance(rss, Mapping) else None,
        "client_rss_reason": (rss.get("reason") if isinstance(rss, Mapping) else
                              "unavailable: metrics.json predates peak RSS unit normalisation"),
        "client_rss_scope": resources.get("client_memory_scope"),
    }


def resources_rows(config: ConfigResult) -> list[dict[str, Any]]:
    """The all-cases row and a row per test/dev split, read from metrics.json."""
    metrics = config.metrics
    rows = [resources_row(config.label, "all", (metrics.get("resources") or {}).get("pipeline") or {})]
    splits = metrics.get("by_split") or {}
    for split in SPLITS:
        block = splits.get(split)
        rows.append(resources_row(config.label, split, block.get("resources") or {}) if block else
                    {"label": config.label, "split": split,
                     "unavailable_reason": "no runs of this split" if "by_split" in metrics else
                     "metrics.json has no by_split block (written before rca-eval-v2)"})
    return rows


ORACLE_NOTE = ("always_abstain abstains with each case's first allowed abstention reason, so it never gives a "
               "disallowed reason: it is an oracle on the reason, an upper bound for abstaining, not a real system.")


def evaluated_cases(config: ConfigResult) -> dict[str, str]:
    """Case ID -> split of the evaluated golden cases (fixtures excluded, as in by_split and the baselines)."""
    return {row["case_id"]: row.get("split") or "unknown" for row in config.metrics.get("cases", [])
            if row.get("case_status") != "fixture"}


def reference_groups(configs: Sequence[ConfigResult]) -> dict[str | None, list[ConfigResult]]:
    """Configurations grouped by the references they were scored against (metrics.json references_sha256)."""
    groups: dict[str | None, list[ConfigResult]] = {}
    for config in configs:
        groups.setdefault(config.metrics.get("references_sha256"), []).append(config)
    return groups


def _baseline_sources(configs: Sequence[ConfigResult]) -> list[tuple[ConfigResult, list[str], int, str | None]]:
    """Per reference hash, the configuration whose baselines cover the union of that group's cases.

    Baselines depend on the references and the evaluated cases only. When no configuration of a group
    covers the union, each configuration's own baselines are kept, with how many cases they cover.
    """
    out = []
    for digest, group in reference_groups([c for c in configs if c.metrics.get("baselines")]).items():
        union = set().union(*(evaluated_cases(c) for c in group))
        full = next((c for c in group if set(evaluated_cases(c)) == union), None)
        labels = [c.label for c in group]
        if full is not None:
            out.append((full, labels, len(union), digest))
        else:
            out += [(c, [c.label], len(union), digest) for c in group]
    return out


def baseline_rows(configs: Sequence[ConfigResult]) -> list[dict[str, Any]]:
    """Reference baselines per reference hash, over the union of the evaluated cases (see `_baseline_sources`)."""
    sources = _baseline_sources(configs)
    several = len({digest for _, _, _, digest in sources}) > 1
    rows = []
    for source, labels, union, digest in sources:
        covered = len(evaluated_cases(source))
        suffix = f" [references {str(digest)[:12]}: {', '.join(labels)}]" if several else ""
        if covered != union:
            suffix += f" (over {covered} of {union} cases, from {source.label})"
        for name, baseline in source.metrics["baselines"].items():
            for split, block in [("all", baseline["overall"]), *[(s, baseline["by_split"].get(s)) for s in SPLITS]]:
                if block:
                    status = block["status"]
                    rows.append({"label": f"baseline: {name}{suffix}", "split": split, "baseline": True,
                                 "definition": baseline.get("definition"), "references_sha256": digest,
                                 "configurations": labels, "runs": block["cases"],
                                 "answered": status["answered"], "abstained": status["abstained"],
                                 "failed": 0, **_identification_cells(block),
                                 "false_abstention": status["false_abstention"],
                                 "correct_abstention": status["correct_abstention"],
                                 "correct_abstention_unanswerable": _unanswerable(status),
                                 "note": ORACLE_NOTE if name == "always_abstain" else None})
    return rows


def ineligible_rows(ineligible: Mapping[str, str], exclusions: Sequence[Mapping[str, Any]],
                    evaluated: Sequence[str]) -> list[dict[str, Any]]:
    """Ineligible configurations: declared ones, plus any excluded in the manifest that has no evaluation."""
    reasons = dict(ineligible)
    by_config: dict[str, list[str]] = {}
    for item in exclusions:
        name = item.get("configuration") or item.get("label")
        if name and name not in evaluated and name not in reasons:
            by_config.setdefault(name, []).append(str(item.get("reason") or "no reason recorded"))
    for name, items in by_config.items():
        reasons[name] = "; ".join(f"{r} ({items.count(r)} cases)" for r in dict.fromkeys(items))
    return [{"label": name, "split": "all", "eligible": False, "reason": reason} for name, reason in sorted(reasons.items())]


# ------------------------------------------------------------------- other sections


def decision_counts(config: ConfigResult) -> dict[str, Any]:
    status, support = config.metrics.get("status") or {}, config.metrics.get("support") or {}
    return {
        "label": config.label,
        "false_abstention": status.get("false_abstention"),
        "correct_abstention_unanswerable": _unanswerable(status),
        "correct_abstention": status.get("correct_abstention"),
        "abstention_reasons": status.get("abstention_reasons", {}),
        "failed_by_stage": status.get("failed_by_stage", {}),
        "judging": "run" if judging_ran(config.metrics) else "not_run",
        "judge_status_counts": support.get("status_counts", {}),
        "judge_decision_counts": support.get("decision_counts", {}),
    }


def _claim_evidence(record: Mapping[str, Any], claim_ids: Sequence[str] | None) -> list[str]:
    claims = (record.get("parsed_output") or {}).get("claims", [])
    chosen = [c for c in claims if claim_ids is None or c.get("claim_id") in claim_ids]
    return sorted({e for c in chosen for e in c.get("evidence_ids", [])})


CLAUSE_TAGS = ("retrieval_miss", "corpus_gap")


def _tag_claims(tag: Mapping[str, Any]) -> list[str] | None:
    evidence = tag.get("evidence") or {}
    if "claims_with_invalid_links" in evidence:
        return list(evidence["claims_with_invalid_links"])
    if "judge_decisions" in evidence:
        return list(evidence["judge_decisions"])
    return None


def record_link(path: Path, output_dir: Path) -> str:
    """A run record path relative to the report directory, or absolute when they share only the filesystem root."""
    target, base = Path(path).resolve(), Path(output_dir).resolve()
    common = Path(os.path.commonpath([target, base])) if target.anchor == base.anchor else None
    if common is None or common == Path(common.anchor):
        return str(target)
    return os.path.relpath(target, base)


def error_examples(config: ConfigResult, output_dir: Path, per_tag: int = EXAMPLES_PER_TAG) -> list[dict[str, Any]]:
    """Representative error tags (test split first, then by case) with record links and cited evidence IDs."""
    rank = {s: i for i, s in enumerate(SPLITS)}
    cases = sorted(config.metrics.get("cases", []), key=lambda r: (rank.get(r.get("split"), len(rank)), r["case_id"]))
    taken: dict[str, int] = {}
    out = []
    for row in cases:
        for tag in row.get("tags", []):
            name = tag["tag"] + (" (provisional)" if tag.get("provisional") else "")
            if taken.get(name, 0) >= per_tag:
                continue
            taken[name] = taken.get(name, 0) + 1
            path = config.run_files.get(row["run_id"])
            record = json.loads(path.read_text()) if path else {}
            claims = _tag_claims(tag)
            cites = bool(record) and tag["tag"] not in CLAUSE_TAGS and tag["tag"] != "execution_failure"
            out.append({"label": config.label, "tag": name, "case_id": row["case_id"], "split": row.get("split"),
                        "run_id": row["run_id"],
                        "run_record": record_link(path, output_dir) if path else None,
                        "claims": claims, "evidence_ids": _claim_evidence(record, claims) if cites else [],
                        "evidence": tag.get("evidence")})
    return out


def retrieval_block(retrieval: Mapping[str, Any] | None, configs: Sequence[ConfigResult]) -> dict[str, Any]:
    """Shared spec_qa Recall@k and MRR, preferring the test split cohort when the run_eval output has it."""
    source = retrieval if retrieval and retrieval.get("status") == "included" else next(
        (c.metrics["retrieval"] for c in configs if (c.metrics.get("retrieval") or {}).get("status") == "included"), None)
    if not source:
        return {"status": "not_run", "reason": (retrieval or {}).get("reason", "no spec_qa evaluation was given")}
    metrics = source["metrics"]
    cohorts = metrics.get("cohorts") or {}
    splits = set((cohorts.get("split") or {}).keys())
    by_type = cohorts.get("type") or {}
    # run_eval mixes spec_qa and rca rows in its headline; the spec_qa cohort is only split-pure when the run
    # itself was restricted to one split.
    if "spec_qa" in by_type and len(splits) <= 1:
        split_name = next(iter(splits), "unknown")
        chosen, scope = by_type["spec_qa"], f"spec_qa rows, {split_name} split"
    else:
        test = (cohorts.get("split") or {}).get("test")
        chosen, scope = (test, "test split, spec_qa and rca rows mixed") if test else (metrics, "all rows, mixed types")
    block = chosen.get("retrieval") or {}
    rca = (by_type.get("rca") or {}).get("retrieval") or {}
    return {"status": "included", "source": source.get("source"), "scope": scope,
            "rows": (block.get("denominators") or {}).get("answerable"), "headline": block.get("headline"),
            "rca_rows": (rca.get("denominators") or {}).get("answerable"), "rca_headline": rca.get("headline")}


COHORT_SUMMARY_KEYS = ("ok", "error", "eligible_runs", "ineligible_runs", "common_by_split", "status_counts",
                       "unknown_cases")


def check_summary(check: Mapping[str, Any]) -> dict[str, Any]:
    """The `compare_rca check` output: overall `ok`, `paired.violations`, the cohort and the optional `verify`."""
    paired, cohort, verify = check.get("paired") or {}, check.get("cohort") or {}, check.get("verify")
    violations = paired.get("violations")
    return {"passed": check.get("ok"), "paired_ok": paired.get("ok"),
            "violations": violations if violations is not None else "not provided",
            "cohort": {k: cohort[k] for k in COHORT_SUMMARY_KEYS if k in cohort} or "not provided",
            "exclusions": _exclusions(check), "load_notes": check.get("load_notes") or {},
            "verify": {"ok": verify.get("ok"), "mismatches": verify.get("mismatches", [])} if verify else "not provided",
            "manifest_sha256": (verify or {}).get("manifest_sha256")}


def manifest_records(manifest: Mapping[str, Any], configs: Sequence[ConfigResult]) -> dict[str, Any]:
    """Per label: do the evaluated run IDs equal the records the manifest froze, and the eval policy its hash?"""
    runs, sealed_policy = manifest.get("runs") or {}, manifest.get("eval_policy_sha256")
    sealed_references = manifest.get("references_sha256")
    out = {}
    for config in configs:
        section = runs.get(config.label)
        frozen = sorted((section or {}).get("records", {}).values())
        out[config.label] = {
            "in_manifest": section is not None,
            "records_match": None if config.run_ids is None or section is None else sorted(config.run_ids) == frozen,
            "eval_policy_matches": None if not sealed_policy else config.metrics.get("policy_sha256") == sealed_policy,
            "references_match": None if not sealed_references
            else config.metrics.get("references_sha256") == sealed_references}
    return out


def cohort_block(check: Mapping[str, Any] | None, manifest: Mapping[str, Any] | None,
                 configs: Sequence[ConfigResult]) -> dict[str, Any]:
    """Paired-check and manifest summary, plus a local check that every configuration scored the same cases."""
    case_sets = {c.label: sorted(r["case_id"] for r in c.metrics.get("cases", [])) for c in configs}
    reference = next(iter(case_sets.values()), [])
    out: dict[str, Any] = {
        "cases_per_configuration": {k: len(v) for k, v in case_sets.items()},
        "same_cases_in_every_configuration": all(v == reference for v in case_sets.values()),
        "check": "not provided", "manifest": "not provided",
    }
    if check is not None:
        out["check"] = check_summary(check)
    if manifest is not None:
        sha = manifest.get("manifest_sha256")
        claimed = (check or {}).get("verify", {}).get("manifest_sha256")
        out["manifest"] = {"manifest_sha256": sha, "not_run": sorted(label for label, run in (manifest.get("runs") or {}).items()
                                                                     if run.get("status") == "not_run"),
                           "matches_check": None if not (sha and claimed) else sha == claimed,
                           "runs": manifest_records(manifest, configs)}
    return out


def _exclusions(check: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Every (case, run label) the cohort excluded, with its reason (`missing_run_record`, `policy_ineligible:*`)."""
    cases = ((check or {}).get("cohort") or {}).get("cases") or {}
    return [{"label": label, "case_id": case_id, "reason": entry.get("reason")}
            for case_id, case in sorted(cases.items()) for label, entry in sorted((case.get("runs") or {}).items())
            if entry.get("status") == "excluded"]


def report_warnings(cohort: Mapping[str, Any], configs: Sequence[ConfigResult]) -> list[str]:
    """Problems that make the comparison table untrustworthy; shown at the top of report.md."""
    out = []
    if len({c.metrics.get("references_sha256") for c in configs}) > 1:
        out.append("The configurations were scored against different references (overlay or golden rows differ); "
                   "baselines are shown per reference hash.")
    if not cohort["same_cases_in_every_configuration"]:
        out.append(f"The configurations scored different case sets {cohort['cases_per_configuration']}; their rows "
                   "are not over the same cases.")
    check = cohort["check"]
    if isinstance(check, Mapping):
        if check["passed"] is not True:
            out.append(f"The paired check did not pass (ok={check['passed']}).")
        if isinstance(check["violations"], list) and check["violations"]:
            out.append(f"The paired check has {len(check['violations'])} violations.")
        if isinstance(check["verify"], Mapping) and check["verify"]["ok"] is not True:
            out.append("The run directories differ from the frozen manifest (see verify mismatches).")
        missing = [e for e in check["exclusions"] if not str(e["reason"]).startswith("policy_ineligible")]
        if missing:
            out.append(f"Eligible cases dropped from the common cohort: {missing}.")
    manifest = cohort["manifest"]
    if isinstance(manifest, Mapping):
        if manifest["matches_check"] is False:
            out.append("The manifest is not the one the paired check verified.")
        for label, run in manifest["runs"].items():
            if not run["in_manifest"] or run["records_match"] is False:
                out.append(f"{label}: the evaluated runs are not the records the manifest froze.")
            if run["eval_policy_matches"] is False:
                out.append(f"{label}: scored with an evaluation policy other than the one the manifest sealed.")
            if run.get("references_match") is False:
                out.append(f"{label}: scored against references other than the ones the manifest sealed.")
    return out


def generation_block(config: ConfigResult) -> dict[str, Any]:
    """Model ids, generation settings and completions that reached max_tokens (possibly truncated)."""
    resources = config.metrics.get("resources") or {}
    settings = resources.get("settings") or {}
    return {"models": settings.get("generator_models"),
            "settings": [json.loads(item) for item in settings.get("generation_settings", [])],
            "max_tokens_reached": (resources.get("pipeline") or {}).get("max_tokens_reached")}


def _caps_limitation(configs: Sequence[ConfigResult]) -> list[str]:
    caps = {c.label: sorted({s.get("max_tokens") for s in generation_block(c)["settings"]}, key=str) for c in configs}
    if len({cap for values in caps.values() for cap in values}) <= 1:
        return []
    shown = "; ".join(f"{label}: {', '.join(map(str, values)) or 'unknown'}" for label, values in caps.items())
    return [(f"The generation token caps (max_tokens) differ between runs ({shown}). A completion that reached its "
             "cap may be cut short, so a difference can come from the cap rather than the model; see the share of "
             "completions at max_tokens under Generation settings.")]


@dataclass
class ReportInputs:
    configs: Sequence[ConfigResult]
    output_dir: Path
    ineligible: Mapping[str, str] = field(default_factory=dict)
    check: Mapping[str, Any] | None = None
    manifest: Mapping[str, Any] | None = None
    review_summary: Mapping[str, Any] | None = None
    retrieval: Mapping[str, Any] | None = None


def build_report(inputs: ReportInputs) -> dict[str, Any]:
    """The deterministic comparison document behind `report.json` and `report.md`."""
    configs = inputs.configs
    exclusions = _exclusions(inputs.check)
    cohort = cohort_block(inputs.check, inputs.manifest, configs)
    provenance = next((c.metrics["reference_provenance"] for c in configs if c.metrics.get("reference_provenance")), {})
    evaluated = max((len(c.metrics.get("cases", [])) for c in configs), default=0)
    return {
        "version": REPORT_VERSION,
        "evaluation_status": "exploratory_provisional",
        "human_review_status": _review_status(inputs.review_summary),
        "configurations": {c.label: {"eval_dir": str(c.eval_dir), "policy_version": c.metrics.get("policy_version"),
                                     "policy_sha256": c.metrics.get("policy_sha256"), "note": c.note,
                                     "references_sha256": c.metrics.get("references_sha256"),
                                     "generation": generation_block(c),
                                     "blockers": c.metrics.get("blockers", [])} for c in configs},
        "policy_versions_agree": len({c.metrics.get("policy_sha256") for c in configs}) <= 1,
        "references_agree": len({c.metrics.get("references_sha256") for c in configs}) <= 1,
        "warnings": report_warnings(cohort, configs),
        "comparison": [row for c in configs for row in config_rows(c)],
        "resources": [row for c in configs for row in resources_rows(c)],
        "baselines": baseline_rows(configs),
        "ineligible": ineligible_rows(inputs.ineligible, exclusions, [c.label for c in configs]),
        "retrieval": retrieval_block(inputs.retrieval, configs),
        "decisions": [decision_counts(c) for c in configs],
        "errors": [e for c in configs for e in error_examples(c, inputs.output_dir)],
        "error_tag_counts": {c.label: c.metrics.get("error_tags", {}) for c in configs},
        "cohort": cohort,
        "reference_provenance": provenance,
        "human_review": dict(inputs.review_summary) if inputs.review_summary else {"status": "not provided"},
        "limitations": [_size_limitation(configs), *LIMITATIONS, *_caps_limitation(configs),
                        _abstention_only_limitation(provenance, evaluated)],
    }


def _size_limitation(configs: Sequence[ConfigResult]) -> str:
    """Set size over the union of every configuration's evaluated cases, per split."""
    cases: dict[str, str] = {}
    for config in configs:
        cases.update(evaluated_cases(config))
    counts: dict[str, int] = {}
    for split in cases.values():
        counts[split] = counts.get(split, 0) + 1
    sizes = ", ".join(f"{count} {split}" for split, count in sorted(counts.items())) or "unknown"
    differ = len({frozenset(evaluated_cases(c)) for c in configs}) > 1
    scope = "; union over configurations whose case sets differ" if differ else ""
    return (f"The evaluated set is small ({sizes} cases{scope}), and cases that share a recording family are not "
            "independent, so a difference of one or two cases is not evidence of a real difference.")


def _abstention_only_limitation(provenance: Mapping[str, Any], cases: int) -> str:
    count = provenance.get("abstention_only", 0)
    return (f"{count} of {cases} evaluated cases have abstention-only references. With abstention-only references the "
            "golden set measures calibration and abstention, not category identification; compare against the "
            "always-abstain baseline.")


# ---------------------------------------------------------------------------- markdown


def _gib(value: int | None) -> str:
    return "unavailable" if value is None else f"{value / 2**30:.2f} GiB"


def _join(items: Sequence[str]) -> str:
    return "<br>".join(items) if items else "unavailable"


def _cell(item: Mapping[str, Any]) -> str:
    return format_ratio(item) if item.get("status") == "available" else f"{item.get('status')}: {item.get('reason')}"


def _identification_md(row: Mapping[str, Any]) -> list[str]:
    return [_cell(row[key]) for key in ("exact_answered_exploratory", "accepted_abstention_exploratory",
                                        "exact_cause_set_accuracy_exploratory")]


def _judged(row: Mapping[str, Any], key: str) -> str:
    return "not run" if row.get("judging") == "not_run" else format_ratio(row[key])


def _row_cells(row: Mapping[str, Any]) -> list[str]:
    latency = _join([f"{x['generator']}: {'unavailable' if x['mean'] is None else format(x['mean'], '.2f') + ' s'} "
                     f"({x['source']}, n={x['count']})" for x in row["latency_seconds"]])
    gpu = _join([f"{x['generator']}: {_gib(x['peak_bytes'])}" + (f" ({x['runs_measured']} runs)" if x["peak_bytes"] else "")
                 for x in row["peak_gpu_memory"]])
    tokens = row["tokens"]
    return [row["label"], row["split"], f"{row['answered']}/{row['abstained']}/{row['failed']} of {row['runs']}",
            *_identification_md(row), format_ratio(row["citation_coverage"]), format_ratio(row["cause_link_coverage"]),
            _judged(row, "provisional_faithfulness"), _judged(row, "judgment_coverage"), latency, gpu,
            f"{tokens['prompt']}/{tokens['completion']}"]


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    def clean(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *["| " + " | ".join(clean(c) for c in row) + " |" for row in rows]]


IDENTIFICATION_HEADER = ("Exact answered (exploratory)", "Accepted abstentions (exploratory)",
                         "Correct = exact answered + accepted abstentions (exploratory)")
COMPARISON_HEADER = ("Configuration", "Split", "Answered/abstained/failed", *IDENTIFICATION_HEADER,
                     "Citation coverage", "Cause-link coverage", "Provisional faithfulness", "Judgment coverage",
                     "Latency (mean)", "Peak GPU memory", "Tokens prompt/completion")


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [f"# Final RCA comparison ({report['evaluation_status']}, review {report['human_review_status']})", ""]
    if not report["policy_versions_agree"]:
        lines += ["**Warning:** the configurations were scored with different evaluation policies.", ""]
    lines += [line for warning in report.get("warnings", []) for line in (f"**Warning:** {warning}", "")]
    lines += ["## Comparison", ""]
    rows = []
    for row in report["comparison"]:
        rows.append(_row_cells(row) if "unavailable_reason" not in row else
                    [row["label"], row["split"], "unavailable: " + row["unavailable_reason"],
                     *[""] * (len(COMPARISON_HEADER) - 3)])
    for row in report["ineligible"]:
        rows.append([row["label"], row["split"], f"ineligible: {row['reason']}",
                     *["not run"] * (len(COMPARISON_HEADER) - 3)])
    lines += _table(COMPARISON_HEADER, rows)
    lines += ["", ("Correct counts a case when the run answered with exactly an acceptable cause set (exact answered) "
                   "or abstained where the reference accepts an abstention with that reason (accepted abstentions)."),
              *_generation_md(report["configurations"])]
    lines += ["", "## Reference baselines (computed from the references, not runs)", ""]
    lines += _table(("Baseline", "Split", "Answered/abstained of cases", *IDENTIFICATION_HEADER, "False abstention",
                     "Correct abstention (unanswerable cases)", "Correct abstention (secondary, variable denominator)"),
                    [[r["label"], r["split"], f"{r['answered']}/{r['abstained']} of {r['runs']}",
                      *_identification_md(r), format_ratio(r["false_abstention"]),
                      format_ratio(r.get("correct_abstention_unanswerable")), format_ratio(r["correct_abstention"])]
                     for r in report["baselines"]] or [["none", *[""] * 8]])
    notes = list(dict.fromkeys(r["note"] for r in report["baselines"] if r.get("note")))
    lines += ["", *[f"Note: {note}" for note in notes]] if notes else []
    lines += _resources_md(report.get("resources") or [])
    lines += _retrieval_md(report["retrieval"])
    lines += ["", "## Abstentions, failures and judge decisions", ""]
    lines += [("Correct abstention (unanswerable cases) is the headline: accepted abstentions over the cases whose "
               "reference is unanswerable, the same denominator for every configuration. The secondary figure adds "
               "abstentions on cases that also accept an answer, so its denominator depends on how often a run "
               "abstained."), ""]
    lines += _table(("Configuration", "False abstention", "Correct abstention (unanswerable cases)",
                     "Correct abstention (secondary, variable denominator)", "Abstention reasons", "Failed by stage",
                     "Judge status", "Judge decisions"),
                    [[d["label"], format_ratio(d["false_abstention"]), format_ratio(d.get("correct_abstention_unanswerable")),
                      format_ratio(d["correct_abstention"]),
                      json.dumps(d["abstention_reasons"], sort_keys=True), json.dumps(d["failed_by_stage"], sort_keys=True),
                      *(["not run"] * 2 if d.get("judging") == "not_run" else
                        [json.dumps(d["judge_status_counts"], sort_keys=True),
                         json.dumps(d["judge_decision_counts"], sort_keys=True)])] for d in report["decisions"]])
    lines += ["", "## Errors (representative examples)", ""]
    lines += [("Evidence IDs are those cited by the tagged claims (all cited IDs for a generation miss); clause tags "
               "list the clauses instead."), ""]
    lines += _table(("Configuration", "Tag", "Case", "Split", "Run record", "Claims", "Evidence IDs", "Detail"),
                    [[e["label"], e["tag"], e["case_id"], e["split"],
                      f"[{e['run_id'][:12]}]({e['run_record']})" if e["run_record"] else f"{e['run_id'][:12]} (record not found)",
                      ", ".join(e["claims"] or []) or "-", ", ".join(e["evidence_ids"]) or "-", _detail(e["evidence"])]
                     for e in report["errors"]] or [["none", "", "", "", "", "", "", ""]])
    lines += ["", "## Cohort and manifest", "", "```json", json.dumps(report["cohort"], indent=2, sort_keys=True), "```"]
    lines += ["", "## Reference provenance", "", "```json",
              json.dumps(report["reference_provenance"] or "not recorded", indent=2, sort_keys=True), "```"]
    lines += ["", "## Review of the final outputs", ""] + _review_md(report["human_review"])
    lines += ["", "## Limitations", "", *[f"- {item}" for item in report["limitations"]], ""]
    return "\n".join(lines)


def _generation_md(configurations: Mapping[str, Any]) -> list[str]:
    rows = []
    for label, config in configurations.items():
        generation = config.get("generation") or {}
        settings = generation.get("settings") or [{}]
        for item in settings:
            rows.append([label, ", ".join(generation.get("models") or []) or "unknown",
                         *[item.get(key, "unknown") for key in ("max_tokens", "temperature", "top_p")],
                         format_ratio(generation.get("max_tokens_reached"))])
    return ["", "## Generation settings", "",
            "A completion at max_tokens (completion_tokens >= max_tokens) may have been cut short.", "",
            *_table(("Configuration", "Model id", "max_tokens", "temperature", "top_p",
                     "Completions at max_tokens (all settings)"), rows)]


def _seconds(stats: Mapping[str, Any] | None) -> str:
    if not stats or not stats.get("count"):
        return "not recorded (n=0)"
    return f"{stats['mean']:.3f} / {stats['median']:.3f} / {stats['max']:.3f} (n={stats['count']})"


def _gpu_md(peak: Any) -> str:
    if isinstance(peak, Mapping):
        return f"{_gib(peak.get('peak_bytes'))} ({peak.get('runs_measured')} runs)"
    return str(peak)


def _resources_md(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = ["", "## Resources", "",
             ("Seconds per pipeline stage as mean / median / max (n = runs that recorded the stage). Retrieval was "
              "timed when the snapshot was taken; evaluation replays the snapshot and does not re-run retrieval."), ""]
    latency, memory = [], []
    for row in rows:
        if "unavailable_reason" in row:
            latency.append([row["label"], row["split"], "-", "unavailable: " + row["unavailable_reason"],
                            *[""] * (len(STAGE_LABELS) - 1)])
            memory.append([row["label"], row["split"], "unavailable: " + row["unavailable_reason"], "", ""])
            continue
        for kind, stages in row["stages"].items():
            latency.append([row["label"], row["split"], kind, *[_seconds(stages.get(key)) for key, _ in STAGE_LABELS]])
        rss = _gib(row["client_rss_bytes"]) if row["client_rss_bytes"] is not None else row["client_rss_reason"]
        memory.append([row["label"], row["split"], _gpu_md(row["peak_gpu_memory"]), rss, row["client_rss_scope"] or ""])
    lines += _table(("Configuration", "Split", "Generator kind", *[label + " (s)" for _, label in STAGE_LABELS]), latency)
    lines += ["", *_table(("Configuration", "Split", "Peak GPU memory", "Client process peak RSS", "RSS scope"), memory)]
    return lines


def _detail(evidence: Any, limit: int = 160) -> str:
    text = json.dumps(evidence, sort_keys=True)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _retrieval_md(block: Mapping[str, Any]) -> list[str]:
    lines = ["", "## Shared retrieval (spec_qa)", ""]
    if block["status"] != "included":
        return lines + [f"Not included: {block.get('reason')}."]
    headline = block.get("headline") or {}
    shown = {k: v for k, v in headline.items() if k == "mrr" or k.startswith("clause_recall@")}
    rca = {k: v for k, v in (block.get("rca_headline") or {}).items() if k == "mrr" or k.startswith("clause_recall@")}
    rows = [[k, "unavailable" if v is None else f"{v:.3f}",
             ("unavailable" if rca.get(k) is None else f"{rca[k]:.3f}") if rca else "not given"] for k, v in sorted(shown.items())]
    return lines + [(f"Scope: {block['scope']}, means over {block['rows']} answerable rows (source {block['source']}). "
                     f"The rca column is the retrieval of the golden RCA cases' expected clauses ({block.get('rca_rows')} rows), "
                     "shown apart because run_eval's headline mixes both types."), "",
                    *_table(("Metric", "spec_qa", "rca"), rows)]


def _review_md(summary: Mapping[str, Any]) -> list[str]:
    if summary.get("status") == "not provided":
        return ["No review file was given; the review is pending."]
    rows = [[label, format_ratio(b.get("coverage")), *[b["verdict"][v] for v in ("correct", "partially_correct",
                                                                                   "incorrect", "cannot_judge")]]
            for label, b in summary["by_label"].items()]
    reviewers = ", ".join(summary["reviewers"]) or "none recorded"
    return [f"Status {summary.get('status')}, coverage {format_ratio(summary.get('coverage'))}; reviewers: {reviewers}.", "",
            *_table(("Configuration", "Completed", "Correct", "Partially correct", "Incorrect", "Cannot judge"), rows)]


def write_report(report: Mapping[str, Any], output_dir: Path) -> None:
    """Write into a new directory; an existing report is never overwritten."""
    output_dir.mkdir(parents=True)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (output_dir / "report.md").write_text(render_markdown(report))


def _review_status(summary: Mapping[str, Any] | None) -> str:
    return (summary or {}).get("status", "pending")
