"""Final RCA comparison set-up: frozen run manifest, cohort and paired check (Task 4.11).

The comparison has labelled runs over the same golden RCA cases. Each run is a ``run_rca`` output
directory (``index.json`` plus ``runs/*.json``); the record a case uses is the one ``index.json``
lists. The label comes from the comparison spec, never from the record: the untuned control's
records say ``base_llm_full`` with a local model id.

- ``freeze_run_manifest`` pins the golden release, the RCA policy, the retrieval identity and,
  per run, the model, prompt, generation and record identity, plus the evaluation policy and
  references hashes, and seals the result.
- ``cohort`` lists the cases every eligible run covers, with a reason for each exclusion.
- ``paired_check`` matches cases by ID and rejects any difference between runs other than the
  ones their configurations declare. Ablation prompts are recomputed with the pipeline's own
  projection and prompt builder.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from clauseguard.datasets.scenarios import DEFAULT_RELEASE
from clauseguard.eval.rca_runs import RunRecordError, load_run_records
from clauseguard.eval.release import RCA_POLICY_FILE, ReleasePaths, ReleaseReport, check_release
from clauseguard.llm.lora import QWEN35_4B_REVISION, QuantConfig
from clauseguard.rca.contracts import EvidencePacket
from clauseguard.rca.evidence import _digest
from clauseguard.rca.pipeline import (
    FULL_CONFIGURATIONS,
    Configuration,
    ExperimentConfig,
    PipelineFailure,
    RcaCase,
    RcaRunRecord,
    assemble,
    check_projection,
    project_packet,
)
from clauseguard.rca.prompts import SYSTEM_PROMPTS, build_rca_messages, prompt_sha256
from clauseguard.rca.training_release import DEFAULT_TOKENIZER

MANIFEST_VERSION = "rca-comparison-manifest-v1"
CHECK_VERSION = "rca-paired-check-v1"
COHORT_VERSION = "rca-cohort-v1"
ADAPTER_MARK = "+adapter:"
# Run-record configuration -> rca_policy.json configuration key.
POLICY_KEYS: dict[str, str] = {
    "base_llm_full": "kpi_text_base", "adapted_slm_full": "kpi_text_slm",
    "text_rag": "text_rag", "kpi_summary_rag": "kpi_minimal_text_rag",
}
SHARED_FIELDS = ("source_packet_sha256", "audits_sha256", "snapshot_id", "snapshot_state",
                 "retrieval_manifest_sha256", "prompt_version", "taxonomy_id", "taxonomy", "context_budget_chars",
                 # Validation and run rules change outcomes without changing the prompt.
                 "checks_version", "contract_version", "config.run_kind", "config.numeric_policy",
                 "config.revisions", "config.label_guided", "config.fallback_models")
# Fields the pipeline leaves out of result_sha256 (run_id covers everything but itself).
RESULT_EXCLUDED = {"run_id", "result_sha256", "created_at", "timings", "resources"}
FULL_FIELDS = ("prompt_sha256", "messages")
GENERATION_FIELDS = ("temperature", "top_p", "max_tokens", "seed")
LOCAL_FIELDS = ("base_model", "revision", "quantization")
UNPINNED_PATH_KEYS = ("run_dir",)
Role = Literal["reference", "adapted", "control", "ablation"]


class CompareError(ValueError):
    """A spec, run directory or manifest cannot be used for the comparison."""


class CohortError(CompareError):
    """The common test cohort is empty; ``report`` keeps every exclusion."""

    def __init__(self, message: str, report: dict[str, Any]):
        super().__init__(message)
        self.report = report


class ComparisonRun(BaseModel):
    """One labelled run; ``run_dir`` is ``None`` only for a configuration the policy never allows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str = Field(min_length=1)
    configuration: Configuration
    role: Role
    run_dir: Path | None = None
    model_id: str | None = None
    model_id_prefix: str | None = None
    local: bool = False

    @model_validator(mode="after")
    def check_role(self) -> ComparisonRun:
        full = self.configuration in FULL_CONFIGURATIONS
        if (self.role == "ablation") == full:
            raise ValueError(f"{self.label}: role {self.role} does not fit configuration {self.configuration}")
        if self.role == "adapted" and self.configuration != "adapted_slm_full":
            raise ValueError(f"{self.label}: the adapted run must be adapted_slm_full")
        if self.role == "control" and self.configuration != "base_llm_full":
            raise ValueError(f"{self.label}: the untuned control runs as base_llm_full")
        return self


class ComparisonSpec(BaseModel):
    """The labelled runs and the inputs they must share."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(min_length=1)
    runs: tuple[ComparisonRun, ...] = Field(min_length=1)
    golden_dir: Path = Path("data/golden")
    corpus_manifest: Path = Path("data/corpus/manifest.csv")
    scenario_release: Path = DEFAULT_RELEASE
    policy_file: Path | None = None
    # The run_rca inputs; with all four, the paired check rebuilds every prompt from the source packets.
    retrieval_manifest: Path | None = None
    packets: Path | None = None
    audits: Path | None = None
    snapshot_run_dir: Path | None = None
    eval_policy_sha256: str | None = None
    references_sha256: str | None = None
    judge: dict[str, Any] | None = None

    @model_validator(mode="after")
    def check_runs(self) -> ComparisonSpec:
        labels = [run.label for run in self.runs]
        if len(set(labels)) != len(labels):
            raise ValueError("run labels must be unique")
        roles = Counter(run.role for run in self.runs)
        if roles["reference"] != 1 or roles["adapted"] > 1 or roles["control"] > 1:
            raise ValueError("a comparison has one reference run and at most one adapted and one control run")
        inputs = (self.packets, self.audits, self.snapshot_run_dir)
        if any(inputs) and not (all(inputs) and self.retrieval_manifest):
            raise ValueError("packets, audits, snapshot_run_dir and retrieval_manifest go together")
        return self

    @property
    def policy_path(self) -> Path:
        return self.policy_file or self.golden_dir / RCA_POLICY_FILE

    def run(self, role: Role) -> ComparisonRun | None:
        return next((run for run in self.runs if run.role == role), None)


class LoadedRun(BaseModel):
    """A run directory: its index, the record per case the index lists, and loading notes."""

    model_config = ConfigDict(extra="forbid")

    run_dir: Path
    index: dict[str, Any]
    index_sha256: str
    records: dict[str, RcaRunRecord]
    notes: list[str] = Field(default_factory=list)


# ------------------------------------------------------------------ loading


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_spec(path: Path) -> ComparisonSpec:
    try:
        return ComparisonSpec.model_validate_json(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise CompareError(f"comparison spec {path}: {exc}") from exc


def load_policy(path: Path) -> dict[str, Any]:
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(policy.get("cases"), dict) or not policy.get("minimal_question"):
        raise CompareError(f"{path} is not an RCA policy with cases and a minimal question")
    return policy


def load_run_dir(run_dir: Path) -> LoadedRun:
    """Read the record ``index.json`` lists per case; every record must carry the index's config."""
    run_dir = Path(run_dir)
    index_path = run_dir / "index.json"
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
        rows = index["runs"]
    except (OSError, ValueError, KeyError) as exc:
        raise CompareError(f"{run_dir}: not a run_rca output directory ({exc})") from exc
    records: dict[str, RcaRunRecord] = {}
    for row in rows:
        if row["case_id"] in records:
            raise CompareError(f"{run_dir}: index lists case {row['case_id']} twice")
        path = run_dir / "runs" / f"{row['run_id']}.json"
        try:
            record = RcaRunRecord.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            raise CompareError(f"{path}: {exc}") from exc
        if record.run_id != row["run_id"] or record.case_id != row["case_id"]:
            raise CompareError(f"{path}: record identity differs from index.json")
        if record.config_sha256 != index.get("config_sha256"):
            raise CompareError(f"{path}: record config differs from the run's index.json config")
        records[row["case_id"]] = record
    return LoadedRun(run_dir=run_dir, index=index, index_sha256=file_sha256(index_path), records=records,
                     notes=_selection_notes(run_dir, records))


def _selection_notes(run_dir: Path, records: Mapping[str, RcaRunRecord]) -> list[str]:
    """Extra attempts in ``runs/`` and any case where the evaluator's loader would pick another record."""
    listed = {record.run_id for record in records.values()}
    notes = [f"{run_dir}: run record {path.stem} is not listed in index.json (an earlier attempt)"
             for path in sorted((run_dir / "runs").glob("*.json")) if path.stem not in listed]
    try:
        views = load_run_records([run_dir])
    except RunRecordError as exc:
        return [*notes, f"{run_dir}: the evaluator's run loader cannot read this directory: {exc}"]
    notes += [f"{run_dir}: evaluator loader picks {view.run_id} for {view.case_id}, index.json lists "
              f"{records[view.case_id].run_id}"
              for view in views if view.case_id in records and view.run_id != records[view.case_id].run_id]
    return notes


def load_runs(spec: ComparisonSpec, run_dirs: Mapping[str, Path] | None = None) -> dict[str, LoadedRun]:
    """Load every run that has a directory; ``run_dirs`` overrides the spec's paths by label."""
    overrides = run_dirs or {}
    return {run.label: load_run_dir(overrides.get(run.label, run.run_dir)) for run in spec.runs
            if overrides.get(run.label, run.run_dir) is not None}


def records_by_label(runs: Mapping[str, LoadedRun]) -> dict[str, dict[str, RcaRunRecord]]:
    return {label: dict(run.records) for label, run in runs.items()}


def load_source_cases(spec: ComparisonSpec) -> dict[str, RcaCase] | None:
    """The run_rca cases (source packet, audits, snapshot) when the spec names them."""
    if spec.packets is None:
        return None
    from clauseguard.cli.run_rca import load_cases
    from clauseguard.rca.retrieval import load_manifest_record

    manifest = load_manifest_record(spec.retrieval_manifest)
    cases = load_cases(packets=spec.packets, audits=spec.audits, run_dir=spec.snapshot_run_dir,
                       manifest=manifest)
    return {case.case_id: case for case in cases}


# ------------------------------------------------------------------ model identity


def base_model(model_id: str) -> str:
    return model_id.split(ADAPTER_MARK, 1)[0]


def adapter_from_model_id(model_id: str) -> str | None:
    return model_id.split(ADAPTER_MARK, 1)[1] if ADAPTER_MARK in model_id else None


def local_identity(model_id: str) -> dict[str, Any]:
    """Revision and quantization ``LocalGenerator`` uses; run records do not carry them."""
    base = base_model(model_id)
    return {"base_model": base, "revision": QWEN35_4B_REVISION if base == DEFAULT_TOKENIZER else None,
            "quantization": QuantConfig().model_dump(mode="json"),
            "source": "derived from code constants (QWEN35_4B_REVISION, QuantConfig) at freeze time"}


def _is_local(run: ComparisonRun, index: Mapping[str, Any]) -> bool:
    return run.local or "local_model" in index


def model_problems(run: ComparisonRun, record: RcaRunRecord) -> list[tuple[str, Any, Any]]:
    """(field, expected, actual) for every model-identity mismatch of one record."""
    model_id = record.config.model_id
    problems = []
    if run.model_id is not None and model_id != run.model_id:
        problems.append(("model_id", run.model_id, model_id))
    if run.model_id_prefix is not None and not model_id.startswith(run.model_id_prefix):
        problems.append(("model_id_prefix", run.model_id_prefix, model_id))
    for name in ("requested_model", "served_model"):
        value = getattr(record, name)
        if value is not None and value != model_id:
            problems.append((name, model_id, value))
    adapter = adapter_from_model_id(model_id)
    if run.role == "adapted" and adapter is None:
        problems.append(("adapter_sha256", "an adapter in the model id", None))
    if run.role == "control" and adapter is not None:
        problems.append(("adapter_sha256", None, adapter))
    used = (record.usage or {}).get("adapter_sha256", adapter)
    if used != adapter:
        problems.append(("usage.adapter_sha256", adapter, used))
    return problems


# ------------------------------------------------------------------ manifest


def _sorted_set(values: Sequence[Any]) -> list[Any]:
    return sorted({value for value in values if value is not None})


def run_section(run: ComparisonRun, loaded: LoadedRun | None) -> dict[str, Any]:
    """Pinned identity of one run; a run without a directory is recorded as not run."""
    spec = run.model_dump(mode="json")
    if loaded is None:
        return {"spec": spec, "status": "not_run"}
    config = ExperimentConfig.model_validate(loaded.index["config"])
    records = loaded.records.values()
    case_runs = {case_id: record.run_id for case_id, record in sorted(loaded.records.items())}
    local = local_identity(config.model_id) if _is_local(run, loaded.index) else None
    return {
        "spec": spec, "status": "run", "run_dir": str(loaded.run_dir), "index_sha256": loaded.index_sha256,
        "config_sha256": loaded.index["config_sha256"], "generator": loaded.index.get("generator"),
        "local_model": loaded.index.get("local_model"), "run_kind": config.run_kind,
        "configuration": config.configuration, "model_id": config.model_id,
        "requested_models": _sorted_set([r.requested_model for r in records]),
        "served_models": _sorted_set([r.served_model for r in records]),
        "local": local, "adapter_sha256": adapter_from_model_id(config.model_id),
        "prompt_version": config.prompt_version,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPTS[config.prompt_version].encode()).hexdigest(),
        "generation": config.generation.model_dump(mode="json"),
        "context_budget_chars": config.context_budget_chars,
        "taxonomy": config.taxonomy.model_dump(mode="json"), "minimal_question": config.minimal_question,
        "records": case_runs, "records_sha256": _digest(case_runs),
        "retrieval_manifest_sha256": _sorted_set([r.retrieval_manifest_sha256 for r in records]),
        "snapshot_ids": _sorted_set([r.snapshot_id for r in records]),
    }


def _check_run_against_spec(run: ComparisonRun, loaded: LoadedRun) -> None:
    config = ExperimentConfig.model_validate(loaded.index["config"])
    if config.configuration != run.configuration:
        raise CompareError(f"{run.label}: run directory has configuration {config.configuration}, "
                           f"spec says {run.configuration}")
    for record in loaded.records.values():
        problems = model_problems(run, record)
        if problems:
            raise CompareError(f"{run.label}: {record.case_id} model identity: {problems}")


def _golden_section(spec: ComparisonSpec, checker: Callable[[ReleasePaths], ReleaseReport]) -> dict[str, Any]:
    paths = ReleasePaths(spec.golden_dir, spec.corpus_manifest, spec.scenario_release)
    report = checker(paths)
    recorded = json.loads(paths.manifest.read_text(encoding="utf-8"))
    return {"golden_dir": str(spec.golden_dir), "release_id": recorded.get("release_id"),
            "manifest_file_sha256": file_sha256(paths.manifest), "files": recorded.get("files", {}),
            "check": {"ok": report.ok, "complete": report.complete, "problems": list(report.problems),
                      "incomplete": list(report.incomplete)}}


def _policy_section(spec: ComparisonSpec, golden_files: Mapping[str, Any]) -> dict[str, Any]:
    policy = load_policy(spec.policy_path)
    digest = file_sha256(spec.policy_path)
    pinned = (golden_files.get(RCA_POLICY_FILE) or {}).get("sha256")
    return {"path": str(spec.policy_path), "sha256": digest, "version": policy.get("version"),
            "minimal_question": policy["minimal_question"], "golden_manifest_sha256": pinned,
            "matches_golden_manifest": pinned == digest}


def _retrieval_section(spec: ComparisonSpec, runs: Mapping[str, LoadedRun]) -> dict[str, Any]:
    records = [record for run in runs.values() for record in run.records.values()]
    section: dict[str, Any] = {
        "manifest_sha256": _sorted_set([r.retrieval_manifest_sha256 for r in records]),
        "snapshot_ids": _sorted_set([r.snapshot_id for r in records])}
    if spec.retrieval_manifest is not None:
        sealed = json.loads(Path(spec.retrieval_manifest).read_text(encoding="utf-8"))["manifest_sha256"]
        section["manifest_file"] = {"path": str(spec.retrieval_manifest), "manifest_sha256": sealed,
                                    "file_sha256": file_sha256(spec.retrieval_manifest)}
    return section


def _seal(body: dict[str, Any]) -> dict[str, Any]:
    body = {key: value for key, value in body.items() if key != "manifest_sha256"}
    return {**body, "manifest_sha256": _digest(body)}


def build_run_manifest(spec: ComparisonSpec, *, frozen_on: str, eval_policy_sha256: str | None = None,
                       judge: Mapping[str, Any] | None = None, run_dirs: Mapping[str, Path] | None = None,
                       release_checker: Callable[[ReleasePaths], ReleaseReport] | None = None,
                       references_sha256: str | None = None) -> dict[str, Any]:
    """The sealed manifest, without writing it. Refuses runs that do not fit the spec or policy."""
    runs = load_runs(spec, run_dirs)
    policy = load_policy(spec.policy_path)
    for run in spec.runs:
        if run.label in runs:
            _check_run_against_spec(run, runs[run.label])
        elif _eligible_cases(policy, run.configuration):
            raise CompareError(f"{run.label} has no run directory but the policy allows it for "
                               f"{sorted(_eligible_cases(policy, run.configuration))}")
    golden = _golden_section(spec, release_checker or check_release)
    retrieval = _retrieval_section(spec, runs)
    sealed = retrieval.get("manifest_file", {}).get("manifest_sha256")
    if sealed is not None and retrieval["manifest_sha256"] not in ([], [sealed]):
        raise CompareError(f"runs used retrieval manifests {retrieval['manifest_sha256']}, spec names {sealed}")
    return _seal({
        "version": MANIFEST_VERSION, "spec_version": spec.version, "frozen_on": frozen_on,
        "golden": golden, "policy": _policy_section(spec, golden["files"]), "retrieval": retrieval,
        "runs": {run.label: run_section(run, runs.get(run.label)) for run in spec.runs},
        "eval_policy_sha256": eval_policy_sha256 or spec.eval_policy_sha256,
        "references_sha256": references_sha256 or spec.references_sha256,
        "judge": dict(judge) if judge is not None else spec.judge,
    })


def write_json(path: Path, value: Any) -> None:
    """Stable JSON; an existing file is never overwritten."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; a frozen or checked file is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def freeze_run_manifest(spec: ComparisonSpec, output: Path, *, frozen_on: str,
                        eval_policy_sha256: str | None = None, judge: Mapping[str, Any] | None = None,
                        run_dirs: Mapping[str, Path] | None = None,
                        release_checker: Callable[[ReleasePaths], ReleaseReport] | None = None,
                        references_sha256: str | None = None) -> dict[str, Any]:
    """Build, seal and write the run manifest; the eval policy, references and judge are sealed with it."""
    manifest = build_run_manifest(spec, frozen_on=frozen_on, eval_policy_sha256=eval_policy_sha256, judge=judge,
                                  run_dirs=run_dirs, release_checker=release_checker,
                                  references_sha256=references_sha256)
    write_json(output, manifest)
    return manifest


def load_run_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("version") != MANIFEST_VERSION:
        raise CompareError(f"{path} is not an {MANIFEST_VERSION} record")
    return manifest


def _diff(expected: Any, actual: Any, path: str) -> list[dict[str, Any]]:
    if isinstance(expected, dict) and isinstance(actual, dict):
        out = []
        for key in sorted(set(expected) | set(actual)):
            if key not in UNPINNED_PATH_KEYS:
                out += _diff(expected.get(key), actual.get(key), f"{path}.{key}")
        return out
    return [] if expected == actual else [{"path": path, "expected": expected, "actual": actual}]


def verify_against_manifest(manifest: Mapping[str, Any], run_dirs: Mapping[str, Path] | None = None, *,
                            labels: Sequence[str] | None = None) -> dict[str, Any]:
    """Every difference between the sealed manifest and the run directories (and pinned files) now.

    ``labels`` are the run labels the caller compares; a different set in the manifest is a mismatch.
    """
    mismatches: list[dict[str, Any]] = []
    if labels is not None and sorted(labels) != sorted(manifest["runs"]):
        mismatches.append({"path": "runs", "expected": sorted(manifest["runs"]), "actual": sorted(labels)})
    if _seal(dict(manifest))["manifest_sha256"] != manifest.get("manifest_sha256"):
        mismatches.append({"path": "manifest_sha256", "expected": "sealed content",
                           "actual": "manifest edited after it was frozen"})
    overrides = run_dirs or {}
    loaded: dict[str, LoadedRun] = {}
    for label, section in manifest["runs"].items():
        run = ComparisonRun.model_validate(section["spec"])
        directory = overrides.get(label, section.get("run_dir"))
        current: LoadedRun | None = None
        if directory is not None:
            try:
                current = loaded[label] = load_run_dir(Path(directory))
            except CompareError as exc:
                mismatches.append({"path": f"runs.{label}", "expected": "a readable run directory",
                                   "actual": str(exc)})
                continue
        mismatches += _diff(section, run_section(run, current), f"runs.{label}")
    records = [r for run in loaded.values() for r in run.records.values()]
    for name, values in (("manifest_sha256", [r.retrieval_manifest_sha256 for r in records]),
                         ("snapshot_ids", [r.snapshot_id for r in records])):
        mismatches += _diff(manifest["retrieval"][name], _sorted_set(values), f"retrieval.{name}")
    mismatches += _file_mismatches(manifest)
    return {"ok": not mismatches, "manifest_sha256": manifest.get("manifest_sha256"), "mismatches": mismatches}


def _file_mismatches(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Re-hash the policy, the golden manifest and the retrieval manifest at their recorded paths."""
    golden_manifest = Path(manifest["golden"]["golden_dir"]) / "manifest.json"
    pinned = [("policy.sha256", manifest["policy"]["path"], manifest["policy"]["sha256"]),
              ("golden.manifest_file_sha256", golden_manifest, manifest["golden"]["manifest_file_sha256"])]
    if "manifest_file" in manifest["retrieval"]:
        item = manifest["retrieval"]["manifest_file"]
        pinned.append(("retrieval.manifest_file.file_sha256", item["path"], item["file_sha256"]))
    out = []
    for name, path, expected in pinned:
        actual = file_sha256(Path(path)) if Path(path).is_file() else f"missing file {path}"
        if actual != expected:
            out.append({"path": name, "expected": expected, "actual": actual})
    return out


# ------------------------------------------------------------------ cohort


def _eligible_cases(policy: Mapping[str, Any], configuration: str) -> set[str]:
    key = POLICY_KEYS[configuration]
    return {case_id for case_id, case in policy["cases"].items() if case["configurations"][key]["eligible"]}


def _exclusion(policy: Mapping[str, Any], case_id: str, configuration: str,
               record: RcaRunRecord | None) -> dict[str, Any]:
    entry = policy["cases"][case_id]["configurations"][POLICY_KEYS[configuration]]
    if not entry["eligible"]:
        return {"status": "excluded", "reason": f"policy_ineligible:{entry.get('reason', 'unspecified')}",
                "record_present": record is not None}
    if record is None:
        return {"status": "excluded", "reason": "missing_run_record"}
    response = record.response
    return {"status": "included", "run_id": record.run_id, "execution_status": response.execution_status,
            "execution_stage": response.execution_stage, "failed_before_prompt": record.prompt_sha256 is None}


def cohort(spec: ComparisonSpec, records: Mapping[str, Mapping[str, RcaRunRecord]],
           policy: Mapping[str, Any]) -> dict[str, Any]:
    """Cases every eligible run covers, per-run exclusions with reasons, and the common test set."""
    runs = {run.label: run for run in spec.runs}
    eligible = [label for label, run in runs.items() if _eligible_cases(policy, run.configuration)]
    cases: dict[str, Any] = {}
    for case_id, case in sorted(policy["cases"].items()):
        entries = {label: _exclusion(policy, case_id, run.configuration, records.get(label, {}).get(case_id))
                   for label, run in runs.items()}
        common = all(entries[label]["status"] == "included" for label in eligible)
        cases[case_id] = {"split": case["membership"]["split"], "common": common, "runs": entries}
    common_ids = [case_id for case_id, case in cases.items() if case["common"]]
    by_split = {split: [c for c in common_ids if cases[c]["split"] == split] for split in ("dev", "test")}
    report = {
        "version": COHORT_VERSION, "ok": bool(by_split["test"]), "eligible_runs": eligible,
        "ineligible_runs": {label: "policy_ineligible_for_every_case" for label in runs if label not in eligible},
        "cases": cases, "common": common_ids, "common_by_split": by_split,
        "unknown_cases": {label: sorted(set(by_case) - set(policy["cases"]))
                          for label, by_case in records.items() if set(by_case) - set(policy["cases"])},
        "status_counts": {label: _status_counts(cases, label) for label in eligible},
    }
    if not by_split["test"]:
        raise CohortError(f"the common test set is empty (common cases: {common_ids})", report)
    return report


def _status_counts(cases: Mapping[str, Any], label: str) -> dict[str, Any]:
    """Execution status over the common cases; failed-before-prompt cases stay in the denominator."""
    entries = [case["runs"][label] for case in cases.values() if case["common"]]
    return {"cases": len(entries),
            "execution_status": dict(Counter(entry["execution_status"] for entry in entries)),
            "failed_before_prompt": sum(entry["failed_before_prompt"] for entry in entries)}


# ------------------------------------------------------------------ paired check


class Expected(BaseModel):
    """What the pipeline would record for one configuration, recomputed from the base packet."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    projected_packet_sha256: str | None = None
    prompt_sha256: str | None = None
    messages: list[dict[str, str]] | None = None
    reason: str | None = None


def expected_prompt(base: EvidencePacket | None, snapshot_state: str | None, config: ExperimentConfig) -> Expected:
    """Mirror ``RcaPipeline._execute`` up to the prompt: projection, projection check, early exits, messages."""
    if base is None or snapshot_state != "completed":
        return Expected(reason=f"no projection: snapshot state {snapshot_state}")
    try:
        projected = project_packet(base, config.configuration, config.minimal_question)
        check_projection(base, projected, config.configuration)
    except PipelineFailure as failure:
        return Expected(reason=failure.reason)
    digest = _digest(projected.model_dump(mode="json"))
    if not projected.kpi_evidence and not projected.text_evidence:
        return Expected(projected_packet_sha256=digest, reason="insufficient_incident_evidence")
    messages = build_rca_messages(projected, config.taxonomy.categories(), config.prompt_version)
    return Expected(projected_packet_sha256=digest, prompt_sha256=prompt_sha256(messages), messages=messages)


def _value(record: RcaRunRecord, name: str) -> Any:
    if name == "context_budget_chars":
        return record.config.context_budget_chars
    if name == "taxonomy":
        return record.config.taxonomy.model_dump(mode="json")
    if name.startswith("config."):
        value = getattr(record.config, name.removeprefix("config."))
        return list(value) if isinstance(value, tuple) else value
    return getattr(record, name)


def _shown(name: str, value: Any) -> Any:
    """Messages are reported by hash; the full text is in the records."""
    return prompt_sha256(value) if name == "messages" and value is not None else value


def _violation(case_id: str, runs: Sequence[str], field: str, values: Mapping[str, Any]) -> dict[str, Any]:
    return {"case_id": case_id, "runs": list(runs), "field": field,
            "values": {key: _shown(field, value) for key, value in values.items()}}


def integrity_violations(label: str, run: ComparisonRun, record: RcaRunRecord) -> list[dict[str, Any]]:
    """A record must match its own hashes and model identity, and its prompt must be the one sent."""
    case_id, out = record.case_id, []
    checks = [("config_sha256", record.config.sha256(), record.config_sha256),
              ("result_sha256", _digest(record.model_dump(mode="json", exclude=RESULT_EXCLUDED)),
               record.result_sha256),
              ("run_id", _digest(record.model_dump(mode="json", exclude={"run_id"})), record.run_id)]
    if record.projected_packet is not None or record.projected_packet_sha256 is not None:
        actual = _digest(record.projected_packet.model_dump(mode="json")) if record.projected_packet else None
        checks.append(("projected_packet_sha256", actual, record.projected_packet_sha256))
    if record.messages is not None or record.prompt_sha256 is not None:
        checks.append(("prompt_sha256", prompt_sha256(record.messages) if record.messages else None,
                       record.prompt_sha256))
    for field, expected, actual in checks:
        if expected != actual:
            out.append(_violation(case_id, [label], f"integrity.{field}", {"expected": expected, "actual": actual}))
    if record.teacher_hint is not None or record.revisions:
        out.append(_violation(case_id, [label], "integrity.sent_prompt",
                              {"expected": "messages only", "actual": "teacher hint or revision turns"}))
    out += [_violation(case_id, [label], f"model.{field}", {"expected": expected, "actual": actual})
            for field, expected, actual in model_problems(run, record)]
    return out


def _pair_fields(a: ComparisonRun, b: ComparisonRun, ra: RcaRunRecord, rb: RcaRunRecord) -> list[tuple[str, Any, Any]]:
    """(field, value a, value b) for every field the pair must share but does not."""
    fields = [(name, _value(ra, name), _value(rb, name)) for name in SHARED_FIELDS]
    if a.configuration in FULL_CONFIGURATIONS and b.configuration in FULL_CONFIGURATIONS:
        fields += [(name, getattr(ra, name), getattr(rb, name)) for name in FULL_FIELDS]
    if {a.role, b.role} == {"adapted", "control"}:
        fields += [(f"generation.{name}", getattr(ra.config.generation, name), getattr(rb.config.generation, name))
                   for name in GENERATION_FIELDS]
        la, lb = local_identity(ra.config.model_id), local_identity(rb.config.model_id)
        fields += [(f"local.{name}", la[name], lb[name]) for name in LOCAL_FIELDS]
    return [(name, va, vb) for name, va, vb in fields if va != vb]


def _base_packet(case_id: str, spec: ComparisonSpec, by_case: Mapping[str, RcaRunRecord],
                 source: RcaCase | None) -> tuple[EvidencePacket | None, str | None, list[dict[str, Any]]]:
    """Replayed packet and snapshot state the ablations are recomputed from, plus source mismatches."""
    if source is not None:
        problems = []
        source_digests = {"source_packet_sha256": _digest(source.packet.model_dump(mode="json")),
                          "audits_sha256": _digest([a.model_dump(mode="json") for a in source.audits])}
        for label, record in by_case.items():
            for name, digest in source_digests.items():
                if getattr(record, name) != digest:
                    problems.append(_violation(case_id, [label], f"source.{name}",
                                               {"expected": digest, "actual": getattr(record, name)}))
        try:
            replayed, snapshot, _ = assemble(source)
        except PipelineFailure as failure:
            return None, f"assembly_failed: {failure.reason}", problems
        return replayed, snapshot.state, problems
    full = [run for run in spec.runs if run.configuration in FULL_CONFIGURATIONS and run.label in by_case]
    full.sort(key=lambda run: run.role != "reference")
    for run in full:
        record = by_case[run.label]
        if record.projected_packet is not None:
            return record.projected_packet, record.snapshot_state, []
    first = by_case[full[0].label] if full else next(iter(by_case.values()))
    return None, first.snapshot_state, []


def _recompute_violations(case_id: str, label: str, record: RcaRunRecord, expected: Expected,
                          base_known: bool) -> list[dict[str, Any]]:
    if not base_known and (record.projected_packet_sha256 is not None or record.prompt_sha256 is not None):
        return [_violation(case_id, [label], "recompute.base_packet",
                           {"expected": "a replayed base packet", "actual": "none available for this case"})]
    actual = {"projected_packet_sha256": record.projected_packet_sha256, "prompt_sha256": record.prompt_sha256,
              "messages": record.messages}
    return [_violation(case_id, [label], f"recompute.{name}",
                       {"expected": getattr(expected, name), "actual": value})
            for name, value in actual.items() if getattr(expected, name) != value]


def _case_check(case_id: str, spec: ComparisonSpec, by_case: Mapping[str, RcaRunRecord],
                policy: Mapping[str, Any] | None, source: RcaCase | None) -> tuple[dict[str, Any], list[dict]]:
    runs = {run.label: run for run in spec.runs if run.label in by_case}
    violations: list[dict[str, Any]] = []
    for label, run in runs.items():
        violations += integrity_violations(label, run, by_case[label])
    base, state, source_problems = _base_packet(case_id, spec, by_case, source)
    violations += source_problems
    for label, run in runs.items():
        record = by_case[label]
        violations += _recompute_violations(case_id, label, record, expected_prompt(base, state, record.config),
                                            base is not None or state != "completed")
        question = record.config.minimal_question
        if policy is not None and run.configuration == "kpi_summary_rag" and question != policy["minimal_question"]:
            violations.append(_violation(case_id, [label], "minimal_question",
                                         {"expected": policy["minimal_question"], "actual": question}))
    pairs = {}
    for a, b in itertools.combinations(sorted(runs), 2):
        diffs = _pair_fields(runs[a], runs[b], by_case[a], by_case[b])
        violations += [_violation(case_id, [a, b], name, {a: va, b: vb}) for name, va, vb in diffs]
        pairs[f"{a}|{b}"] = {"verdict": "fail" if diffs else "pass", "fields": [name for name, _, _ in diffs]}
    verdicts = {label: "fail" if any(label in v["runs"] for v in violations) else "pass" for label in runs}
    return {"pairs": pairs, "runs": verdicts, "base_snapshot_state": state}, violations


def paired_check(spec: ComparisonSpec, records: Mapping[str, Mapping[str, RcaRunRecord]], *,
                 policy: Mapping[str, Any] | None = None,
                 source_cases: Mapping[str, RcaCase] | None = None) -> dict[str, Any]:
    """Match cases by ID across runs; any difference a configuration does not declare is a violation."""
    unknown = set(records) - {run.label for run in spec.runs}
    if unknown:
        raise CompareError(f"records for labels the spec does not name: {sorted(unknown)}")
    case_ids = sorted({case_id for by_case in records.values() for case_id in by_case})
    cases, violations = {}, []
    for case_id in case_ids:
        by_case = {label: recs[case_id] for label, recs in records.items() if case_id in recs}
        source = None if source_cases is None else source_cases.get(case_id)
        if source_cases is not None and source is None:
            violations.append(_violation(case_id, sorted(by_case), "source.case",
                                         {"expected": "a source case", "actual": None}))
        cases[case_id], found = _case_check(case_id, spec, by_case, policy, source)
        violations += found
    return {"version": CHECK_VERSION, "ok": not violations,
            "base_source": "assembled_source_cases" if source_cases is not None else "reference_record",
            "runs": [run.label for run in spec.runs if run.label in records], "cases": cases,
            "violations": violations}
