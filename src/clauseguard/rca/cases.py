"""Task 5.1: shared scenario registry and case loader used by both the CLI and the FastAPI service.

Each reviewed incident ships as a self-contained directory under ``data/scenarios/<golden_id>/``
(packet, audits, retrieval manifest + snapshot, and saved generator recordings for replay), so the
CLI and the API load byte-identical evidence from one source. A vendor's own incident id maps to a
golden id through ``data/scenarios/registry.json``; see ``ScenarioEntry``.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from clauseguard.rca.contracts import EvidencePacket
from clauseguard.rca.evidence import EvidenceAudit
from clauseguard.rca.pipeline import ExperimentConfig, RcaCase, ReplayGenerator

DEFAULT_SCENARIOS_DIR = Path(__file__).resolve().parents[3] / "data" / "scenarios"
ReplayLabel = Literal["llm", "slm"]
REPLAY_LABELS: dict[ReplayLabel, str] = {"llm": "reference (hosted LLM)", "slm": "adapted (QLoRA SLM)"}


class ScenarioNotFound(KeyError):
    """No registered scenario, and no golden case directory, matches this id."""


class ScenarioEntry(BaseModel):
    """One row of ``registry.json``: a caller-facing id mapped to a golden case directory."""

    model_config = ConfigDict(extra="forbid")

    golden_id: str
    directory: str
    description: str = ""


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@lru_cache(maxsize=8)
def _load_registry(scenarios_dir: Path) -> dict[str, ScenarioEntry]:
    raw = json.loads((scenarios_dir / "registry.json").read_text(encoding="utf-8"))
    return {key: ScenarioEntry.model_validate(value) for key, value in raw.items()}


def resolve_scenario(scenario_id: str, *, scenarios_dir: Path = DEFAULT_SCENARIOS_DIR) -> ScenarioEntry:
    """A vendor incident id or a golden id both resolve to the same case directory."""
    registry = _load_registry(scenarios_dir)
    if scenario_id in registry:
        return registry[scenario_id]
    for entry in registry.values():
        if entry.golden_id == scenario_id:
            return entry
    raise ScenarioNotFound(scenario_id)


def list_scenarios(*, scenarios_dir: Path = DEFAULT_SCENARIOS_DIR) -> list[ScenarioEntry]:
    seen: set[str] = set()
    out = []
    for entry in _load_registry(scenarios_dir).values():
        if entry.golden_id not in seen:
            seen.add(entry.golden_id)
            out.append(entry)
    return out


def load_case(scenario_id: str, *, scenarios_dir: Path = DEFAULT_SCENARIOS_DIR) -> RcaCase:
    """Load one reviewed incident's packet, audits, retrieval snapshot and manifest.

    Identical to what the CLI loads for the same golden id (Task 4.4/4.5 artifacts), so a live
    ``/rca`` call and a CLI replay run see byte-identical evidence.
    """
    entry = resolve_scenario(scenario_id, scenarios_dir=scenarios_dir)
    case_dir = scenarios_dir / entry.directory
    if not case_dir.is_dir():
        raise ScenarioNotFound(scenario_id)
    packet = EvidencePacket.model_validate_json((case_dir / "packet.json").read_text(encoding="utf-8"))
    audits = [EvidenceAudit.model_validate({k: v for k, v in row.items() if k != "case_id"})
              for row in _jsonl(case_dir / "audits.jsonl")]
    manifest = json.loads((case_dir / "retrieval" / "manifest.json").read_text(encoding="utf-8"))
    return RcaCase(case_id=entry.golden_id, packet=packet, audits=audits,
                  snapshot_path=case_dir / "retrieval" / "snapshot.json", manifest=manifest)


def load_golden(scenario_id: str, *, scenarios_dir: Path = DEFAULT_SCENARIOS_DIR) -> dict[str, Any]:
    """The golden case definition: question, expected/acceptable conclusions, uncertainty, citations."""
    entry = resolve_scenario(scenario_id, scenarios_dir=scenarios_dir)
    return json.loads((scenarios_dir / entry.directory / "golden.json").read_text(encoding="utf-8"))


def _replay_run(scenario_id: str, label: ReplayLabel, *, scenarios_dir: Path) -> dict[str, Any]:
    entry = resolve_scenario(scenario_id, scenarios_dir=scenarios_dir)
    path = scenarios_dir / entry.directory / "replay" / f"{label}.json"
    if not path.is_file():
        raise ScenarioNotFound(f"no {label!r} replay recording for {scenario_id!r}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_replay_generator(scenario_id: str, label: ReplayLabel,
                          *, scenarios_dir: Path = DEFAULT_SCENARIOS_DIR) -> ReplayGenerator:
    """A one-prompt :class:`ReplayGenerator` built from a saved Task 4 run record.

    Unavailable for any prompt other than the exact one recorded -- a changed question, packet or
    retrieved passage can never be answered by a stale recording.
    """
    run = _replay_run(scenario_id, label, scenarios_dir=scenarios_dir)
    recording = {"prompt_sha256": run["prompt_sha256"], "model": run["served_model"], "content": run["raw_output"]}
    return ReplayGenerator({recording["prompt_sha256"]: recording})


def load_replay_config(scenario_id: str, label: ReplayLabel,
                       *, scenarios_dir: Path = DEFAULT_SCENARIOS_DIR) -> ExperimentConfig:
    """The exact :class:`ExperimentConfig` recorded for a saved run (taxonomy, prompt version, ...)."""
    run = _replay_run(scenario_id, label, scenarios_dir=scenarios_dir)
    return ExperimentConfig.model_validate(run["config"])


def reference_config(scenario_id: str, *, scenarios_dir: Path = DEFAULT_SCENARIOS_DIR) -> ExperimentConfig:
    """The case's taxonomy and prompt settings, read from its saved ``llm`` run.

    A live run needs the same allowed categories and prompt version the case was built with; only
    ``configuration``, ``model_id``, ``run_kind`` and ``generation`` differ for a new mode.
    """
    return load_replay_config(scenario_id, "llm", scenarios_dir=scenarios_dir)


def replay_metadata(scenario_id: str, label: ReplayLabel,
                    *, scenarios_dir: Path = DEFAULT_SCENARIOS_DIR) -> dict[str, Any]:
    """Provenance for a replay recording, shown alongside its result instead of the full run record."""
    run = _replay_run(scenario_id, label, scenarios_dir=scenarios_dir)
    return {"source_run_id": run["run_id"], "served_model": run["served_model"], "created_at": run["created_at"],
            "generator_kind": run.get("generator_kind"), "timings": run.get("timings"), "usage": run.get("usage")}
