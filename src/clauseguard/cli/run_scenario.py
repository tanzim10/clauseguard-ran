"""Task 5.1: run one reviewed incident from the CLI, via the same loader the API uses.

``python -m clauseguard.cli.run_scenario rca_001 --mode replay --generator llm``

This is the CLI side of the Task 5.1 "Key Idea": the scenario registry and case loader in
``clauseguard.rca.cases`` are the single source the CLI and the FastAPI service both read, so a
CLI run and an API call see byte-identical evidence for the same scenario_id.
"""

from __future__ import annotations

import argparse
import json
import sys

from clauseguard.rca.cases import (
    ScenarioNotFound,
    load_case,
    load_replay_config,
    load_replay_generator,
    reference_config,
)
from clauseguard.rca.pipeline import ExperimentConfig, GenerationSettings, RcaPipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario_id")
    parser.add_argument("--mode", default="replay", choices=("replay", "live_llm"))
    parser.add_argument("--generator", default="llm", choices=("llm", "slm"), help="replay recording to use")
    args = parser.parse_args(argv)

    try:
        case = load_case(args.scenario_id)
    except ScenarioNotFound as exc:
        print(f"unknown scenario_id: {exc}", file=sys.stderr)
        return 1

    if args.mode == "replay":
        generator = load_replay_generator(args.scenario_id, args.generator)
        config = load_replay_config(args.scenario_id, args.generator)
    else:
        from clauseguard.config import get_settings
        from clauseguard.llm.clients import LLMRouter

        settings = get_settings()
        generator = LLMRouter(settings=settings, models=(settings.rca_live_llm_model_id,))
        data = reference_config(args.scenario_id).model_dump(mode="json")
        data.update(configuration="base_llm_full", run_kind="exploratory", model_id=settings.rca_live_llm_model_id,
                   generation=GenerationSettings().model_dump(mode="json"), revisions=0, label_guided=False,
                   fallback_models=())
        config = ExperimentConfig.model_validate(data)

    record = RcaPipeline(generator=generator).run_rca(case, config)
    print(json.dumps(record.response.model_dump(mode="json"), indent=2))
    return 0 if record.response.execution_status == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
