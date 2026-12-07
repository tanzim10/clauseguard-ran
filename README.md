# ClauseGuardRAN

Citation-grounded multimodal root-cause analysis (RCA) for O-RAN troubleshooting: combine KPI time series, alarms/logs, and retrieved O-RAN / 3GPP specification passages into evidence-backed explanations.

Every output is a suggestion for a human to check. **The system never acts on a live network.**

---

## Problem

A support engineer sees an alarm and KPI shift at once — throughput drops, handover counters spike, PRB utilization looks wrong. The explanation is split across two places:

1. **Live measurements** — KPI windows, alarms, logs, natural-language context  
2. **Static specifications** — O-RAN and 3GPP clauses that define what those counters mean and what should happen when they fail  

Confident answers fail for different reasons: the retriever grabbed the wrong clause, or the model ignored the right clause and fell back on pretraining. This project builds a pipeline that surfaces both **fault evidence** and **cited spec passages** so those failure modes are visible.

---

## What this system does

1. Detects fault conditions from **KPI time series** and **textual alarms / logs / NL context**
2. Retrieves supporting passages from a curated **O-RAN / 3GPP** corpus
3. Generates a **root-cause explanation** where claims trace to KPI stats, alarm/log evidence, or cited spec chunks

Experiments compare **KPI-only**, **text-only**, and **KPI + text + RAG**, and whether a **LoRA-adapted small language model** can match a larger general-purpose model when retrieval is held fixed.

### End-to-end pipeline

```mermaid
flowchart LR
  KPI[KPI window] --> TS[Time series model]
  Text[Alarms logs NL] --> Sum[Summarize]
  TS --> Query[RAG query]
  Sum --> Query
  Query --> Ret[Retrieve O-RAN 3GPP chunks]
  Ret --> LLM[LLM or LoRA SLM]
  LLM --> Out[RCA plus citations]
```

**Interfaces:** FastAPI (`/query`, `/rca`, `/evaluate`, `/search`, `/health`) and an MCP server exposing the same core as tools (not a second copy of retrieval logic).

---

## End-of-term deliverables

| # | Must ship |
|---|-----------|
| 1 | Rebuildable 20–40 doc corpus, Qdrant index, `/search` and grounded `/query` |
| 2 | TelecomTS `scenarios.jsonl`, golden eval ≥30 (stretch 50–75), Recall@k / MRR runner |
| 3 | KPI (classical + one deep) and text-only baselines on a held-out split |
| 4 | Sequential RCA + Llama 3.1 8B QLoRA vs general LLM; four-row ablation |
| 5 | FastAPI + MCP (3 tools) + one-page UI + three-scenario demo script + report |

**Primary telemetry:** [TelecomTS](https://huggingface.co/datasets/AliMaatouk/TelecomTS). **Spec grounding:** curated O-RAN / 3GPP PDFs with manifest, version tags, and clause-level chunking.

**Project plan:** [docs/progress/ClauseGuardRAN_Project_Plan.pdf](docs/progress/ClauseGuardRAN_Project_Plan.pdf) — overview, Tasks 1–5, backup tasks, and the dated weekly timeline (Sep 1 – Dec 11, 2026). In that plan, the KPI–text fusion model is Task 5 and FastAPI + MCP + demo packaging is Backup Task 1.

---

## Current status (scaffold)

This repository is a **scaffold**: package layout, Docker Compose (Qdrant + API), and placeholders for the 12-week pipeline.

| Area | Status |
|------|--------|
| `GET /health` | Implemented (optional Qdrant ping) |
| `POST /search` | Implemented — typed vector search over indexed specification chunks |
| `POST /query` | Grounded answer with retrieved citations; abstains when evidence is empty or insufficient |
| Experiment data | Validated release cohorts, unchanged input batches and readiness inspection; scored data still needs recording review |
| KPI Random Forest | Implemented; exploratory full-data results available, recording independence unresolved |
| KPI XGBoost | CPU baseline with RF data/feature parity, development early stopping, native checkpoints, CLI and notebook |
| KPI MantisV2 | Frozen encoder with detection and category heads; exploratory results remain provisional |
| `POST /rca`, `/evaluate` | Stubs (`501` / `not_implemented`) |
| CLI (`parse_corpus`, `index_corpus`, …) | Corpus parsing/indexing, TelecomTS ingestion, `build_golden` and `run_eval` implemented; pipeline commands remain stubs |
| MCP tools | Stub (lists planned tool names) |
| UI | Deferred (`src/ui/` placeholder only) |
| QLoRA training | Host GPU later — not in Docker |

Do not expect Week 7 RCA behavior until those modules are implemented.

---

## Repository layout

```text
clauseguard-ran/
├── src/clauseguard/
│   ├── corpus/          # manifest, PDF parse, chunking
│   ├── retrieval/       # embeddings, Qdrant, indexer
│   ├── datasets/        # TelecomTS, scenarios, schemas
│   ├── kpi/             # KPI baselines
│   ├── text/            # text-only classifier
│   ├── rca/             # sequential multimodal pipeline (shared core)
│   ├── llm/             # OpenAI + LoRA hooks
│   ├── eval/            # Recall@k, MRR, runners
│   ├── api/             # FastAPI routes
│   ├── mcp/             # MCP server (Week 11)
│   └── cli/             # operational commands
├── data/                # corpus, scenarios, golden (examples tracked)
├── artifacts/           # eval outputs, traces (gitignored contents)
├── models/              # LoRA adapters (gitignored contents)
├── docker-compose.yml
├── Dockerfile
├── Makefile
├── pyproject.toml
└── uv.lock
```

Local planning notes under `.context/` are **gitignored** and not part of the published tree.

---

## Prerequisites

- Python **≥ 3.11**
- **[uv](https://docs.astral.sh/uv/)** (recommended local package manager)
- **Docker Desktop** (or Docker Engine + Compose) for Qdrant + API
- `NVIDIA_API_KEY` for corpus embeddings and grounded `/query` generation through NVIDIA NIM
- Parsed corpus text is required for indexing. The default `nemotron-3-embed-1b` model (replacing the retired `llama-nemotron-embed-vl-1b-v2`)
  uses 2048-dimensional vectors with `passage` mode for indexing and `query` mode for search.
  The default collection is `oran_specs_nemotron_vl_2048`. Switching embedding models requires
  a new Qdrant collection and a complete reindex; do not mix vectors from different embedding
  spaces in one collection.

---

## Local setup with uv

This repo already has a `pyproject.toml` and `src/clauseguard` package. After cloning, use **`uv sync`** — do **not** run `uv init` (that scaffolds a *new* project).

```bash
# Install uv once: https://docs.astral.sh/uv/getting-started/installation/

cp .env.example .env
uv sync --extra dev

# Run the API locally
uv run uvicorn clauseguard.api.main:app --reload --port 8000

# In another terminal
curl http://localhost:8000/health
uv run pytest
```

Equivalent via Makefile:

```bash
make install   # uv sync --extra dev
make api       # uv run uvicorn …
make test      # uv run pytest
```

### New project vs this repo

| Situation | Command |
|-----------|---------|
| Starting a brand-new empty project | `uv init` |
| Working in **this** clone | `uv sync --extra dev` then `uv run …` |

---

## Docker setup

Starts Qdrant and the API image (same FastAPI app).

```bash
cp .env.example .env
make up
curl http://localhost:8000/health
make logs    # follow API logs
make down
```

| Service | Ports |
|---------|-------|
| API | `8000` |
| Qdrant | `6333`, `6334` |

Volumes mount `./data`, `./artifacts`, and `./models` (read-only for models). Optional MCP profile: `make mcp` (stub entrypoint).

---

## API surface

| Endpoint | Week | Behavior now |
|----------|------|----------------|
| `GET /health` | 0 | Real liveness (+ optional Qdrant reachability) |
| `POST /search` | 2 | Vector search — embeddings, Qdrant hits, and provenance metadata |
| `POST /query` | 3 | Grounded answer + retrieved citations; returns `not found` when evidence is insufficient |
| `POST /rca` | 7 | Stub — fault + KPI / text / spec evidence |
| `POST /evaluate` | 5 | Stub — golden eval → artifacts |

All non-health routes will eventually call the shared `RcaPipeline` / eval runner rather than duplicating retrieval.

---

## Makefile targets

| Target | Status |
|--------|--------|
| `make install` | Working — `uv sync --extra dev` |
| `make api` | Working — local uvicorn via uv |
| `make test` | Working — `uv run pytest` |
| `make up` / `down` / `logs` | Working — Docker Compose |
| `make parse` | Working — validates and parses acquired PDF/DOCX corpus sources |
| `make index` | Working for parsed text; requires Qdrant and `NVIDIA_API_KEY` |
| `make ingest-telecomts` | Pinned TelecomTS acquisition, validated scenarios and analysis CSVs |
| `make eval` | Implemented, not yet run in Docker — golden retrieval eval (`EVAL_ARGS="query --split dev"` etc.); requires Qdrant and `NVIDIA_API_KEY`. See [Golden evaluation](#golden-evaluation) |
| `make e2e` | Stub |
| `make mcp` | Stub MCP profile |

`make parse` validates every acquired manifest row against the source file under
`data/corpus/raw/`, then extracts PDF and DOCX text to `data/corpus/parsed/`. Each parsed file
uses the corresponding manifest filename stem with a `.txt` suffix (for example, `spec.pdf` maps
to `spec.txt`). `make index` consumes those parsed files, batches NVIDIA embeddings, and writes
citation-ready points to Qdrant.

After indexing, search the retrieved specification passages through the API:

```bash
curl -X POST http://localhost:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"E2SM-KPM downlink UE throughput counter","top_k":3}'
```

The response contains a `results` list with passage text, relevance score, and the
`spec_id`, `section`, `source_file`, and `chunk_id` provenance fields. A valid query with no
matches returns `{"results":[]}`; blank or whitespace-only queries return `422`.

### Hybrid specification search

Hybrid search combines BM25 from SQLite FTS5 with dense search from Qdrant. Both indexes contain the same accepted chunks. The search service merges their rankings by chunk ID with reciprocal rank fusion.

1. Set `NVIDIA_EMBEDDING_MODEL` to an active model that returns `EMBEDDING_DIMENSIONS` values.
2. Build a matched release with Qdrant running and the NVIDIA embedding key configured.

   ```bash
   uv run python -m clauseguard.cli.index_corpus --release-dir data/retrieval/releases
   ```

   For Docker Compose, run the indexer inside the API container.

   ```bash
   docker compose run --rm api python -m clauseguard.cli.index_corpus --release-dir /app/data/retrieval/releases
   ```

3. Set `RETRIEVAL_RELEASE_MANIFEST` to the manifest path printed by the indexer. Use the path visible to the API process.
4. Set `RETRIEVAL_MODE=hybrid` and restart the API. The MCP search tool uses the API mode.
5. Set `RETRIEVAL_MODE=bm25` to search by terms without an embedding request. Use `dense` to run dense search on the same release.

Use the same embedding model and dimensions for indexing and dense or hybrid search. The default mode is `dense`. To return to the original dense collection, select `dense`, clear `RETRIEVAL_RELEASE_MANIFEST`, and restart the API. To return to a previous matched release, restore its manifest path.

Use `--retrieval-mode dense|bm25|hybrid` on either golden evaluation command. Use one release and the same split and depth for a comparison. Tune `RETRIEVAL_CANDIDATE_FLOOR` on the development split before the test run. The query command records abstention results as well as passage rankings.

Live RCA saves its retrieval manifest and snapshot in `artifacts/rca_runs/retrieval/`. The file name uses the run ID.

Ask a question grounded in the retrieved passages with `/query`:

```bash
curl -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What does the E2 interface connect?","top_k":3}'
```

A successful answer includes citations projected from the retrieved chunks:

```json
{
  "answer": "The E2 interface connects the near-real-time RIC and an E2 node.",
  "citations": [
    {
      "spec_id": "O-RAN.WG3.E2AP-R003-v04.00",
      "section": "5.2.2",
      "source_file": "e2ap.pdf",
      "chunk_id": "e2ap-5-2-2-001"
    }
  ]
}
```

If retrieval is empty, or the selected model judges the retrieved evidence insufficient, the
endpoint returns HTTP 200 with `{"answer":"not found","citations":[]}`. Empty retrieval does
not invoke a model. The model sees only retrieved passages, but semantic entailment is not
independently verified. `/query` uses NVIDIA NIM models in priority order; transient rate limits,
timeouts, and gateway errors can fail over to another configured model. Set `NVIDIA_API_KEY` in
`.env` before starting Docker. Model cooldown state is process-local.

To verify the fallback path without intentionally rate-limiting your NVIDIA account, run
`uv run python scripts/smoke_nvidia_failover.py` with `NVIDIA_API_KEY` configured. The script
simulates a 429 response only for the first model request, then sends the fallback request to
NVIDIA and prints the model used and structured response. This is an opt-in live provider check;
the automated failover tests remain fully mocked.

---

## MCP (planned, Week 11)

Exactly three tools, same pipeline as FastAPI:

- `search_o_ran_specs`
- `run_rca`
- `summarize_kpi_window`

---

## Demo UI (Task 5.3)

The demo opens on **Ask Copilot** for the reviewed incident `rca_001`. It calls the three packaged
MCP tools and opens the same RCA result in **Incident RCA**.

1. Install: `uv sync --extra dev --extra mcp`.
2. Start the API: `make api` (port 8000). Replay needs no model API key.
3. Start the demo: `make demo` (port 8501). Open http://localhost:8501.

| Engineer action | Tool |
|---|---|
| **What changed?** | `summarize_kpi_window` |
| **What could explain this incident?** | `run_rca` (**Replay**: saved model output. **Live**: hosted model now, needs `NVIDIA_API_KEY` on the API, about 1–2 minutes) |
| **Ask ClauseGuardRAN** (free text) | all three tools, then the cited passage text |
| **Search only** | `search_o_ran_specs` |

Set `CLAUSEGUARD_API_URL` (default `http://localhost:8000`), `CLAUSEGUARD_TIMEOUT` and optional
`CLAUSEGUARD_API_TOKEN` before `make demo`. The token stays on the demo host. Specification search
needs a reachable Qdrant with the indexed corpus and the retrieval settings in `.env.example`.
Without them, the search card shows the service error and a **Retry** button.
The page loads Tailwind and fonts from public CDNs, so it needs internet access.

## Data and provenance

| Role | Source |
|------|--------|
| KPI + NL + RCA labels | TelecomTS |
| Spec grounding | Curated O-RAN / 3GPP PDFs listed in corpus manifest |
| Shape examples | `data/corpus/manifest.example.csv`, `data/scenarios/scenarios.example.jsonl`, `data/golden/golden_eval.example.jsonl` |

Raw PDFs, parsed text, downloaded TelecomTS, scenario/CSV outputs, and model weights are gitignored.
Prepare the pinned TelecomTS release and its analysis environment:

```bash
uv sync --extra dev --extra analysis
uv run python -m clauseguard.cli.ingest_telecomts --revision 1b3a88a440f4922edfcd1e230e42c003c0e13bdf
uv run --extra analysis python -m ipykernel install --prefix .venv --name clauseguard --display-name ClauseGuardRAN
```

Open [the TelecomTS analysis notebook](notebooks/telecomts_analysis.ipynb) using the ClauseGuardRAN
kernel. It reads `data/scenarios/scenarios_overview.csv` and `kpi_samples.csv`, verifies their
hashes, and saves figures in `artifacts/telecomts_eda/`. The CLI writes conversion diagnostics,
source provenance and a CSV schema alongside these tables; existing outputs are protected
from overwrite. Sample CSV missing-value masks distinguish missing values from literal strings.

Implementation progress is recorded in [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md).
Ingestion preserves observations and reference labels. Task 2.1b now supplies shared splits and
loaders; scored readiness still requires reviewed recording evidence and sufficient class coverage.
See the preparation commands below.

## Shared data for detection and fault categories (Task 2.1b)

The release has **one saved family split** and two task views:

| Task | Examples | Target |
|---|---|---|
| Detection | Eligible normal, synthetic-fault and jammer windows | Normal / abnormal |
| Category | Eligible windows from the ten synthetic categories | Fault category |

Category selection never reshuffles records or removes normal/jammer examples from detection.
The source totals are 30,765 normal, 956 synthetic-fault and 279 jammer windows, before eligibility
checks. The earlier 576-window example described only a synthetic training subset.

Prepare recording evidence separately from splitting:

```bash
uv run python -m clauseguard.cli.prepare_scenarios \
  --stage evidence --output-dir data/scenarios/evidence

uv run python -m clauseguard.cli.prepare_scenarios \
  --stage release --evidence-dir data/scenarios/evidence \
  --output-dir data/scenarios/release --mode exploratory
```

The evidence command acquires missing `metrics.csv` and `description.txt` assets at the existing
acquisition's pinned revision, checks their digests, and matches each window against the raw
measurements and timestamps. Offline acquisition uses `--input-dir` and `--checksums`, just like
JSONL ingestion. `--stage all` (the default) runs both steps. For a new acquisition, append
`--prepare-release` to `ingest_telecomts`; its default release mode is `scored`, with an explicit
`--release-mode exploratory` option for source-trace inspection.

**A raw match is not approval of recording independence.** Evidence starts unresolved. Supply
`--recording-reviews path/to/reviews.json` to the evidence stage after reviewing actual source
records. This file is keyed by processed source path. An unresolved entry looks like:

```json
{
  "normal/mobile/File/processed/chunked.jsonl": {
    "status": "unresolved",
    "recording_id": null,
    "parent_recording_ids": [],
    "candidate_parent_sources": [],
    "evidence": "Recording-session evidence still needs review.",
    "reviewer": "",
    "reviewed_at": null
  }
}
```

A verified review requires a real recording ID, evidence reference, reviewer and ISO review date.
Synthetic traces also require parent recording IDs. Shared recording IDs, parent IDs, candidate
parent-source links, existing provenance links and observed duplicate windows connect whole traces
into families. Every family stays in one split, including overlapping windows. Unresolved candidate
parents cannot remain in a verified review. Do not fill review fields with guessed evidence.
The ingestion `--lineage` sidecar supplies relationships; it does not replace this human review.

`assign_splits` targets 60/20/20 using a deterministic, bounded search over whole families. It
prioritizes normal/abnormal coverage, ten-category coverage and jammer coverage before proportional
sizes. It does not balance labels or fit transformations. A search that cannot supply coverage
reports the missing labels; it does not split a family to satisfy percentages or claim that all
possible assignments were exhausted.

For an exploratory detection run, `--synthetics-train` assigns every synthetic source group to
training. This leaves category dev/test empty, so the release cannot evaluate the category model.
It does not resolve synthetic parent recordings; recording independence remains unverified.

```bash
uv run python -m clauseguard.cli.prepare_scenarios --stage release \
  --scenarios data/scenarios/scenarios.jsonl --evidence-dir data/scenarios/release \
  --output-dir data/scenarios/release-synthetic-training --mode exploratory \
  --synthetics-train --require-task detection
```

Outputs include:

- `recording_evidence.csv` and `window_sources.csv`: raw matching and separate recording review.
- `evidence.json`: source hashes, relationships and auditable window summaries.
- `splits.json`: authoritative membership; `membership.csv` is its readable inspection view.
- `labels.json`: versioned binary/category targets; `targets.jsonl` keeps answers separate.
- `inputs.kpi.jsonl` and `inputs.text.jsonl`: permitted inputs, with IDs outside predictor payloads.
- `quality.json`: task/modality readiness, class/group/origin counts, exclusions and unknown units.
- `release.json`: release identity, source location and artifact checksums.

Exploratory releases require opt-in for model iteration and never claim scored readiness. A scored
release excludes unresolved families. Run `--mode scored` in a **new output directory** when the
reviewed evidence is available. Exit 0 means the requested tasks pass the selected mode's gates;
exploratory mode checks coverage only. Exit 3 means missing task readiness/coverage with diagnostic
artifacts retained; exit 1 means invalid input or preparation failure. Both KPI tasks are required
by default; `--require-task detection` checks only detection. Existing outputs are not overwritten.
A blocked scored release is a valid diagnostic output, not a dataset ready for training.

```python
from pathlib import Path
from clauseguard.datasets.scenarios import ScenarioDataset

# Default model loading requires a ready scored release.
release = ScenarioDataset(Path("data/scenarios/release"))
for example in release.iter_examples(split="train", task="detection"):
    inputs, target = example.inputs, example.target

# Same membership, filtered to supported fault categories:
category_examples = release.iter_examples(split="train", task="category")
```

For exploratory inspection, construct `ScenarioDataset(..., allow_exploratory=True)`. This does not
make its recording relationships verified. `load_scenario(id)` returns the full source record for
inspection, including excluded records; pass `example.inputs` to predictors, never the raw record.
The loader verifies release hashes, complete membership, family separation, targets and coverage.
It keeps file offsets rather than all KPI arrays in memory. Keep the scenario JSONL at the relative
location recorded in `release.json` (or move the data and release together).

Default KPI inputs are 128 steps by 16 named numeric channels, preserving native values and nulls.
The two categorical protocol channels remain in the source/analysis data. Task 3 owns features,
batching, class weights, sampling and fitted preprocessing, using training data only.

Text inputs need an approved review with `approved_tasks` (`detection` and/or `category`) and
`text_origin` (`independent_observation` or `kpi_derived`). Legacy approval alone does not qualify
text for these experiments. Diagnosis-derived text and direct diagnosis disclosures are withheld;
a lexical check is only a secondary guard, not a substitute for human provenance review. Missing
approved text does not exclude eligible KPI windows. Use `modality="text"` or `"paired"` for those
cohorts, which inherit membership and have their own readiness gates. Golden answer/citation
approval stays in Task 2.2; this release reports eligible incident support, not approved gold.

The notebook optionally inspects the release and adds overlap, binary counts, category/group
coverage and exclusion/text figures. Set `TELECOMTS_RELEASE_DIR` if its path differs from
`data/scenarios/release`; `TELECOMTS_SCENARIO_DIR` selects the matching analysis CSV directory.

### Baseline experiments

Task 3 uses the saved train/dev/test split. Inputs contain 128 samples from 16 numeric KPI
channels. Labels and source details stay outside model inputs. Models will share training code
called from both a notebook and CLI.

Check the data before training:

```bash
uv run python -m clauseguard.cli.inspect_experiment \
  --release-dir data/scenarios/release \
  --output-dir artifacts/experiments/inspection-001
```

The report lists selected windows, missing classes and reasons training is blocked.
Exit codes: `0` ready, `3` valid data but not ready, `1` invalid input.

**Current blocker:** some files may come from the same original recording. An original recording
and any synthetic versions made from it form a **recording family**. Keep that whole family in
one split so train and test do not share the same underlying measurements.

Audit possible links between source files with a separate script:

```bash
uv run --extra baselines python scripts/audit_recording_families.py \
  --release-dir data/scenarios/release --acquisition-dir data/telecomts \
  --output-dir artifacts/experiments/recording-review-001
```

It checks file hashes and searches every eligible 16-row segment across the numeric channels.
Outputs include findings, search limits and an unresolved review JSON. Two channels must match
the same segment to support a candidate link. The script leaves the release unchanged; a missing
match does not establish independence.

Compare ways to remove overlapping windows:

```bash
uv run python -m clauseguard.cli.audit_window_overlap \
  --release-dir data/scenarios/release \
  --output-dir artifacts/experiments/window-overlap-audit
```

Keeping all training faults and removing overlapping normal training windows reduces training
from 19,089 to 5,381 windows. The audit saves proposed IDs; it does not change the dataset or
resolve recording relationships. Dev/test currently contain 6,590/6,321 windows.

Score or compare saved model runs:

```bash
uv run python -m clauseguard.cli.baseline_runs score artifacts/experiments/rf-test
uv run python -m clauseguard.cli.baseline_runs compare \
  artifacts/experiments/rf-test artifacts/experiments/xgb-test
```

Saved runs include predictions, errors, settings and data IDs. Failed or missing predictions count
as incorrect. Comparisons require the same evaluation cases. Commands refuse to overwrite existing
output directories. Real-data baseline scores remain blocked by recording review.

### Random Forest

Start with [the notebook](notebooks/random_forest_baseline.ipynb): data plots, a small generated-data
training demo, then the same real-data runner used by the CLI.

```bash
uv sync --extra dev --extra baselines --extra analysis
uv run python -m clauseguard.cli.random_forest train \
  --release-dir data/scenarios/release --output-dir artifacts/experiments/rf-dev-001
uv run python -m clauseguard.cli.random_forest predict \
  --release-dir data/scenarios/release \
  --model-run-dir artifacts/experiments/rf-dev-001/detection/selected-seed-43 \
  --output-dir artifacts/experiments/rf-test-001
```

Training fits 224 window features and missing-value medians on train only. It selects among four
300-tree settings on dev and saves seeds 42/43/44. Add `--training-selection PATH` to remove selected
normal training windows; dev/test stay complete. Models, preprocessing, predictions, errors and
timings are saved together. Real training requires a reviewed, ready release.

For a provisional detection run on the exploratory synthetic-training release, add
`--task detection --allow-exploratory` to train and `--allow-exploratory` to prediction.
The saved runs record provisional status. Category evaluation is unavailable on that split.

### XGBoost baseline

Install with `uv sync --extra dev --extra baselines`. The runner requires a saved RF experiment
and verifies the same training/dev IDs, labels, medians, feature order and dense feature matrices.
It fits four CPU histogram settings using balanced training weights `N / (K * class_count)`.
Unweighted dev log loss selects the boosting iteration; dev macro-F1 selects the configuration.
The winner is repeated with seeds 42/43/44. Native UBJSON models reload without fitting preprocessing.

```bash
uv run python -m clauseguard.cli.xgboost train --task both \
  --release-dir data/scenarios/release --allow-exploratory \
  --rf-reference artifacts/experiments/rf-all-data-provisional-2026-10-19 \
  --output-dir artifacts/experiments/xgboost-new-run
uv run python -m clauseguard.cli.xgboost predict \
  --release-dir data/scenarios/release --allow-exploratory \
  --model-run-dir PATH_TO_SELECTED_RUN --output-dir artifacts/experiments/xgboost-new-test
```

The [XGBoost notebook](notebooks/xgboost_baseline.ipynb) shows the data head, loss histories,
RF comparison and errors by fault source. Exploratory runs are labeled in their metadata.

### MantisV2 baseline

Install the pinned Mantis code and the notebook tools:

```bash
uv sync --extra dev --extra baselines --extra mantis --extra analysis
```

The runner checks the release, split IDs and labels against saved RF and XGBoost runs. It loads
the verified MantisV2 checkpoint, freezes its weights and processes all 16 channels in the saved
order. Each channel produces 512 values. The runner compares those embeddings with embeddings
plus 32 channel statistics. It fits balanced logistic heads on train and selects each task on dev.
It does not use test data for selection.

```bash
uv run python -m clauseguard.cli.mantis train --task both \
  --release-dir data/scenarios/release --allow-exploratory \
  --rf-reference artifacts/experiments/rf-all-data-provisional-2026-10-19 \
  --xgboost-reference artifacts/experiments/xgboost-full-data-2026-10-19 \
  --output-dir artifacts/experiments/mantis-new-run
```

The [Mantis notebook](notebooks/mantis_baseline.ipynb) shows the input data, KPI plots,
development comparisons and errors by fault origin. The current release has unresolved recording
reviews, so exploratory results remain provisional. Category results are available only when the
release has category coverage in train and dev.

### Golden specification Q&A

`data/golden/spec_qa.jsonl` is the hand-verified seed. Each line has `id`, `question`,
`expected_answer`, `expected_citations` (`[{"spec_id", "section"}]`) and `is_answerable`;
`type` defaults to `spec_qa`. Load and validate it with:

```python
from clauseguard.eval.golden import load_golden, load_known_spec_ids

rows = load_golden(
    "data/golden/spec_qa.jsonl",
    known_spec_ids=load_known_spec_ids("data/corpus/manifest.csv"),
)
```

The loader fails with `path:line: reason` on invalid JSON, missing or unexpected fields,
duplicate IDs, unknown manifest `spec_id`s, and answerability violations (answerable rows need
citations; unanswerable rows need exactly `"not found"` and no citations). The scaffold's
placeholder fields `expected_spec_id`, `expected_section`, `spec_refs_golden` and `scenario_id`
are deprecated and rejected rather than converted. RCA rows live in `data/golden/rca.jsonl` and
load with `load_rca`. Loading checks structure and references only, not whether an answer is
correct.

Reviewed evidence for each row lives in `data/golden/annotations.jsonl` (source locator, claim
groups, review status, dev/test `membership`). Load with
`clauseguard.eval.annotations.load_annotations`.

The reviewed files are pinned as one release in `data/golden/manifest.json`:

```bash
uv run python -m clauseguard.cli.build_golden check            # validate + match the manifest
uv run python -m clauseguard.cli.build_golden build            # rewrite the manifest after review
uv run python -m clauseguard.cli.build_golden check --strict   # also fail while incomplete
```

RCA rows are checked against the scenario release in `data/scenarios/release`
(`--scenario-release`), which is only needed once `rca.jsonl` has rows. The release currently
reports itself incomplete: the six RCA evaluation scenarios are not approved yet.

### Golden evaluation

`clauseguard.cli.run_eval` measures retrieval, and optionally grounded answers, against the golden set, saves what came back, and compares runs.

```bash
uv run python -m clauseguard.cli.run_eval retrieval [--split dev|test] [--top-k 10]
uv run python -m clauseguard.cli.run_eval query [--split dev|test]
uv run python -m clauseguard.cli.run_eval replay --from artifacts/eval/<run_id>
uv run python -m clauseguard.cli.run_eval compare artifacts/eval/<new> artifacts/eval/<old>
```

`retrieval` and `query` need Qdrant and `NVIDIA_API_KEY`. `replay` and `compare` do not. `make eval` runs `retrieval`; other arguments go in `EVAL_ARGS`. Exit 0 means every row succeeded, 1 means some rows failed and the artifacts are kept, and 2 means the run could not start.

Each run writes a new `artifacts/eval/<UTC>-<mode>-<id>/` directory with `rows.jsonl`, `metrics.json`, `run.json`, and `comparison.json` when `--compare-to` is set. Existing runs are not overwritten. Credentials are not written.

Rankings stay in retrieval order. Scores include clause recall@k, required-group coverage@k, complete-reference match@k, precision@k with a duplicate rate, and MRR, at k = 1, 3, 5, 10. No-answer rows stay out of retrieval averages. Failed answerable rows count as 0 in the headline scores. Judged precision stays unavailable until human passage judgments exist.

A comparison lists improved, worsened, mixed, and unchanged rows. Changed golden data, corpus, scenario release, split, inputs, or metric policy are non-equivalent. Changed mode or model settings stay visible as experiment variables.

`tests/fixtures/eval/fixture-retrieval-run/` is a hand-made ranking over the 24 golden rows, not a live retrieval run. Replaying it reports MRR 0.417 and precision@1 0.200.

---

## License

MIT — see [LICENSE](LICENSE).
