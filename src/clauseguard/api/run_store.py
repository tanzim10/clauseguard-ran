"""In-process store for RCA run records (Task 5.1).

Serves one demo process: a completed run is kept in memory, keyed by ``run_id``, and also written
to ``artifacts/rca_runs/`` so a run survives a restart and can be inspected from disk. Citations
read the saved run's projected packet, so a citation always matches exactly what the RCA result
cited -- never a freshly re-retrieved passage.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from tempfile import NamedTemporaryFile

from clauseguard.rca.pipeline import RcaCase, RcaRunRecord

DEFAULT_RUNS_DIR = Path(__file__).resolve().parents[3] / "artifacts" / "rca_runs"


class RunStore:
    def __init__(self, directory: Path = DEFAULT_RUNS_DIR):
        self.directory = Path(directory)
        self._cache: dict[str, RcaRunRecord] = {}
        self._lock = threading.Lock()

    def save(self, record: RcaRunRecord) -> RcaRunRecord:
        with self._lock:
            self._cache[record.run_id] = record
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f"{record.run_id}.json"
            path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        return record

    def save_live_retrieval(self, run_id: str, case: RcaCase) -> None:
        """Keep the manifest and snapshot available for replay after the request."""
        directory = self.directory / "retrieval"
        directory.mkdir(parents=True, exist_ok=True)
        artifact = {
            "manifest": case.manifest,
            "snapshot": json.loads(case.snapshot_path.read_text(encoding="utf-8")),
        }
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as stream:
            json.dump(artifact, stream, indent=2)
        Path(stream.name).replace(directory / f"{run_id}.json")

    def get(self, run_id: str) -> RcaRunRecord | None:
        with self._lock:
            cached = self._cache.get(run_id)
        if cached is not None:
            return cached
        path = self.directory / f"{run_id}.json"
        if not path.is_file():
            return None
        record = RcaRunRecord.model_validate_json(path.read_text(encoding="utf-8"))
        with self._lock:
            self._cache[run_id] = record
        return record


_STORE: RunStore | None = None


def get_run_store() -> RunStore:
    global _STORE
    if _STORE is None:
        _STORE = RunStore()
    return _STORE
