"""Persistence for submitted studies.

Each study owns a directory under `data/studies/<uuid>/` holding the original
upload, the CT volume and mask as `.npy`, and a `study.json` manifest. The
manifest is the source of truth, so the worklist survives a server restart.
"""

from __future__ import annotations

import json
import shutil
import threading
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config

VOLUME_FILE = "volume_hu.npy"
PREDICTION_FILE = "prediction.npy"
MANIFEST_FILE = "study.json"
UPLOAD_FILE = "upload.nii.gz"

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_COMPLETE = "complete"
STATUS_FAILED = "failed"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Study:
    study_id: str
    created_at: str
    updated_at: str
    status: str = STATUS_QUEUED
    progress: float = 0.0
    stage: str = "Queued"
    error: str | None = None

    patient_id: str = ""
    patient_name: str = ""
    patient_sex: str = ""
    patient_age: str = ""
    accession: str = ""
    referring_physician: str = ""
    clinical_notes: str = ""
    study_description: str = ""

    source_filename: str = ""
    source_bytes: int = 0

    shape: list[int] = field(default_factory=list)
    spacing_mm: list[float] = field(default_factory=list)
    slice_count: int = 0

    findings: dict | None = None
    model_info: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class StudyStore:
    """Thread-safe study registry with a small memory-mapped array cache."""

    def __init__(self, root: Path | None = None, cache_size: int = 3) -> None:
        self.root = root or config.STUDIES_DIR
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._studies: dict[str, Study] = {}
        self._array_cache: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._cache_size = cache_size
        self._restore()

    # -- persistence --------------------------------------------------------

    def _dir(self, study_id: str) -> Path:
        return self.root / study_id

    def _restore(self) -> None:
        for manifest in sorted(self.root.glob(f"*/{MANIFEST_FILE}")):
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                study = Study(**data)
            except Exception:
                continue
            # A study still marked running cannot survive a restart: the worker
            # thread that owned it is gone.
            if study.status in (STATUS_QUEUED, STATUS_RUNNING):
                study.status = STATUS_FAILED
                study.error = "Server restarted while this study was being processed."
                self._write(study)
            self._studies[study.study_id] = study

    def _write(self, study: Study) -> None:
        directory = self._dir(study.study_id)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / MANIFEST_FILE).write_text(
            json.dumps(study.to_dict(), indent=2), encoding="utf-8"
        )

    # -- crud ---------------------------------------------------------------

    def create(self, **fields) -> Study:
        study_id = uuid.uuid4().hex[:12]
        timestamp = _now()
        study = Study(study_id=study_id, created_at=timestamp, updated_at=timestamp, **fields)
        with self._lock:
            self._studies[study_id] = study
            self._dir(study_id).mkdir(parents=True, exist_ok=True)
            self._write(study)
        return study

    def get(self, study_id: str) -> Study | None:
        with self._lock:
            return self._studies.get(study_id)

    def list(self) -> list[Study]:
        with self._lock:
            return sorted(self._studies.values(), key=lambda s: s.created_at, reverse=True)

    def update(self, study_id: str, **fields) -> Study | None:
        with self._lock:
            study = self._studies.get(study_id)
            if study is None:
                return None
            for key, value in fields.items():
                setattr(study, key, value)
            study.updated_at = _now()
            self._write(study)
            return study

    def delete(self, study_id: str) -> bool:
        with self._lock:
            if self._studies.pop(study_id, None) is None:
                return False
            self._array_cache.pop(study_id, None)
            shutil.rmtree(self._dir(study_id), ignore_errors=True)
            return True

    # -- payload ------------------------------------------------------------

    def upload_path(self, study_id: str) -> Path:
        return self._dir(study_id) / UPLOAD_FILE

    def save_arrays(self, study_id: str, volume: np.ndarray, prediction: np.ndarray) -> None:
        directory = self._dir(study_id)
        np.save(directory / VOLUME_FILE, volume)
        np.save(directory / PREDICTION_FILE, prediction)
        with self._lock:
            self._array_cache.pop(study_id, None)

    def arrays(self, study_id: str) -> tuple[np.ndarray, np.ndarray] | None:
        """Memory-mapped (volume, prediction) pair, cached for fast scrolling."""
        with self._lock:
            cached = self._array_cache.get(study_id)
            if cached is not None:
                self._array_cache.move_to_end(study_id)
                return cached

            directory = self._dir(study_id)
            volume_path = directory / VOLUME_FILE
            prediction_path = directory / PREDICTION_FILE
            if not volume_path.exists() or not prediction_path.exists():
                return None

            pair = (
                np.load(volume_path, mmap_mode="r"),
                np.load(prediction_path, mmap_mode="r"),
            )
            self._array_cache[study_id] = pair
            while len(self._array_cache) > self._cache_size:
                self._array_cache.popitem(last=False)
            return pair
