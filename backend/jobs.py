"""Thread-safe in-memory job store with a single-worker executor."""

import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from backend import engine


@dataclass
class Job:
    id: str
    filename: str
    model: str
    status: str = "queued"
    phase: str = "queued"
    progress: float | None = None
    error: str | None = None
    files: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "model": self.model,
            "status": self.status,
            "phase": self.phase,
            "progress": self.progress,
            "error": self.error,
            "files": self.files,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }


class JobStore:
    def __init__(self, output_dir: Path, model_dir: Path):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1)
        self.output_dir = output_dir
        self.model_dir = model_dir

    def create(self, filename: str, model: str) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], filename=filename, model=model)
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def remove(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def submit(self, job: Job, input_path: Path) -> None:
        self._executor.submit(self._run, job, input_path)

    def _run(self, job: Job, input_path: Path) -> None:
        job.status = "processing"

        def on_progress(phase: str, percent: float | None = None) -> None:
            with self._lock:
                job.phase = phase
                job.progress = percent

        try:
            out_dir = self.output_dir / job.id
            results = engine.run_separation(
                input_path, out_dir, job.model, self.model_dir, progress_cb=on_progress
            )
            job.files = [str(p) for p in results]
            job.status = "completed"
            job.phase = "done"
            job.progress = 100.0
        except Exception as exc:
            job.status = "failed"
            job.phase = "error"
            job.error = f"{type(exc).__name__}: {exc}"
        finally:
            job.finished_at = time.time()


def make_runner(store: JobStore) -> Callable[[Job, Path], None]:
    return store.submit
