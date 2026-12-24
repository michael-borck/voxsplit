import json
import threading
import time
from pathlib import Path

import voxsplit.jobs as jobs_mod
from voxsplit.jobs import JobStore


class FakeEngine:
    @staticmethod
    def run_separation(input_path, output_dir, model, model_dir, progress_cb=None, output_format="WAV"):
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb("separating", 50.0)
        ext = output_format.lower()
        stems = []
        for stem in ("Vocals", "Instrumental"):
            p = out_dir / f"{input_path.stem}_({stem})_test.{ext}"
            p.write_bytes(b"RIFF")
            stems.append(p)
        return stems


def make_store(tmp_path: Path) -> JobStore:
    return JobStore(output_dir=tmp_path / "output", model_dir=tmp_path / "models")


def wait_for_status(store: JobStore, job_id: str, expected: tuple[str, ...] = ("completed", "failed")):
    for _ in range(100):
        job = store.get(job_id)
        if job is None or job.status in expected:
            return job
        time.sleep(0.02)
    return store.get(job_id)


def test_create_and_get_returns_isolated_snapshot(tmp_path):
    store = make_store(tmp_path)
    try:
        job = store.create("song.mp3", "UVR-MDX-NET-Inst_HQ_3.onnx", output_format="flac")
        fetched = store.get(job.id)
        assert fetched is not None
        assert fetched.status == "queued"
        assert fetched.output_format == "FLAC"
        assert store.get("nope") is None

        # Mutating returned snapshot must not mutate store's internal state.
        fetched.status = "hacked"
        assert store.get(job.id).status == "queued"
    finally:
        store.shutdown()


def test_run_job_end_to_end_stores_basenames_and_cleans_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs_mod.engine, "run_separation", FakeEngine.run_separation)
    store = make_store(tmp_path)
    try:
        upload = tmp_path / "abc123.mp3"
        upload.write_bytes(b"fake")
        job = store.create("song.mp3", "UVR-MDX-NET-Inst_HQ_3.onnx", output_format="FLAC")
        store.submit(job, upload)

        done = wait_for_status(store, job.id)
        assert done.status == "completed"
        assert done.phase == "done"
        assert done.progress == 100.0
        assert done.started_at is not None
        assert done.finished_at is not None
        assert len(done.files) == 2
        # Basenames only (no server path leak, Windows-safe).
        assert all("/" not in f and "\\" not in f for f in done.files)
        assert all(f.endswith(".flac") for f in done.files)
        assert (tmp_path / "output" / job.id / done.files[0]).is_file()
        # Uploaded input file is cleaned up automatically.
        assert not upload.exists()
    finally:
        store.shutdown()


def test_engine_failure_marks_failed_and_cleans_upload(tmp_path, monkeypatch):
    def boom(input_path, output_dir, model, model_dir, progress_cb=None, output_format="WAV"):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(jobs_mod.engine, "run_separation", boom)
    store = make_store(tmp_path)
    try:
        upload = tmp_path / "song.mp3"
        upload.write_bytes(b"fake")
        job = store.create("song.mp3", "UVR-MDX-NET-Inst_HQ_3.onnx")
        store.submit(job, upload)

        done = wait_for_status(store, job.id)
        assert done.status == "failed"
        assert done.phase == "error"
        assert "model exploded" in done.error
        assert not upload.exists()
    finally:
        store.shutdown()


def test_delete_queued_job_cancels_and_removes_upload(tmp_path, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    executed: list[str] = []

    def slow_engine(input_path, output_dir, model, model_dir, progress_cb=None, output_format="WAV"):
        executed.append(input_path.name)
        if input_path.name == "first.mp3":
            started.set()
            release.wait(timeout=5)
        return FakeEngine.run_separation(
            input_path, output_dir, model, model_dir, progress_cb=progress_cb, output_format=output_format
        )

    monkeypatch.setattr(jobs_mod.engine, "run_separation", slow_engine)
    store = make_store(tmp_path)
    try:
        u1 = tmp_path / "first.mp3"
        u2 = tmp_path / "second.mp3"
        u1.write_bytes(b"1")
        u2.write_bytes(b"2")

        j1 = store.create("first.mp3", "UVR-MDX-NET-Inst_HQ_3.onnx")
        j2 = store.create("second.mp3", "UVR-MDX-NET-Inst_HQ_3.onnx")
        store.submit(j1, u1)
        assert started.wait(timeout=2)
        store.submit(j2, u2)

        assert store.delete(j2.id) is True
        assert store.get(j2.id) is None
        assert not u2.exists()

        release.set()
        done1 = wait_for_status(store, j1.id)
        assert done1.status == "completed"
        assert executed == ["first.mp3"]
        assert not (tmp_path / "output" / j2.id).exists()
    finally:
        store.shutdown()


def test_delete_running_job_defers_output_cleanup(tmp_path, monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def slow_engine(input_path, output_dir, model, model_dir, progress_cb=None, output_format="WAV"):
        started.set()
        release.wait(timeout=5)
        return FakeEngine.run_separation(
            input_path, output_dir, model, model_dir, progress_cb=progress_cb, output_format=output_format
        )

    monkeypatch.setattr(jobs_mod.engine, "run_separation", slow_engine)
    store = make_store(tmp_path)
    try:
        u1 = tmp_path / "running.mp3"
        u1.write_bytes(b"1")
        j1 = store.create("running.mp3", "UVR-MDX-NET-Inst_HQ_3.onnx")
        store.submit(j1, u1)
        assert started.wait(timeout=2)

        assert store.delete(j1.id) is True
        assert store.get(j1.id) is None
        release.set()

        # Wait for worker finally block to finish deferred cleanup.
        for _ in range(100):
            if not (tmp_path / "output" / j1.id).exists() and not u1.exists():
                break
            time.sleep(0.02)

        assert not (tmp_path / "output" / j1.id).exists()
        assert not u1.exists()
    finally:
        store.shutdown()


def test_persistence_across_restart_and_recovery(tmp_path):
    output_dir = tmp_path / "output"
    model_dir = tmp_path / "models"
    state_file = tmp_path / "jobs.json"

    # Seed state with: 1 valid completed job, 1 completed job missing files, 1 interrupted job.
    valid_dir = output_dir / "job_ok"
    valid_dir.mkdir(parents=True)
    (valid_dir / "job_ok_(Vocals)_test.wav").write_bytes(b"RIFF")

    state = [
        {
            "id": "job_ok",
            "filename": "song.mp3",
            "model": "UVR-MDX-NET-Inst_HQ_3.onnx",
            "output_format": "WAV",
            "status": "completed",
            "phase": "done",
            "progress": 100.0,
            "files": ["job_ok_(Vocals)_test.wav"],
            "created_at": 100.0,
        },
        {
            "id": "job_missing_files",
            "filename": "gone.mp3",
            "model": "UVR-MDX-NET-Inst_HQ_3.onnx",
            "status": "completed",
            "phase": "done",
            "progress": 100.0,
            "files": ["missing.wav"],
            "created_at": 90.0,
        },
        {
            "id": "job_interrupted",
            "filename": "mid.mp3",
            "model": "UVR-MDX-NET-Inst_HQ_3.onnx",
            "status": "processing",
            "phase": "separating",
            "progress": 40.0,
            "files": [],
            "created_at": 110.0,
        },
    ]
    state_file.write_text(json.dumps(state), encoding="utf-8")

    store = JobStore(output_dir=output_dir, model_dir=model_dir, state_file=state_file)
    try:
        assert store.get("job_ok") is not None
        assert store.get("job_ok").status == "completed"
        assert store.get("job_missing_files") is None
        interrupted = store.get("job_interrupted")
        assert interrupted is not None
        assert interrupted.status == "failed"
        assert "restart" in interrupted.error.lower()
    finally:
        store.shutdown()
