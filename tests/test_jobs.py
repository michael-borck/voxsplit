import time
from pathlib import Path

from backend.jobs import JobStore


class FakeEngine:
    @staticmethod
    def run_separation(input_path, output_dir, model, model_dir, progress_cb=None):
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb("separating", 50.0)
        stems = []
        for name in ("vocals.wav", "instrumental.wav"):
            p = out_dir / name
            p.write_bytes(b"RIFF")
            stems.append(str(p))
        return stems


def make_store(tmp_path):
    return JobStore(output_dir=tmp_path / "output", model_dir=tmp_path / "models")


def test_create_and_get(tmp_path):
    store = make_store(tmp_path)
    job = store.create("song.mp3", "UVR-MDX-NET-Inst_HQ_3.onnx")
    assert store.get(job.id) is not None
    assert job.status == "queued"
    assert store.get("nope") is None


def test_run_job_end_to_end(tmp_path, monkeypatch):
    import backend.jobs as jobs_mod

    monkeypatch.setattr(jobs_mod.engine, "run_separation", FakeEngine.run_separation)
    store = make_store(tmp_path)
    upload = tmp_path / "song.mp3"
    upload.write_bytes(b"fake")
    job = store.create("song.mp3", "UVR-MDX-NET-Inst_HQ_3.onnx")
    store.submit(job, upload)

    for _ in range(100):
        if store.get(job.id).status in ("completed", "failed"):
            break
        time.sleep(0.05)

    job = store.get(job.id)
    assert job.status == "completed"
    assert job.phase == "done"
    assert job.progress == 100.0
    assert len(job.files) == 2
    assert Path(job.files[0]).is_file()


def test_engine_failure_marks_failed(tmp_path, monkeypatch):
    import backend.jobs as jobs_mod

    def boom(input_path, output_dir, model, model_dir, progress_cb=None):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(jobs_mod.engine, "run_separation", boom)
    store = make_store(tmp_path)
    upload = tmp_path / "song.mp3"
    upload.write_bytes(b"fake")
    job = store.create("song.mp3", "UVR-MDX-NET-Inst_HQ_3.onnx")
    store.submit(job, upload)

    for _ in range(100):
        if store.get(job.id).status in ("completed", "failed"):
            break
        time.sleep(0.05)

    job = store.get(job.id)
    assert job.status == "failed"
    assert "model exploded" in job.error
