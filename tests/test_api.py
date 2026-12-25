import time
from pathlib import Path
from urllib.parse import unquote

import pytest
from fastapi.testclient import TestClient

import voxsplit.jobs as jobs_mod
import voxsplit.main as main_mod
from voxsplit.jobs import JobStore


def _fake_separation(input_path, output_dir, model, model_dir, progress_cb=None, output_format="WAV"):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = output_format.lower()
    stems = []
    for stem in ("Vocals", "Instrumental"):
        p = out_dir / f"{input_path.stem}_({stem})_UVR.{ext}"
        p.write_bytes(b"RIFF" + stem.encode())
        stems.append(p)
    return stems


@pytest.fixture
def client(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    output_dir = tmp_path / "output"
    model_dir = tmp_path / "models"
    store = JobStore(output_dir=output_dir, model_dir=model_dir)

    monkeypatch.setattr(main_mod, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(main_mod, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(main_mod, "MODEL_DIR", model_dir)
    monkeypatch.setattr(main_mod, "store", store)
    monkeypatch.setattr(jobs_mod.engine, "run_separation", _fake_separation)
    monkeypatch.delenv("VOXSPLIT_API_TOKEN", raising=False)

    with TestClient(main_mod.app) as test_client:
        yield test_client


def test_health_models_and_formats(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["accelerator"] in {"cpu", "mps", "cuda"}
    assert isinstance(body["ffmpeg"], bool)
    assert "WAV" in body["formats"]

    models = client.get("/api/models")
    assert models.status_code == 200
    assert len(models.json()) >= 8

    formats = client.get("/api/formats")
    assert formats.status_code == 200
    assert formats.json() == ["WAV", "FLAC", "MP3"]


def test_create_job_validation_errors(client):
    # Unknown model
    res = client.post(
        "/api/jobs",
        files={"file": ("song.mp3", b"data", "audio/mpeg")},
        data={"model": "nonexistent.onnx"},
    )
    assert res.status_code == 400

    # Unsupported format
    res = client.post(
        "/api/jobs",
        files={"file": ("song.mp3", b"data", "audio/mpeg")},
        data={"output_format": "OGG"},
    )
    assert res.status_code == 400

    # Unsupported extension
    res = client.post(
        "/api/jobs",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert res.status_code == 400

    # WebM container (e.g. yt-dlp download) is accepted
    res = client.post(
        "/api/jobs",
        files={"file": ("yt_song.webm", b"fake-webm-bytes", "audio/webm")},
    )
    assert res.status_code == 200
    webm_id = res.json()["id"]
    for _ in range(100):
        if client.get(f"/api/jobs/{webm_id}").json()["status"] == "completed":
            break
        time.sleep(0.02)
    assert client.delete(f"/api/jobs/{webm_id}").status_code == 200

    # Empty upload
    res = client.post(
        "/api/jobs",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert res.status_code == 400
    assert client.get("/api/jobs").json() == []
    assert not list(main_mod.UPLOAD_DIR.glob("*"))


def test_create_job_too_large_leaves_no_orphan_job_or_file(client, monkeypatch):
    monkeypatch.setattr(main_mod, "MAX_UPLOAD_BYTES", 16)
    res = client.post(
        "/api/jobs",
        files={"file": ("big.wav", b"x" * 64, "audio/wav")},
    )
    assert res.status_code == 413
    assert client.get("/api/jobs").json() == []
    assert not list(main_mod.UPLOAD_DIR.glob("*"))


def test_full_job_lifecycle_download_and_delete(client):
    res = client.post(
        "/api/jobs",
        files={"file": ("My Great Song.mp3", b"fake-mp3-data", "audio/mpeg")},
        data={"output_format": "FLAC"},
    )
    assert res.status_code == 200
    job = res.json()
    job_id = job["id"]
    assert job["output_format"] == "FLAC"

    for _ in range(100):
        poll = client.get(f"/api/jobs/{job_id}").json()
        if poll["status"] in ("completed", "failed"):
            break
        time.sleep(0.02)

    assert poll["status"] == "completed"
    assert len(poll["files"]) == 2
    # Must return basenames only (no filesystem path leakage).
    assert all("/" not in name and "\\" not in name for name in poll["files"])
    assert not list(main_mod.UPLOAD_DIR.glob("*"))

    stem_name = poll["files"][0]
    dl = client.get(f"/api/jobs/{job_id}/files/{stem_name}")
    assert dl.status_code == 200
    assert dl.content.startswith(b"RIFF")
    assert "My Great Song_" in unquote(dl.headers.get("content-disposition", ""))

    # Unlisted sibling file inside the job directory must not be served.
    (main_mod.OUTPUT_DIR / job_id / "secret.txt").write_text("nope", encoding="utf-8")
    assert client.get(f"/api/jobs/{job_id}/files/secret.txt").status_code == 404

    # Delete removes job and its files.
    deleted = client.delete(f"/api/jobs/{job_id}")
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": job_id}
    assert client.get(f"/api/jobs/{job_id}").status_code == 404
    assert not (main_mod.OUTPUT_DIR / job_id).exists()


def test_file_download_rejects_traversal(client):
    res = client.post("/api/jobs", files={"file": ("song.wav", b"1234", "audio/wav")})
    job_id = res.json()["id"]
    for _ in range(100):
        if client.get(f"/api/jobs/{job_id}").json()["status"] == "completed":
            break
        time.sleep(0.02)

    (main_mod.OUTPUT_DIR / "outside.txt").write_text("secret", encoding="utf-8")
    resp = client.get(f"/api/jobs/{job_id}/files/..%2Foutside.txt")
    assert resp.status_code in (400, 404)


def test_csrf_protection_on_mutations(client):
    # Cross-site Sec-Fetch-Site blocked
    res = client.post(
        "/api/jobs",
        files={"file": ("song.wav", b"1234", "audio/wav")},
        headers={"Sec-Fetch-Site": "cross-site"},
    )
    assert res.status_code == 403

    # Mismatched Origin vs Host blocked
    res = client.post(
        "/api/jobs",
        files={"file": ("song.wav", b"1234", "audio/wav")},
        headers={"Origin": "https://evil.example", "Host": "127.0.0.1:8399"},
    )
    assert res.status_code == 403

    # Matching same-origin allowed
    res = client.post(
        "/api/jobs",
        files={"file": ("song.wav", b"1234", "audio/wav")},
        headers={"Origin": "http://127.0.0.1:8399", "Host": "127.0.0.1:8399"},
    )
    assert res.status_code == 200


def test_optional_api_token_auth(client, monkeypatch):
    monkeypatch.setenv("VOXSPLIT_API_TOKEN", "top-secret-token")

    # /api/health remains accessible for Docker healthchecks
    assert client.get("/api/health").status_code == 200

    # Other API endpoints require valid token
    assert client.get("/api/jobs").status_code == 401
    assert client.get("/api/jobs", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/jobs", headers={"Authorization": "Bearer top-secret-token"}).status_code == 200
    assert client.get("/api/jobs", headers={"X-API-Key": "top-secret-token"}).status_code == 200
