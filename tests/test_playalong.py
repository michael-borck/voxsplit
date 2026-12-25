import io
import json
import math
import pickle
import shutil
import struct
import subprocess
import wave
import zipfile

import pytest
from fastapi.testclient import TestClient

import voxsplit.jobs as jobs_mod
import voxsplit.main as main_mod
from voxsplit import karaoke, playalong
from voxsplit.jobs import JobStore

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("C:maj", "C"),
        ("A:min7/b3", "Am"),
        ("Bb:maj/5", "Bb"),
        ("Db:maj7", "C#"),
        ("D:sus4(b7)", "D7"),
        ("D:sus4", "D"),
        ("B:dim", "G7"),
        ("Cb:maj", "B"),
        ("N", None),
        ("X", None),
    ],
)
def test_simplify_chord(label, expected):
    assert playalong.simplify_chord(label) == expected


def test_chords_move_to_the_beat_and_single_beat_blips_go():
    beats = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    detected = [(0.0, 2.2, "C"), (2.2, 3.1, "F7"), (3.1, 6.0, "G")]
    assert playalong.chords_on_beats(detected, beats) == [(0.0, "C"), (3.0, "G"), (6.0, None)]


def test_chords_keep_their_own_times_without_beats():
    detected = [(0.5, 2.0, "C"), (2.0, 4.0, "G")]
    assert playalong.chords_on_beats(detected, []) == [(0.5, "C"), (2.0, "G"), (4.0, None)]


def test_chord_model_files_may_only_hold_tensors():
    class Evil:
        def __reduce__(self):
            return (print, ("ran code",))

    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        playalong._TensorsOnlyUnpickler(io.BytesIO(pickle.dumps(Evil()))).load()


def _tone(path, hz, seconds=2.0, rate=44100):
    frames = (int(9000 * math.sin(2 * math.pi * hz * i / rate)) for i in range(int(seconds * rate)))
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"".join(struct.pack("<h", f) for f in frames))
    return path


def _measure(path):
    """Length in seconds, and pitch from zero crossings in the middle of the file."""
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", "44100", "-f", "s16le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    middle = samples[22050:66150]
    crossings = sum(a < 0 <= b for a, b in zip(middle, middle[1:], strict=False))
    return len(samples) / 44100, crossings / (len(middle) / 44100)


@needs_ffmpeg
def test_render_changes_pitch_but_not_length(tmp_path):
    stems = [
        _tone(tmp_path / "x_(Vocals)_m.wav", 880),
        _tone(tmp_path / "x_(Instrumental)_m.wav", 440),
    ]
    same = playalong.render_audio(stems, "backing", 0, tmp_path / "out" / "a.mp3")
    up = playalong.render_audio(stems, "backing", 200, tmp_path / "out" / "b.mp3")
    length, pitch = _measure(same)
    assert pitch == pytest.approx(440, rel=0.01)
    up_length, up_pitch = _measure(up)
    assert up_pitch == pytest.approx(440 * 2 ** (2 / 12), rel=0.01)
    assert up_length == pytest.approx(length, abs=0.06)
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["a.mp3", "b.mp3"]


def test_sheet_needs_an_instrumental(tmp_path):
    with pytest.raises(ValueError, match="instrumental"):
        playalong._parts([tmp_path / "x_(Vocals)_m.wav"], "song")


CHORDS = {
    "format": "karaoke-chords",
    "version": 1,
    "tuning_cents": -36,
    "beats": [0.0, 1.0],
    "downbeats": [0.0],
    "chords": [{"time": 0.0, "chord": "C"}, {"time": 2.0, "chord": None}],
}


def _fake_chords(output_dir, stem_paths, model_dir, progress_cb=None):
    (output_dir / karaoke.CHORDS_FILE).write_text(json.dumps(CHORDS))
    return karaoke.CHORDS_FILE


def _fake_separation(input_path, output_dir, model, model_dir, progress_cb=None, output_format="WAV"):
    output_dir.mkdir(parents=True, exist_ok=True)
    stems = [output_dir / f"{input_path.stem}_({name})_m.wav" for name in ("Vocals", "Instrumental")]
    for stem in stems:
        stem.write_bytes(b"RIFF")
    return stems


def _fake_mp3(instrumental, backing, dst, **kwargs):
    dst.write_bytes(b"mp3")
    return dst


@pytest.fixture
def client(tmp_path, monkeypatch):
    output_dir = tmp_path / "output"
    store = JobStore(output_dir=output_dir, model_dir=tmp_path / "models")
    monkeypatch.setattr(main_mod, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(main_mod, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(main_mod, "store", store)
    monkeypatch.setattr(jobs_mod.engine, "run_separation", _fake_separation)
    monkeypatch.setattr(playalong, "build_chords", _fake_chords)
    monkeypatch.setattr(karaoke, "ensure_karaoke_mp3", _fake_mp3)
    monkeypatch.setattr(karaoke, "track_melody", lambda path: (_ for _ in ()).throw(ValueError("silent")))
    monkeypatch.setattr(karaoke, "check_aligner", lambda: None)
    monkeypatch.delenv("VOXSPLIT_API_TOKEN", raising=False)
    with TestClient(main_mod.app) as test_client:
        test_client.output_dir = output_dir
        yield test_client


def _finish(client, job_id):
    future = main_mod.store._futures.get(job_id)
    if future is not None:
        future.result(timeout=5)
    return client.get(f"/api/jobs/{job_id}").json()


def _create(client, **data):
    res = client.post("/api/jobs", files={"file": ("My Song.mp3", b"data", "audio/mpeg")}, data=data)
    assert res.status_code == 200
    return _finish(client, res.json()["id"])


def _zip_names(client, job):
    with zipfile.ZipFile(client.output_dir / job["id"] / job["karaoke_files"]["zip"]) as zf:
        return set(zf.namelist())


def test_upload_with_sheet_and_pack(client):
    job = _create(client, karaoke="true", play_along="true", lyrics="[00:00.50]Hello there")
    assert (job["status"], job["chords"], job["chords_error"]) == ("completed", "chords.json", None)
    assert "My Song.chords.json" in _zip_names(client, job)

    sheet = client.get(f"/api/jobs/{job['id']}/play-along").json()
    assert sheet["title"] == "My Song"
    assert sheet["chords"] == CHORDS["chords"]
    assert "Hello there" in sheet["lrc"]
    assert sheet["has_vocals"] is True


def test_sheet_for_a_finished_job_then_a_pack(client):
    job = _create(client)
    url = f"/api/jobs/{job['id']}/play-along"
    assert client.get(url).status_code == 404

    assert client.post(url).json()["phase"] == "finding_chords"
    assert _finish(client, job["id"])["chords"] == "chords.json"
    assert client.get(url).json()["lrc"] is None

    # A pack made afterwards carries the chords, and still does after its lyrics are edited.
    client.post(f"/api/jobs/{job['id']}/karaoke", json={"lyrics": "[00:00.50]Hello"})
    done = _finish(client, job["id"])
    assert "My Song.chords.json" in _zip_names(client, done)
    client.put(f"/api/jobs/{job['id']}/karaoke/lrc", json={"lrc": "[00:00.60]Edited"})
    assert "My Song.chords.json" in _zip_names(client, done)
    assert "Edited" in client.get(url).json()["lrc"]


def test_failed_chords_keep_the_rest_of_the_job(client, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("No chords were found in this song")

    monkeypatch.setattr(playalong, "build_chords", fail)
    job = _create(client, karaoke="true", play_along="true", lyrics="[00:00.50]Hello")
    assert job["status"] == "completed"
    assert job["karaoke_files"] is not None
    assert "No chords" in job["chords_error"]


def test_audio_is_rendered_once_per_key(client, monkeypatch):
    calls = []

    def render(stems, part, cents, dst):
        calls.append((part, cents))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"mp3")

    monkeypatch.setattr(playalong, "render_audio", render)
    job = _create(client, play_along="true")
    url = f"/api/jobs/{job['id']}/play-along/audio"
    assert client.get(f"{url}/backing?key=2").status_code == 200
    assert client.get(f"{url}/backing?key=2").status_code == 200
    assert client.get(f"{url}/song").status_code == 200
    assert calls == [("backing", 236.0), ("song", 36.0)]  # also corrects the flat recording
    assert client.get(f"{url}/backing?key=9").status_code == 400
    assert client.get(f"{url}/drums").status_code == 404


def test_chords_survive_a_restart(tmp_path, monkeypatch):
    output_dir = tmp_path / "output"
    (output_dir / "j1").mkdir(parents=True)
    for name in ("a.wav", "chords.json"):
        (output_dir / "j1" / name).write_bytes(b"x")
    state = [
        {"id": "j1", "status": "completed", "files": ["a.wav"], "chords": "chords.json"},
        {"id": "j2", "status": "completed", "files": ["a.wav"], "chords": "chords.json"},
    ]
    (output_dir / "j2").mkdir()
    (output_dir / "j2" / "a.wav").write_bytes(b"x")
    (tmp_path / "jobs.json").write_text(json.dumps(state))
    store = JobStore(output_dir=output_dir, model_dir=tmp_path / "models")
    try:
        assert store.get("j1").chords == "chords.json"
        assert store.get("j2").chords is None  # the file is gone, so the sheet can be made again
    finally:
        store.shutdown()
