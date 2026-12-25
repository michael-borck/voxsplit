import sys
import time
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import voxsplit.jobs as jobs_mod
import voxsplit.main as main_mod
from voxsplit import karaoke
from voxsplit.jobs import JobStore
from voxsplit.karaoke import TimedSegment, TimedWord


def test_sanitize_song_title_preserves_internal_dots():
    assert karaoke.sanitize_song_title("Mr. Brightside.mp3") == "Mr. Brightside"
    assert karaoke.sanitize_song_title("Mr. Brightside") == "Mr. Brightside"
    assert karaoke.sanitize_song_title("YouTube Track [abc123].webm") == "YouTube Track [abc123]"
    assert karaoke.sanitize_song_title("clip.opus") == "clip"
    assert karaoke.sanitize_song_title("C:\\music\\01 - Song?.flac") == "01 - Song"
    assert karaoke.sanitize_song_title("...") == "Karaoke Track"


def test_build_enhanced_lrc_word_timings_and_breaks():
    segments = [
        TimedSegment(
            start=1.25,
            end=3.0,
            text="Hello world",
            words=[TimedWord(1.25, " Hello"), TimedWord(2.10, " world")],
        ),
        # 6-second instrumental break -> should insert a blank timed line.
        TimedSegment(
            start=9.5,
            end=11.0,
            text="Sing along",
            words=[TimedWord(9.5, " Sing"), TimedWord(10.2, " along")],
        ),
    ]
    lrc = karaoke.build_enhanced_lrc(segments, title="Test Song", artist="The Band")
    lines = lrc.splitlines()
    assert "[ti:Test Song]" in lines
    assert "[ar:The Band]" in lines
    assert "[00:01.25]<00:01.25>Hello <00:02.10>world" in lines
    assert "[00:03.50]" in lines
    assert "[00:09.50]<00:09.50>Sing <00:10.20>along" in lines
    assert karaoke.has_timed_lrc_lines(lrc)


def test_lrc_validation_and_normalization():
    assert not karaoke.has_timed_lrc_lines("Just plain lyrics\nwith no timestamps")
    assert not karaoke.has_timed_lrc_lines("[00:10.00]\n[00:20.00]")
    assert karaoke.has_timed_lrc_lines("[00:10.00]Hello karaoke")

    normalized = karaoke.normalize_user_lrc("[00:10.00]Hello", title="My Song", artist="Artist")
    assert normalized.startswith("[ti:My Song]\n[ar:Artist]\n[00:10.00]Hello\n")

    with pytest.raises(ValueError, match="no timed lyric lines"):
        karaoke.normalize_user_lrc("plain text only")


def test_classify_stems_two_stem_and_four_stem(tmp_path):
    v = tmp_path / "abc_(Vocals)_UVR.mp3"
    i = tmp_path / "abc_(Instrumental)_UVR.mp3"
    vocals, inst, backing = karaoke.classify_stems([v, i])
    assert vocals == v
    assert inst == i
    assert backing == []

    d = tmp_path / "abc_(Drums)_htdemucs.wav"
    b = tmp_path / "abc_(Bass)_htdemucs.wav"
    o = tmp_path / "abc_(Other)_htdemucs.wav"
    vocals4, inst4, backing4 = karaoke.classify_stems([v, d, b, o])
    assert vocals4 == v
    assert inst4 is None
    assert set(backing4) == {d, b, o}


def test_build_karaoke_bundle_with_provided_lrc_and_edit(tmp_path):
    out_dir = tmp_path / "job"
    out_dir.mkdir()
    voc = out_dir / "abc_(Vocals)_model.mp3"
    inst = out_dir / "abc_(Instrumental)_model.mp3"
    voc.write_bytes(b"ID3-vocals")
    inst.write_bytes(b"ID3-instrumental")

    meta = karaoke.build_karaoke_bundle(
        output_dir=out_dir,
        stem_paths=[voc, inst],
        model_dir=tmp_path / "models",
        title="Mr. Brightside.mp3",
        artist="The Killers",
        lyrics_text="[00:05.00]Coming out of my cage",
    )
    assert meta["title"] == "Mr. Brightside"
    assert meta["mp3"] == "Mr. Brightside.mp3"
    assert meta["lrc"] == "Mr. Brightside.lrc"
    assert meta["zip"] == "Mr. Brightside.zip"
    assert meta["lrc_source"] == "provided"

    # Verify ZIP contains exact base-name pair required by Karaoke Stage folder import.
    with zipfile.ZipFile(out_dir / meta["zip"]) as zf:
        assert sorted(zf.namelist()) == ["Mr. Brightside.lrc", "Mr. Brightside.mp3"]
        assert zf.read("Mr. Brightside.mp3") == b"ID3-instrumental"
        assert "Coming out of my cage" in zf.read("Mr. Brightside.lrc").decode("utf-8")

    # Edit LRC and confirm ZIP is rebuilt with new lyrics.
    updated = karaoke.update_karaoke_lrc(out_dir, meta, "[00:05.00]Fixed lyric line")
    assert updated["lrc_source"] == "edited"
    with zipfile.ZipFile(out_dir / updated["zip"]) as zf:
        assert "Fixed lyric line" in zf.read("Mr. Brightside.lrc").decode("utf-8")


def test_build_karaoke_bundle_with_mocked_whisper(tmp_path, monkeypatch):
    captured: dict = {}

    class FakeWhisperModel:
        def __init__(self, model_size, device, compute_type, download_root):
            captured["init"] = (model_size, device, compute_type)

        def transcribe(self, audio_path, **kwargs):
            captured["kwargs"] = kwargs
            segs = [
                SimpleNamespace(
                    start=1.0,
                    end=2.5,
                    text="La la la",
                    words=[
                        SimpleNamespace(start=1.0, word=" La"),
                        SimpleNamespace(start=1.5, word=" la"),
                        SimpleNamespace(start=2.0, word=" la"),
                    ],
                )
            ]
            return iter(segs), SimpleNamespace(duration=10.0)

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    karaoke._clear_whisper_cache()

    try:
        out_dir = tmp_path / "job"
        out_dir.mkdir()
        voc = out_dir / "abc_(Vocals)_model.mp3"
        inst = out_dir / "abc_(Instrumental)_model.mp3"
        voc.write_bytes(b"ID3-v")
        inst.write_bytes(b"ID3-i")

        events: list[tuple[str, float | None]] = []
        meta = karaoke.build_karaoke_bundle(
            output_dir=out_dir,
            stem_paths=[voc, inst],
            model_dir=tmp_path / "models",
            title="Whisper Song",
            lyrics_text="La la la hint lyrics",
            whisper_model="tiny",
            language="en",
            progress_cb=lambda ph, pct: events.append((ph, pct)),
        )
        assert meta["lrc_source"] == "whisper:tiny"
        assert captured["kwargs"]["word_timestamps"] is True
        assert captured["kwargs"]["initial_prompt"] == "La la la hint lyrics"
        assert captured["kwargs"]["language"] == "en"
        lrc_text = (out_dir / meta["lrc"]).read_text(encoding="utf-8")
        assert "[00:01.00]<00:01.00>La <00:01.50>la <00:02.00>la" in lrc_text
        assert any(ph == "transcribing" for ph, _ in events)
    finally:
        karaoke._clear_whisper_cache()


def test_missing_faster_whisper_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    karaoke._clear_whisper_cache()

    out_dir = tmp_path / "job"
    out_dir.mkdir()
    voc = out_dir / "abc_(Vocals)_model.mp3"
    inst = out_dir / "abc_(Instrumental)_model.mp3"
    voc.write_bytes(b"v")
    inst.write_bytes(b"i")

    with pytest.raises(RuntimeError, match="voxsplit\\[karaoke\\]"):
        karaoke.build_karaoke_bundle(
            output_dir=out_dir,
            stem_paths=[voc, inst],
            model_dir=tmp_path / "models",
            title="No Whisper",
        )


def _fake_mp3_separation(input_path, output_dir, model, model_dir, progress_cb=None, output_format="MP3"):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = output_format.lower()
    stems = []
    for stem in ("Vocals", "Instrumental"):
        p = out_dir / f"{input_path.stem}_({stem})_UVR.{ext}"
        p.write_bytes(b"ID3-" + stem.encode())
        stems.append(p)
    return stems


@pytest.fixture
def karaoke_client(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    output_dir = tmp_path / "output"
    model_dir = tmp_path / "models"
    store = JobStore(output_dir=output_dir, model_dir=model_dir)

    monkeypatch.setattr(main_mod, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(main_mod, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(main_mod, "MODEL_DIR", model_dir)
    monkeypatch.setattr(main_mod, "store", store)
    monkeypatch.setattr(jobs_mod.engine, "run_separation", _fake_mp3_separation)
    monkeypatch.delenv("VOXSPLIT_API_TOKEN", raising=False)

    with TestClient(main_mod.app) as client:
        yield client


def _wait_completed(client: TestClient, job_id: str) -> dict:
    for _ in range(100):
        data = client.get(f"/api/jobs/{job_id}").json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.02)
    return client.get(f"/api/jobs/{job_id}").json()


def test_api_karaoke_upload_edit_and_download(karaoke_client):
    res = karaoke_client.post(
        "/api/jobs",
        files={"file": ("Mr. Brightside.mp3", b"fake-mp3", "audio/mpeg")},
        data={
            "output_format": "MP3",
            "karaoke": "true",
            "title": "Mr. Brightside",
            "artist": "The Killers",
            "lyrics": "[00:04.00]Coming out of my cage",
        },
    )
    assert res.status_code == 200
    job_id = res.json()["id"]

    done = _wait_completed(karaoke_client, job_id)
    assert done["status"] == "completed"
    assert done["karaoke_error"] is None
    kf = done["karaoke_files"]
    assert kf["mp3"] == "Mr. Brightside.mp3"
    assert kf["lrc"] == "Mr. Brightside.lrc"
    assert kf["zip"] == "Mr. Brightside.zip"

    # Download ZIP and verify it opens cleanly.
    zip_resp = karaoke_client.get(f"/api/jobs/{job_id}/files/{kf['zip']}")
    assert zip_resp.status_code == 200

    # Read and edit LRC via API.
    lrc_get = karaoke_client.get(f"/api/jobs/{job_id}/karaoke/lrc")
    assert lrc_get.status_code == 200
    lrc_payload = lrc_get.json()
    assert "Coming out of my cage" in lrc_payload["lrc"]
    assert lrc_payload["mp3_file"] == "Mr. Brightside.mp3"
    assert lrc_payload["vocals_file"] and "(Vocals)" in lrc_payload["vocals_file"]

    lrc_put = karaoke_client.put(
        f"/api/jobs/{job_id}/karaoke/lrc",
        json={"lrc": "[00:04.00]Edited lyrics line"},
    )
    assert lrc_put.status_code == 200
    assert lrc_put.json()["karaoke_files"]["lrc_source"] == "edited"

    # Invalid LRC update rejected with 400.
    bad_put = karaoke_client.put(
        f"/api/jobs/{job_id}/karaoke/lrc",
        json={"lrc": "no timestamps here"},
    )
    assert bad_put.status_code == 400


def test_api_post_hoc_karaoke_and_failure_preserves_stems(karaoke_client, monkeypatch):
    # 1. Run regular separation without karaoke.
    res = karaoke_client.post(
        "/api/jobs",
        files={"file": ("Party Song.mp3", b"fake-mp3", "audio/mpeg")},
        data={"output_format": "MP3"},
    )
    job_id = res.json()["id"]
    done = _wait_completed(karaoke_client, job_id)
    assert done["status"] == "completed"
    assert done["karaoke_files"] is None

    # 2. Trigger post-hoc karaoke prep with missing faster_whisper -> preserves stems, sets karaoke_error.
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    karaoke._clear_whisper_cache()
    prep = karaoke_client.post(f"/api/jobs/{job_id}/karaoke", json={"title": "Party Song"})
    assert prep.status_code == 200
    after_err = _wait_completed(karaoke_client, job_id)
    assert after_err["status"] == "completed"
    assert len(after_err["files"]) == 2
    assert "voxsplit[karaoke]" in after_err["karaoke_error"]

    # 3. Retry with pasted timed LRC -> succeeds!
    prep2 = karaoke_client.post(
        f"/api/jobs/{job_id}/karaoke",
        json={"title": "Party Song", "lyrics": "[00:01.00]Hands up"},
    )
    assert prep2.status_code == 200
    after_ok = _wait_completed(karaoke_client, job_id)
    assert after_ok["status"] == "completed"
    assert after_ok["karaoke_error"] is None
    assert after_ok["karaoke_files"]["mp3"] == "Party Song.mp3"
    assert after_ok["karaoke_files"]["lrc"] == "Party Song.lrc"


def test_karaoke_cli_creates_folder_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(main_mod.engine, "run_separation", _fake_mp3_separation)
    monkeypatch.setattr(main_mod, "MODEL_DIR", tmp_path / "models")

    song = tmp_path / "Jingle Bells.mp3"
    song.write_bytes(b"ID3-source")
    lyrics = tmp_path / "lyrics.lrc"
    lyrics.write_text("[00:02.00]Dashing through the snow\n", encoding="utf-8")
    out_dir = tmp_path / "karaoke_out"

    main_mod.main(
        [
            "karaoke",
            str(song),
            "--out-dir",
            str(out_dir),
            "--lyrics-file",
            str(lyrics),
            "--artist",
            "Traditional",
        ]
    )

    assert (out_dir / "Jingle Bells.mp3").is_file()
    assert (out_dir / "Jingle Bells.lrc").is_file()
    lrc_text = (out_dir / "Jingle Bells.lrc").read_text(encoding="utf-8")
    assert "[ar:Traditional]" in lrc_text
    assert "Dashing through the snow" in lrc_text
