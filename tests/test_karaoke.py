import json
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


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    monkeypatch.setattr(karaoke, "search_lrclib", lambda **kwargs: [])


def test_sanitize_song_title_preserves_internal_dots():
    assert karaoke.sanitize_song_title("Mr. Brightside.mp3") == "Mr. Brightside"
    assert karaoke.sanitize_song_title("Mr. Brightside") == "Mr. Brightside"
    assert karaoke.sanitize_song_title("YouTube Track [abc123].webm") == "YouTube Track [abc123]"
    assert karaoke.sanitize_song_title("clip.opus") == "clip"
    assert karaoke.sanitize_song_title("C:\\music\\01 - Song?.flac") == "01 - Song"
    assert karaoke.sanitize_song_title("...") == "Karaoke Track"
    assert (
        karaoke.clean_media_title(
            "Mariah Carey - All I Want For Christmas Is You (Official Video) [yXQViqx6GMY].webm"
        )
        == "Mariah Carey - All I Want For Christmas Is You"
    )


def test_split_segments_on_pauses_and_filter_hallucinations():
    segments = [
        TimedSegment(
            start=1.0,
            end=20.0,
            text="First line then huge gap second line",
            words=[
                TimedWord(1.0, "First", end=1.4),
                TimedWord(1.5, "line", end=2.0),
                # 5-second pause inside a single Whisper segment -> must split into a new line!
                TimedWord(7.0, "Second", end=7.4),
                TimedWord(7.5, "line", end=8.0),
            ],
        ),
        TimedSegment(start=9.0, end=9.5, text="2.", words=[TimedWord(9.0, "2.", end=9.4)]),
        TimedSegment(
            start=10.0,
            end=11.0,
            text="Thank you for watching.",
            words=[
                TimedWord(10.0, "Thank", end=10.2),
                TimedWord(10.2, "you", end=10.4),
                TimedWord(10.4, "for", end=10.6),
                TimedWord(10.6, "watching.", end=11.0),
            ],
        ),
    ]
    split = karaoke.split_segments_into_karaoke_lines(segments)
    assert [s.text for s in split] == ["First line", "Second line"]
    lrc = karaoke.build_enhanced_lrc(segments, title="Clean")
    assert "[00:01.00]<00:01.00>First <00:01.50>line" in lrc
    assert "[00:02.50]" in lrc  # instrumental break inserted between 2.0 and 7.0
    assert "[00:07.00]<00:07.00>Second <00:07.50>line" in lrc
    assert ">2." not in lrc
    assert "Thank you" not in lrc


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
        assert captured["kwargs"]["vad_filter"] is False
        assert captured["kwargs"]["condition_on_previous_text"] is False
        assert captured["kwargs"]["initial_prompt"] == "La la la hint lyrics"
        assert captured["kwargs"]["language"] == "en"
        lrc_text = (out_dir / meta["lrc"]).read_text(encoding="utf-8")
        assert "[00:01.00]<00:01.00>La <00:01.50>la <00:02.00>la" in lrc_text
        assert any(ph == "transcribing" for ph, _ in events)
    finally:
        karaoke._clear_whisper_cache()


def test_build_karaoke_bundle_uses_stable_ts_forced_alignment_for_plain_lyrics(tmp_path, monkeypatch):
    aligned_calls: list[tuple[str, str]] = []

    class FakeAligner:
        def align(self, audio_path, text, language="en", original_split=False):
            assert original_split
            aligned_calls.append((text, language))
            return SimpleNamespace(
                segments=[
                    SimpleNamespace(
                        start=4.0,
                        end=6.0,
                        text="All I want",
                        words=[
                            SimpleNamespace(start=4.0, end=4.5, word="All"),
                            SimpleNamespace(start=4.6, end=4.9, word="I"),
                            SimpleNamespace(start=5.0, end=5.8, word="want"),
                        ],
                    )
                ]
            )

    fake_sw = types.ModuleType("stable_whisper")
    fake_sw.load_faster_whisper = lambda *args, **kwargs: FakeAligner()
    monkeypatch.setitem(sys.modules, "stable_whisper", fake_sw)
    monkeypatch.setattr(karaoke, "check_aligner", lambda: "stable-ts")
    karaoke._clear_whisper_cache()

    try:
        out_dir = tmp_path / "job"
        out_dir.mkdir()
        voc = out_dir / "abc_(Vocals)_model.mp3"
        inst = out_dir / "abc_(Instrumental)_model.mp3"
        voc.write_bytes(b"ID3-v")
        inst.write_bytes(b"ID3-i")

        meta = karaoke.build_karaoke_bundle(
            output_dir=out_dir,
            stem_paths=[voc, inst],
            model_dir=tmp_path / "models",
            title="Aligned Song",
            lyrics_text="All I want",
            whisper_model="small",
            language="en",
        )
        assert meta["lrc_source"] == "aligned:small"
        assert aligned_calls == [("All I want", "en")]
        lrc_text = (out_dir / meta["lrc"]).read_text(encoding="utf-8")
        assert "[00:04.00]<00:04.00>All <00:04.60>I <00:05.00>want" in lrc_text
    finally:
        karaoke._clear_whisper_cache()


def test_guide_vocal_blend_invokes_ffmpeg_mix(tmp_path, monkeypatch):
    ffmpeg_calls: list[list[str]] = []

    def fake_ffmpeg(args):
        ffmpeg_calls.append(args)
        Path(args[-1]).write_bytes(b"ID3-mixed")

    monkeypatch.setattr(karaoke, "_run_ffmpeg", fake_ffmpeg)
    voc = tmp_path / "a_(Vocals)_m.mp3"
    inst = tmp_path / "a_(Instrumental)_m.mp3"
    voc.write_bytes(b"v")
    inst.write_bytes(b"i")
    dst = tmp_path / "Song.mp3"

    karaoke.ensure_karaoke_mp3(inst, [], dst, vocals=voc, guide_vocal=0.15)
    assert dst.read_bytes() == b"ID3-mixed"
    assert len(ffmpeg_calls) == 1
    cmd = " ".join(ffmpeg_calls[0])
    assert "volume=0.150" in cmd
    assert "alimiter" in cmd


def test_dulled_and_synth_melody_backing_styles(tmp_path, monkeypatch):
    ffmpeg_calls: list[list[str]] = []

    def fake_ffmpeg(args):
        ffmpeg_calls.append(args)
        Path(args[-1]).write_bytes(b"ID3-styled")

    def fake_synth(vocals_path, dst_wav, progress_cb=None, melody=None):
        dst_wav.write_bytes(b"RIFF-melody")
        return dst_wav

    monkeypatch.setattr(karaoke, "_run_ffmpeg", fake_ffmpeg)
    monkeypatch.setattr(karaoke, "synthesize_guide_melody", fake_synth)

    voc = tmp_path / "a_(Vocals)_m.mp3"
    inst = tmp_path / "a_(Instrumental)_m.mp3"
    voc.write_bytes(b"v")
    inst.write_bytes(b"i")

    monkeypatch.setattr(karaoke, "_guide_gain", lambda path, stems, mix: 0.777)

    # 1. Dulled vocals EQ preset
    dst_dulled = tmp_path / "Dulled.mp3"
    karaoke.ensure_karaoke_mp3(inst, [], dst_dulled, vocals=voc, backing_style="dulled")
    cmd_dulled = " ".join(ffmpeg_calls[-1])
    assert "lowpass=f=1800" in cmd_dulled
    assert "highpass=f=180" in cmd_dulled
    assert "volume=0.777" in cmd_dulled

    # 2. Synth guide melody preset + temp file cleanup
    dst_synth = tmp_path / "Synth.mp3"
    karaoke.ensure_karaoke_mp3(inst, [], dst_synth, vocals=voc, backing_style="synth_melody")
    cmd_synth = " ".join(ffmpeg_calls[-1])
    assert "aecho=" in cmd_synth
    assert not dst_synth.with_suffix(".melody.wav").exists()

    # 3. Sing-along adds the untouched vocals back at full level
    karaoke.ensure_karaoke_mp3(inst, [], tmp_path / "Sing.mp3", vocals=voc, backing_style="sing_along")
    cmd_sing = " ".join(ffmpeg_calls[-1])
    assert "volume=1.000" in cmd_sing
    assert "lowpass" not in cmd_sing
    with pytest.raises(ValueError, match="Vocals stem"):
        karaoke.ensure_karaoke_mp3(inst, [], tmp_path / "No.mp3", backing_style="sing_along")


def test_vocal_slider_backing_from_four_stems_is_not_delayed(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(karaoke, "_run_ffmpeg", calls.append)
    stems = [tmp_path / "drums.wav", tmp_path / "bass.wav"]
    karaoke.ensure_karaoke_mp3(None, stems, tmp_path / "S.mp3", backing_style="vocal_slider")
    assert "amix=inputs=2" in " ".join(calls[0])
    assert "alimiter" not in " ".join(calls[0])


def test_guide_gain_follows_the_song(monkeypatch):
    np = pytest.importorskip("numpy")
    mix = karaoke.GuideMix("", target_db=-6.0, max_gain=1.0, fallback_gain=0.42)
    tone = np.sin(np.arange(16000 * 4) * 0.2).astype(np.float32)
    levels = {"guide": 0.1, "loud": 0.4, "quiet": 0.1}
    monkeypatch.setattr(karaoke, "_decode_mono", lambda p, sr, f="": tone * levels[p.name])

    loud = karaoke._guide_gain(Path("guide"), [Path("loud")], mix)
    quiet = karaoke._guide_gain(Path("guide"), [Path("quiet")], mix)
    assert loud == 1.0  # wants 2.0, capped
    assert quiet == pytest.approx(0.501, abs=0.01)

    def broken(*args):
        raise OSError("no ffmpeg")

    monkeypatch.setattr(karaoke, "_decode_mono", broken)
    assert karaoke._guide_gain(Path("guide"), [Path("loud")], mix) == 0.42


def test_synth_melody_plays_through_low_confidence_notes(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    librosa = pytest.importorskip("librosa")
    sf = pytest.importorskip("soundfile")
    t = np.arange(22050 * 2) / 22050
    sf.write(tmp_path / "v.wav", 0.5 * np.sin(2 * np.pi * 220 * t), 22050)

    def unsure_pyin(y, **kwargs):
        n = 1 + len(y) // kwargs["hop_length"]
        return np.full(n, 220.0), np.ones(n, bool), np.full(n, 0.05)

    monkeypatch.setattr(librosa, "pyin", unsure_pyin)
    out, _ = sf.read(karaoke.synthesize_guide_melody(tmp_path / "v.wav", tmp_path / "m.wav"))
    middle = out[len(out) // 4 : 3 * len(out) // 4, 0]
    assert np.sqrt(np.mean(middle**2)) > 0.05


def _lrclib_item(track, artist, duration, synced="[00:01.00]synced", plain="plain"):
    return {
        "track_name": track,
        "artist_name": artist,
        "duration": duration,
        "has_synced": bool(synced),
        "synced_lyrics": synced,
        "plain_lyrics": plain,
    }


def test_find_lyrics_picks_same_song_and_length(monkeypatch):
    queries = []
    results = [
        _lrclib_item("Last Christmas", "Wham!", 180, synced="[00:01.00]short edit"),
        _lrclib_item("Last Christmas (Remastered)", "Wham!", 262, synced="[00:01.00]right one"),
        _lrclib_item("Last Christmas", "Somebody Else", 263, synced="[00:01.00]cover"),
        _lrclib_item("Christmas Tree Farm", "Wham!", 263, synced="[00:01.00]other song"),
    ]

    def search(query):
        queries.append(query)
        return results

    monkeypatch.setattr(karaoke, "search_lrclib", search)
    name = "Wham! - Last Christmas (Official Video) [E8gmARGvPlI].webm"
    match = karaoke.find_lyrics(name, duration=263)
    assert queries == ["Wham! Last Christmas"]
    assert [(m.synced, m.text) for m in match] == [(True, "[00:01.00]right one"), (False, "plain")]

    # No recording of a similar length: fall back to words without their timings.
    far = karaoke.find_lyrics(name, duration=400, can_verify=True)
    assert [(m.synced, m.text) for m in far] == [(False, "plain")]
    assert karaoke.find_lyrics("Completely Different Thing", duration=263) == []


def test_find_lyrics_bracketed_titles_and_unknown_artists(monkeypatch):
    results = [_lrclib_item("Happy Xmas (War Is Over)", "John Lennon", 216)]
    monkeypatch.setattr(karaoke, "search_lrclib", lambda query: results)
    title = "Happy Xmas (War Is Over) (Ultimate Mix)"
    # The title alone could be anyone's version, so it is only offered when it can be checked.
    assert karaoke.find_lyrics(title, duration=216) == []
    unsure = karaoke.find_lyrics(title, duration=216, can_verify=True)
    assert [(m.synced, m.artist_known) for m in unsure] == [(True, False)]
    assert karaoke.find_lyrics(title, artist="John Lennon", duration=216)[0].artist_known


def test_words_per_line_tolerates_repeated_and_missing_words():
    heard = [TimedWord(float(i), w, i + 0.5) for i, w in enumerate("One two three three four six".split())]
    first, second, third = karaoke._words_per_line(["One two three", "four five six", "gone entirely"], heard)
    assert [(w.text, w.start) for w in first] == [("One", 0.0), ("two", 1.0), ("three", 2.0)]
    assert [(w.text, w.start) for w in second] == [("four", 4.0), ("five", 4.0), ("six", 5.0)]
    assert third == []


class _LineAligner:
    """Aligns each line of text at the given start times, one word every 0.5s."""

    def __init__(self, starts, clip_start=None):
        self.starts, self.clip_start, self.clips = starts, clip_start, 0

    def align(self, audio, text, language="en", original_split=False):
        starts = self.starts
        if not isinstance(audio, str):
            self.clips += 1
            starts = [self.clip_start]
        segs = []
        for start, line in zip(starts, text.split("\n"), strict=True):
            words = [
                SimpleNamespace(start=start + i * 0.5, end=start + i * 0.5 + 0.4, word=" " + w)
                for i, w in enumerate(line.split())
            ]
            segs.append(SimpleNamespace(start=start, end=words[-1].end, text=line, words=words))
        return SimpleNamespace(segments=segs)


LINE_LRC = "[00:10.00]One two three\n[00:14.00]Four five\n[00:18.00]\n[00:30.00]Six seven\n"


def test_add_word_timings_keeps_lines_and_repairs_lost_ones(monkeypatch):
    np = pytest.importorskip("numpy")
    aligner = _LineAligner([9.6, 14.2, 41.0], clip_start=0.5)  # loses its place on the last line
    monkeypatch.setattr(karaoke, "_load_stable_aligner", lambda *a: aligner)
    monkeypatch.setattr(karaoke, "_decode_mono", lambda *a: np.zeros(16000 * 60, np.float32))
    lrc = karaoke.add_word_timings(LINE_LRC, Path("v.wav"), Path("m"))
    assert lrc.splitlines()[2:] == [
        "[00:10.00]<00:10.00>One <00:10.10>two <00:10.60>three",
        "[00:14.00]<00:14.00>Four <00:14.70>five",
        "[00:18.00]",
        "[00:30.00]<00:30.00>Six <00:30.70>seven",
    ]
    assert aligner.clips == 1


def test_add_word_timings_starts_early_when_the_line_was_already_being_sung(monkeypatch):
    aligner = _LineAligner([10.0, 13.2, 30.0])  # "Four five" is sung at 13.2 and 13.7
    monkeypatch.setattr(karaoke, "_load_stable_aligner", lambda *a: aligner)
    lrc = karaoke.add_word_timings(LINE_LRC, Path("v.wav"), Path("m"))
    assert "[00:13.20]<00:13.20>Four <00:13.70>five" in lrc


def test_add_word_timings_shifts_for_intro_and_rejects_other_recordings(monkeypatch):
    monkeypatch.setattr(karaoke, "_load_stable_aligner", lambda *a: _LineAligner([22.0, 26.0, 42.0]))
    shifted = karaoke.add_word_timings(LINE_LRC, Path("v.wav"), Path("m"))
    assert "[00:22.00]<00:22.00>One" in shifted
    assert "[00:42.00]<00:42.00>Six" in shifted

    monkeypatch.setattr(karaoke, "_load_stable_aligner", lambda *a: _LineAligner([5.0, 25.0, 60.0]))
    assert karaoke.add_word_timings(LINE_LRC, Path("v.wav"), Path("m")) is None


def _fake_stems(tmp_path):
    voc = tmp_path / "abc_(Vocals)_model.mp3"
    inst = tmp_path / "abc_(Instrumental)_model.mp3"
    voc.write_bytes(b"v")
    inst.write_bytes(b"i")
    return {"output_dir": tmp_path, "stem_paths": [voc, inst], "model_dir": tmp_path / "models"}


def test_bundle_uses_lrclib_only_when_asked_and_survives_failures(tmp_path, monkeypatch):
    stems = _fake_stems(tmp_path)
    monkeypatch.setattr(karaoke, "check_aligner", lambda: None)
    monkeypatch.setattr(karaoke, "transcribe_vocals_to_lrc", lambda **k: "[00:01.00]heard\n")
    found = [_lrclib_item("Song", "Band", None, synced="[00:01.00]looked up")]
    monkeypatch.setattr(karaoke, "search_lrclib", lambda **k: found)

    offline = karaoke.build_karaoke_bundle(title="Song", artist="Band", **stems)
    assert offline["lrc_source"].startswith("whisper")
    online = karaoke.build_karaoke_bundle(title="Song", artist="Band", lyrics_lookup=True, **stems)
    assert online["lrc_source"] == "lrclib"
    assert "Band" in online["lyrics_match"]
    assert "looked up" in (tmp_path / "Song.lrc").read_text(encoding="utf-8")

    def down(**kwargs):
        raise OSError("offline")

    monkeypatch.setattr(karaoke, "search_lrclib", down)
    failed = karaoke.build_karaoke_bundle(title="Song", artist="Band", lyrics_lookup=True, **stems)
    assert failed["lrc_source"].startswith("whisper")


def test_bundle_realigns_when_lrclib_timing_is_for_another_recording(tmp_path, monkeypatch):
    stems = _fake_stems(tmp_path)
    monkeypatch.setattr(karaoke, "check_aligner", lambda: "stable-ts")
    monkeypatch.setattr(karaoke, "search_lrclib", lambda **k: [_lrclib_item("Song", "Band", None, LINE_LRC)])
    monkeypatch.setattr(karaoke, "add_word_timings", lambda *a, **k: None)
    monkeypatch.setattr(karaoke, "_media_duration", lambda p: None)
    seen = {}

    def align(**kwargs):
        seen.update(kwargs)
        return "[00:02.00]realigned\n"

    monkeypatch.setattr(karaoke, "align_lyrics_to_vocals", align)
    meta = karaoke.build_karaoke_bundle(title="Song", artist="Band", lyrics_lookup=True, **stems)
    assert meta["lrc_source"] == "lrclib+aligned:small"
    assert seen["plain_lyrics"] == "plain"


def test_api_reprep_reuses_existing_lrc_and_validates_style(karaoke_client, monkeypatch):
    def fake_ffmpeg(args):
        Path(args[-1]).write_bytes(b"ID3-dulled")

    monkeypatch.setattr(karaoke, "_run_ffmpeg", fake_ffmpeg)

    res = karaoke_client.post(
        "/api/jobs",
        files={"file": ("Ballad.mp3", b"fake-mp3", "audio/mpeg")},
        data={
            "output_format": "MP3",
            "karaoke": "true",
            "title": "Ballad",
            "backing_style": "pure",
            "lyrics": "[00:05.00]Original lyrics line",
        },
    )
    assert res.status_code == 200
    job_id = res.json()["id"]
    done = _wait_completed(karaoke_client, job_id)
    assert done["karaoke_files"]["backing_style"] == "pure"

    # Unknown backing style rejected with 400
    bad = karaoke_client.post(f"/api/jobs/{job_id}/karaoke", json={"backing_style": "kazoo"})
    assert bad.status_code == 400

    # Re-prep with reuse_lrc=True switches to dulled without needing Whisper or re-pasting lyrics
    reprep = karaoke_client.post(
        f"/api/jobs/{job_id}/karaoke",
        json={"title": "Ballad", "backing_style": "dulled", "reuse_lrc": True},
    )
    assert reprep.status_code == 200
    done2 = _wait_completed(karaoke_client, job_id)
    assert done2["karaoke_error"] is None
    assert done2["karaoke_files"]["backing_style"] == "dulled"
    lrc = karaoke_client.get(f"/api/jobs/{job_id}/karaoke/lrc").json()["lrc"]
    assert "Original lyrics line" in lrc


def test_api_lrclib_search(karaoke_client, monkeypatch):
    def fake_search(query=None, track_name=None, artist_name=None):
        return [
            {
                "id": 1,
                "track_name": "All I Want for Christmas Is You",
                "artist_name": "Mariah Carey",
                "album_name": "Merry Christmas",
                "duration": 241,
                "has_synced": True,
                "synced_lyrics": "[00:06.00]I don't want a lot for Christmas",
                "plain_lyrics": "I don't want a lot for Christmas",
            }
        ]

    monkeypatch.setattr(karaoke, "search_lrclib", fake_search)
    assert karaoke_client.get("/api/karaoke/lrclib").status_code == 400
    resp = karaoke_client.get("/api/karaoke/lrclib?q=Mariah+Carey")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["has_synced"] is True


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
    monkeypatch.setattr(karaoke, "_run_ffmpeg", lambda args: Path(args[-1]).write_bytes(b"ID3-dulled"))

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


def _fake_melody():
    np = pytest.importorskip("numpy")
    return karaoke.Melody(
        times=np.arange(100) * 0.01,
        midi=np.full(100, 60.04),
        voiced=np.arange(100) >= 50,
        level=np.ones(100),
        duration=1.0,
    )


def test_melody_json_is_evenly_spaced_with_silence_as_null(tmp_path):
    path = karaoke.write_melody_json(_fake_melody(), tmp_path / "m.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert (data["format"], data["version"], data["step"]) == ("karaoke-melody", 1, 0.02)
    assert len(data["midi"]) == 50
    assert data["midi"][:25] == [None] * 25
    assert data["midi"][25:] == [60.0] * 25


def test_vocal_slider_pack_carries_vocals_and_melody(tmp_path, monkeypatch):
    stems = _fake_stems(tmp_path)
    melody = _fake_melody()
    tracked = []
    monkeypatch.setattr(karaoke, "track_melody", lambda path: tracked.append(path) or melody)
    lyrics = {"lyrics_text": "[00:01.00]<00:01.00>Hey"}

    meta = karaoke.build_karaoke_bundle(title="Song", backing_style="vocal_slider", **lyrics, **stems)
    names = ["Song.lrc", "Song.melody.json", "Song.mp3", "Song.vocals.mp3"]
    with zipfile.ZipFile(tmp_path / meta["zip"]) as zf:
        assert sorted(zf.namelist()) == names
        assert zf.read("Song.mp3") == b"i"
        assert zf.read("Song.vocals.mp3") == b"v"

    # Editing the lyrics must not drop the extra files.
    karaoke.update_karaoke_lrc(tmp_path, meta, "[00:01.00]Edited")
    with zipfile.ZipFile(tmp_path / meta["zip"]) as zf:
        assert sorted(zf.namelist()) == names

    # A re-prep under another name reuses the melody, and only the slider style adds vocals.
    again = karaoke.build_karaoke_bundle(title="Renamed", backing_style="pure", **lyrics, **stems)
    assert (again["melody"], again["vocals"]) == ("Renamed.melody.json", None)
    assert len(tracked) == 1

    with pytest.raises(ValueError, match="Vocals stem"):
        karaoke.build_karaoke_bundle(
            tmp_path, [stems["stem_paths"][1], tmp_path / "abc_(Drums)_m.mp3"], tmp_path, "X",
            backing_style="vocal_slider",
        )


def test_pack_is_still_made_when_no_melody_is_found(tmp_path, monkeypatch):
    def nothing(path):
        raise RuntimeError("No clear vocal pitch detected")

    monkeypatch.setattr(karaoke, "track_melody", nothing)
    meta = karaoke.build_karaoke_bundle(
        title="Rap", backing_style="pure", lyrics_text="[00:01.00]Yo", **_fake_stems(tmp_path)
    )
    assert meta["melody"] is None
    with zipfile.ZipFile(tmp_path / meta["zip"]) as zf:
        assert sorted(zf.namelist()) == ["Rap.lrc", "Rap.mp3"]


@pytest.mark.parametrize(("chosen", "used"), [("large-v3", "small"), ("medium", "small"), ("base", "base")])
def test_lyrics_are_never_timed_with_the_larger_models(monkeypatch, tmp_path, chosen, used):
    loaded = []
    fake = SimpleNamespace(load_faster_whisper=lambda name, **kwargs: loaded.append(name) or object())
    monkeypatch.setitem(sys.modules, "stable_whisper", fake)
    karaoke._clear_whisper_cache()
    try:
        karaoke._load_stable_aligner(chosen, tmp_path)
    finally:
        karaoke._clear_whisper_cache()
    assert loaded == [used]
