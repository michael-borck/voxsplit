import sys
import types
from pathlib import Path

import pytest

from voxsplit import engine


def test_curated_models_valid_and_unique():
    ids = [m["id"] for m in engine.list_models()]
    assert len(ids) == len(set(ids))
    assert engine.DEFAULT_MODEL in ids
    assert "htdemucs.yaml" in ids
    assert "htdemucs_ft.yaml" in ids
    assert "htdemucs_4s.yaml" not in ids
    assert engine.is_known_model(engine.DEFAULT_MODEL)
    assert not engine.is_known_model("not_a_real_model.onnx")


def test_format_validation():
    for fmt in ("WAV", "wav", "FLAC", "mp3"):
        assert engine.is_known_format(fmt)
    assert not engine.is_known_format("exe")


def test_run_separation_invalid_format_raises(tmp_path):
    with pytest.raises(ValueError, match="Unsupported output format"):
        engine.run_separation(
            tmp_path / "in.wav",
            tmp_path / "out",
            engine.DEFAULT_MODEL,
            tmp_path / "models",
            output_format="OGG",
        )


def test_run_separation_phases_and_model_caching(tmp_path, monkeypatch):
    load_calls: list[tuple[str, str]] = []

    class FakeSeparator:
        def __init__(self, model_file_dir, output_dir, output_format="WAV"):
            self.model_file_dir = model_file_dir
            self.output_dir = Path(output_dir)
            self.output_format = output_format

        def load_model(self, model_filename):
            load_calls.append((model_filename, self.output_format))

        def separate(self, input_path):
            ext = self.output_format.lower()
            out_a = self.output_dir / f"{Path(input_path).stem}_(Vocals)_fake.{ext}"
            out_b = self.output_dir / f"{Path(input_path).stem}_(Instrumental)_fake.{ext}"
            out_a.write_bytes(b"V")
            out_b.write_bytes(b"I")
            return [out_a.name, out_b.name]

    fake_pkg = types.ModuleType("audio_separator")
    fake_sep_mod = types.ModuleType("audio_separator.separator")
    fake_sep_mod.Separator = FakeSeparator
    monkeypatch.setitem(sys.modules, "audio_separator", fake_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sep_mod)
    engine.clear_model_cache()

    try:
        in_file = tmp_path / "job1.wav"
        in_file.write_bytes(b"RIFF")
        out_root = tmp_path / "output"
        model_dir = tmp_path / "models"

        # 1st run: loads model with indeterminate progress, then separating, then writing.
        events1: list[tuple[str, float | None]] = []
        stems1 = engine.run_separation(
            in_file,
            out_root / "job1",
            engine.DEFAULT_MODEL,
            model_dir,
            progress_cb=lambda ph, pct: events1.append((ph, pct)),
            output_format="WAV",
        )
        assert len(stems1) == 2
        assert all(p.is_file() and p.parent == out_root / "job1" for p in stems1)
        assert events1[0] == ("loading_model", None)
        assert ("separating", None) in events1
        assert events1[-1] == ("writing", 99.0)
        assert len(load_calls) == 1

        # 2nd run with same model + format: reuses cached Separator (no second load_model!).
        events2: list[tuple[str, float | None]] = []
        stems2 = engine.run_separation(
            in_file,
            out_root / "job2",
            engine.DEFAULT_MODEL,
            model_dir,
            progress_cb=lambda ph, pct: events2.append((ph, pct)),
            output_format="WAV",
        )
        assert len(stems2) == 2
        assert all(p.is_file() and p.parent == out_root / "job2" for p in stems2)
        assert ("loading_model", None) not in events2
        assert events2[0] == ("separating", None)
        assert len(load_calls) == 1

        # 3rd run with different output format: reloads Separator.
        stems3 = engine.run_separation(
            in_file,
            out_root / "job3",
            engine.DEFAULT_MODEL,
            model_dir,
            output_format="FLAC",
        )
        assert all(p.suffix == ".flac" for p in stems3)
        assert len(load_calls) == 2
    finally:
        engine.clear_model_cache()


def test_progress_hook_degrades_gracefully(monkeypatch):
    # Point audio_separator.separator.architectures to missing module
    monkeypatch.setitem(sys.modules, "audio_separator.separator.architectures", None)
    saved = engine._install_progress_hook(lambda *_: None)
    assert saved == []


def test_run_separation_decodes_webm_container_and_cleans_temp_wav(tmp_path, monkeypatch):
    seen_inputs: list[Path] = []

    class FakeSeparator:
        def __init__(self, model_file_dir, output_dir, output_format="WAV"):
            self.output_dir = Path(output_dir)

        def load_model(self, model_filename):
            pass

        def separate(self, input_path):
            p = Path(input_path)
            seen_inputs.append(p)
            assert p.is_file()
            out = self.output_dir / f"{p.stem}_(Vocals)_fake.wav"
            out.write_bytes(b"V")
            return [out.name]

    def fake_decode(input_path: Path, staging_dir: Path) -> Path:
        wav = staging_dir / f"{input_path.stem}.wav"
        wav.write_bytes(b"RIFF")
        return wav

    fake_pkg = types.ModuleType("audio_separator")
    fake_sep_mod = types.ModuleType("audio_separator.separator")
    fake_sep_mod.Separator = FakeSeparator
    monkeypatch.setitem(sys.modules, "audio_separator", fake_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sep_mod)
    monkeypatch.setattr(engine, "_decode_container_to_wav", fake_decode)
    engine.clear_model_cache()

    try:
        webm = tmp_path / "yt123.webm"
        webm.write_bytes(b"fake-webm")
        stems = engine.run_separation(
            webm, tmp_path / "output" / "yt123", engine.DEFAULT_MODEL, tmp_path / "models"
        )
        assert len(stems) == 1
        assert seen_inputs[0].suffix == ".wav"
        # Temporary decoded WAV in _staging must be cleaned up.
        assert not seen_inputs[0].exists()
    finally:
        engine.clear_model_cache()
