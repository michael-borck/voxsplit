"""Play-along sheets: find a song's chords and beats, and render practice audio in any key."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import logging
import pickle
import tempfile
import types
from collections.abc import Callable, Iterator
from pathlib import Path

from voxsplit import karaoke

logger = logging.getLogger(__name__)

CHORDS_FORMAT = "karaoke-chords"
CHORDS_VERSION = 1
AUDIO_PARTS = ("song", "backing")
MAX_KEY_SHIFT = 6

_SAMPLE_RATE = 44100
# The chord detector expects standard tuning, and a guitar tuned to it should match the song.
_MIN_TUNING_CENTS = 10.0
_PITCH_CLASSES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_LETTERS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

_BEAT_MODEL = "beat_this-final0.ckpt"
_BEAT_MODEL_URL = "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt"
_BEAT_MODEL_SHA256 = "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331"

# Everything the chord detector's model files need. They use an old format that can carry
# code, so anything else in them is refused.
_CHORD_MODEL_GLOBALS = {
    ("collections", "OrderedDict"),
    ("torch", "FloatStorage"),
    ("torch._utils", "_rebuild_tensor_v2"),
}


def check_chord_detector() -> str | None:
    """Name of the installed chord detector, or None."""
    installed = all(importlib.util.find_spec(name) for name in ("lv_chordia", "beat_this"))
    return "lv-chordia" if installed else None


class _TensorsOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) not in _CHORD_MODEL_GLOBALS:
            raise pickle.UnpicklingError(f"Chord model file refers to {module}.{name}, refusing to load it")
        return super().find_class(module, name)


@contextlib.contextmanager
def _tensors_only_torch_load() -> Iterator[None]:
    """Make ``torch.load`` accept nothing but tensors (safe: jobs run on one worker thread)."""
    import torch

    strict = types.ModuleType("voxsplit_tensors_only_pickle")
    strict.Unpickler = _TensorsOnlyUnpickler
    strict.UnpicklingError = pickle.UnpicklingError
    strict.load = lambda file, **kw: _TensorsOnlyUnpickler(file, **kw).load()
    strict.loads = lambda data, **kw: _TensorsOnlyUnpickler(io.BytesIO(data), **kw).load()
    original = torch.load

    def load(file, map_location=None, **_kwargs):
        return original(file, map_location=map_location, pickle_module=strict, weights_only=False)

    torch.load = load
    try:
        yield
    finally:
        torch.load = original


def simplify_chord(label: str) -> str | None:
    """Reduce a detector label such as ``A:min7/b3`` to ``Am``. None means no chord."""
    root, _, quality = label.split("/")[0].partition(":")
    if not root or root[0] not in _LETTERS:
        return None  # "N" (no chord) and "X" (unknown)
    pitch = _LETTERS[root[0]] + root.count("#") - root.count("b")
    if quality.startswith(("dim", "hdim")):
        # A diminished chord is the top of the 7th chord a major third lower, which is easier.
        pitch, suffix = pitch - 4, "7"
    elif quality.startswith("min"):
        suffix = "m"
    elif quality.startswith(("7", "9", "11", "13")) or quality == "sus4(b7)":
        suffix = "7"
    else:
        suffix = ""
    return _PITCH_CLASSES[pitch % 12] + suffix


def chords_on_beats(
    detected: list[tuple[float, float, str | None]], beats: list[float]
) -> list[tuple[float, str | None]]:
    """Move chord changes onto beats, dropping chords heard for a single beat.

    Takes ``(start, end, chord)`` spans and returns ``(time, chord)`` changes.
    """
    if len(beats) < 2:
        per_step = [chord for _, _, chord in detected]
        times = [start for start, _, _ in detected]
        end = detected[-1][1] if detected else 0.0
    else:
        per_step = []
        times = list(beats)
        end = beats[-1] + (beats[-1] - beats[-2])
        for start, stop in zip(times, [*times[1:], end], strict=True):
            heard: dict[str | None, float] = {}
            for a, b, chord in detected:
                overlap = min(b, stop) - max(a, start)
                if overlap > 0:
                    heard[chord] = heard.get(chord, 0.0) + overlap
            per_step.append(max(heard, key=heard.get) if heard else None)
        i = 1
        while i < len(per_step):
            j = i
            while j < len(per_step) and per_step[j] == per_step[i]:
                j += 1
            if j - i == 1 and per_step[i] != per_step[i - 1]:
                per_step[i] = per_step[i - 1]
            i = j

    changes = [
        (time, chord)
        for i, (time, chord) in enumerate(zip(times, per_step, strict=True))
        if i == 0 or chord != per_step[i - 1]
    ]
    if changes and changes[-1][1] is not None:
        changes.append((end, None))
    return changes


def _parts(stem_paths: list[Path], part: str) -> list[Path]:
    vocals, instrumental, backing = karaoke.classify_stems(stem_paths)
    band = [instrumental] if instrumental is not None else list(backing)
    if not band:
        raise ValueError("A play-along sheet needs the instrumental stem, which this job does not have")
    return [vocals, *band] if part == "song" and vocals is not None else band


def _mix_args(paths: list[Path], filters: list[str]) -> list[str]:
    args = [arg for path in paths for arg in ("-i", str(path))]
    chains = [f"[{i}:a]aresample={_SAMPLE_RATE}[s{i}]" for i in range(len(paths))]
    labels = "".join(f"[s{i}]" for i in range(len(paths)))
    # normalize=0 adds the stems at full level, which gives back the original song.
    chains.append(f"{labels}amix=inputs={len(paths)}:normalize=0{''.join(',' + f for f in filters)}[out]")
    return [*args, "-filter_complex", ";".join(chains), "-map", "[out]"]


def render_audio(stem_paths: list[Path], part: str, cents: float, dst: Path) -> Path:
    """Write the song or its backing as MP3, moved by ``cents`` without changing its speed."""
    filters = []
    if abs(cents) >= 1.0:
        ratio = 2 ** (cents / 1200)
        filters = [
            f"asetrate={_SAMPLE_RATE * ratio:.0f}",
            f"aresample={_SAMPLE_RATE}",
            f"atempo={1 / ratio:.8f}",
        ]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".render-") as tmp:
        # Rendered aside and moved, so a second request never sees half a file.
        out = Path(tmp) / "audio.mp3"
        encode = ["-ac", "2", "-c:a", "libmp3lame", "-b:a", "192k", str(out)]
        karaoke._run_ffmpeg([*_mix_args(_parts(stem_paths, part), filters), *encode])
        out.replace(dst)
    return dst


def _tuning_cents(wav: Path) -> float:
    """How far the recording is from standard tuning, between -50 and 50."""
    import librosa

    audio, rate = librosa.load(str(wav), sr=22050, duration=150.0)
    harmonic = librosa.effects.harmonic(audio)
    return 100.0 * float(librosa.estimate_tuning(y=harmonic, sr=rate, resolution=0.02))


def _detect_beats(wav: Path, model_dir: Path) -> tuple[list[float], list[float]]:
    import torch
    from beat_this.inference import File2Beats

    checkpoint = model_dir / _BEAT_MODEL
    if not checkpoint.is_file():
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            _BEAT_MODEL_URL, str(checkpoint), hash_prefix=_BEAT_MODEL_SHA256, progress=False
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    beats, downbeats = File2Beats(checkpoint_path=str(checkpoint), device=device)(str(wav))
    return [float(b) for b in beats], [float(b) for b in downbeats]


def _detect_chords(wav: Path) -> list[tuple[float, float, str | None]]:
    from lv_chordia.chord_recognition import chord_recognition

    with _tensors_only_torch_load():
        found = chord_recognition(str(wav.resolve()), chord_dict_name="submission")
    return [(c["start_time"], c["end_time"], simplify_chord(c["chord"])) for c in found]


def build_chords(
    output_dir: Path,
    stem_paths: list[Path],
    model_dir: Path,
    progress_cb: Callable[[str, float | None], None] | None = None,
) -> str:
    """Find the chords and beats of a separated song. Returns the name of the JSON written."""
    if check_chord_detector() is None:
        raise RuntimeError("Play-along sheets need the chord detector: pip install 'voxsplit[chords]'")
    if progress_cb:
        progress_cb("finding_chords", None)

    with tempfile.TemporaryDirectory(prefix="voxsplit-chords-") as tmp:
        mix = Path(tmp) / "mix.wav"
        # Float samples, because the stems can add up to slightly more than full scale.
        wav_args = ["-ac", "2", "-c:a", "pcm_f32le"]
        karaoke._run_ffmpeg([*_mix_args(_parts(stem_paths, "song"), []), *wav_args, str(mix)])
        beats, downbeats = _detect_beats(mix, model_dir)
        cents = _tuning_cents(mix)
        speed = 1.0
        if abs(cents) >= _MIN_TUNING_CENTS:
            # Playing it faster or slower corrects the pitch without processing artefacts.
            speed = 2 ** (-cents / 1200)
            tuned = Path(tmp) / "tuned.wav"
            retune = f"asetrate={_SAMPLE_RATE * speed:.0f},aresample={_SAMPLE_RATE}"
            karaoke._run_ffmpeg(["-i", str(mix), "-af", retune, *wav_args, str(tuned)])
            mix = tuned
        else:
            cents = 0.0
        detected = [(a * speed, b * speed, chord) for a, b, chord in _detect_chords(mix)]

    changes = chords_on_beats(detected, beats)
    if not any(chord for _, chord in changes):
        raise RuntimeError("No chords were found in this song")
    payload = {
        "format": CHORDS_FORMAT,
        "version": CHORDS_VERSION,
        "tuning_cents": round(cents),
        "beats": [round(b, 2) for b in beats],
        "downbeats": [round(b, 2) for b in downbeats],
        "chords": [{"time": round(time, 2), "chord": chord} for time, chord in changes],
    }
    path = output_dir / karaoke.CHORDS_FILE
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return path.name
