"""Karaoke Stage preparation pipeline (.mp3 backing track + Enhanced .lrc + .zip).

Produces matched ``<Title>.mp3`` + ``<Title>.lrc`` pairs ready for direct import
into Karaoke Stage (single upload or Add Song -> Select Folder).

All heavy speech-recognition dependencies (``faster-whisper``, ``stable-ts``)
are imported lazily so base installs and CI remain lightweight.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

WHISPER_MODELS = ("tiny", "base", "small", "medium", "large-v3")
DEFAULT_WHISPER_MODEL = "small"
DEFAULT_KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"

BACKING_STYLES = ("dulled", "synth_melody", "pure", "guide_soft", "guide_medium")
DEFAULT_BACKING_STYLE = "dulled"

_LRC_TIMESTAMP_RE = re.compile(r"\[\d{1,2}:\d{2}(?:\.\d{1,3})?\]")
_AUDIO_EXT_RE = re.compile(r"\.(?:wav|mp3|flac|ogg|opus|m4a|aac|wma|webm|mp4|mkv|mov)$", re.IGNORECASE)
_YT_ID_RE = re.compile(r"\s*\[[A-Za-z0-9_-]{8,15}\]\s*$")
_NOISE_TAG_RE = re.compile(
    r"\s*[\(\[]"
    r"(?:official\s+(?:music\s+)?(?:video|audio|lyric\s+video|visualizer)"
    r"|lyric\s+video|lyrics|audio|hd|4k|hq|remastered(?:\s+\d{4})?)"
    r"[\)\]]\s*",
    re.IGNORECASE,
)

_BREAK_THRESHOLD_SECONDS = 4.0
_LINE_PAUSE_SECONDS = 0.85
_MAX_WORDS_PER_LINE = 10
_MAX_CHARS_PER_LINE = 54

_HALLUCINATION_LINE_RE = re.compile(
    r"^(?:\d+\.?|thank you(?:\s+for\s+watching)?\.?|thanks\s+for\s+watching\.?|"
    r"subscribe\.?|like\s+and\s+subscribe\.?|mbc\.?|subtitles\s+by.*)$",
    re.IGNORECASE,
)

# Single-slot Whisper model caches (safe under JobStore's single-worker executor).
_cached_whisper_key: tuple[str, str, str] | None = None
_cached_whisper_model: object | None = None
_cached_aligner_key: tuple[str, str, str] | None = None
_cached_aligner_model: object | None = None


@dataclass
class TimedWord:
    start: float
    text: str
    end: float | None = None


@dataclass
class TimedSegment:
    start: float
    end: float
    text: str
    words: list[TimedWord] | None = None


def check_transcriber() -> str | None:
    """Return the available local speech transcriber name, or None."""
    if importlib.util.find_spec("faster_whisper") is not None:
        return "faster-whisper"
    return None


def check_aligner() -> str | None:
    """Return the available forced-alignment engine name, or None."""
    if importlib.util.find_spec("stable_whisper") is not None:
        return "stable-ts"
    return None


def is_known_whisper_model(name: str) -> bool:
    return name in WHISPER_MODELS


def is_known_backing_style(style: str) -> bool:
    return style in BACKING_STYLES


def sanitize_song_title(raw: str) -> str:
    """Turn a filename or user-supplied title into a clean Karaoke Stage base name."""
    base = Path(raw.replace("\\", "/")).name
    name = _AUDIO_EXT_RE.sub("", base)
    cleaned = re.sub(r"[\x00-\x1f<>:\"/\\|?*]+", " ", name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned or "Karaoke Track"


def clean_media_title(raw: str) -> str:
    """Strip YouTube IDs and tags like '(Official Video)' for search / default titles."""
    name = sanitize_song_title(raw)
    name = _YT_ID_RE.sub("", name)
    name = _NOISE_TAG_RE.sub(" ", name)
    name = re.sub(r"\s+", " ", name).strip(" -.")
    return name or sanitize_song_title(raw)


def format_lrc_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.xx (centisecond precision, clamped >= 0)."""
    clamped = max(0.0, float(seconds))
    total_cs = round(clamped * 100)
    minutes, rem_cs = divmod(total_cs, 6000)
    secs, cs = divmod(rem_cs, 100)
    return f"{minutes:02d}:{secs:02d}.{cs:02d}"


def has_timed_lrc_lines(text: str) -> bool:
    """Match Karaoke Stage's LRC validator: at least one timed line with lyric text."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        matches = list(_LRC_TIMESTAMP_RE.finditer(line))
        if not matches:
            continue
        lyric_text = line[matches[-1].end() :].strip()
        if lyric_text:
            return True
    return False


def _is_hallucination_line(text: str) -> bool:
    return bool(_HALLUCINATION_LINE_RE.match(text.strip()))


def split_segments_into_karaoke_lines(
    segments: list[TimedSegment],
    pause_seconds: float = _LINE_PAUSE_SECONDS,
    max_words: int = _MAX_WORDS_PER_LINE,
    max_chars: int = _MAX_CHARS_PER_LINE,
) -> list[TimedSegment]:
    """Break long Whisper segments into singable karaoke lines on pauses & line length."""
    result: list[TimedSegment] = []

    for seg in segments:
        words = [w for w in (seg.words or []) if w.text.strip()]
        if not words:
            text = seg.text.strip()
            if text and not _is_hallucination_line(text):
                result.append(TimedSegment(start=seg.start, end=seg.end, text=text, words=None))
            continue

        buf: list[TimedWord] = []
        buf_chars = 0

        def flush(seg_end: float | None = None) -> None:
            nonlocal buf, buf_chars
            if not buf:
                return
            joined = " ".join(w.text.strip() for w in buf)
            if not _is_hallucination_line(joined):
                line_start = buf[0].start
                last = buf[-1]
                if last.end is not None:
                    line_end = last.end
                elif seg_end is not None:
                    line_end = max(seg_end, line_start)
                else:
                    line_end = max(last.start + 0.3, line_start)
                result.append(TimedSegment(start=line_start, end=line_end, text=joined, words=list(buf)))
            buf = []
            buf_chars = 0

        for word in words:
            token = word.text.strip()
            if buf:
                prev = buf[-1]
                if prev.end is not None:
                    is_pause = (word.start - prev.end) >= pause_seconds
                else:
                    is_pause = (word.start - prev.start) >= max(1.6, pause_seconds * 2.0)
                prev_punct = prev.text.strip().endswith((".", "?", "!"))
                would_overflow = len(buf) >= max_words or (buf_chars + len(token) + 1) > max_chars
                if is_pause or would_overflow or (prev_punct and len(buf) >= 3):
                    flush()
            buf.append(TimedWord(start=word.start, end=word.end, text=token))
            buf_chars += len(token) + (1 if len(buf) > 1 else 0)

        flush(seg_end=seg.end)

    return result


def build_enhanced_lrc(
    segments: list[TimedSegment],
    title: str | None = None,
    artist: str | None = None,
    break_threshold: float = _BREAK_THRESHOLD_SECONDS,
    split_lines: bool = True,
) -> str:
    """Build Enhanced LRC compatible with Karaoke Stage's LrcRenderer.

    Uses ``[mm:ss.xx]<mm:ss.xx>word <mm:ss.xx>word`` for word-level highlighting
    and emits timed blank lines during long instrumental breaks.
    """
    lines: list[str] = []
    if title:
        lines.append(f"[ti:{title.strip()}]")
    if artist:
        lines.append(f"[ar:{artist.strip()}]")
    lines.append("[by:VoxSplit]")
    if lines:
        lines.append("")

    processed = split_segments_into_karaoke_lines(segments) if split_lines else segments

    prev_end: float | None = None
    for seg in processed:
        words = [w for w in (seg.words or []) if w.text.strip()]
        text = seg.text.strip()
        if not words and not text:
            continue

        line_start = words[0].start if words else seg.start

        # Insert a timed blank line so Karaoke Stage clears lyrics on long breaks.
        if prev_end is not None and (line_start - prev_end) >= break_threshold:
            blank_ts = format_lrc_timestamp(min(prev_end + 0.5, line_start - 0.5))
            lines.append(f"[{blank_ts}]")

        start_ts = format_lrc_timestamp(line_start)
        if words:
            parts = []
            for idx, word in enumerate(words):
                token = word.text.strip()
                suffix = " " if idx < len(words) - 1 else ""
                parts.append(f"<{format_lrc_timestamp(word.start)}>{token}{suffix}")
            lines.append(f"[{start_ts}]{''.join(parts)}")
        else:
            lines.append(f"[{start_ts}]{text}")

        prev_end = max(seg.end, line_start)

    return "\n".join(lines).rstrip() + "\n"


def normalize_user_lrc(lrc_text: str, title: str | None = None, artist: str | None = None) -> str:
    """Ensure a user-provided LRC has normalized line endings and optional header tags."""
    cleaned = lrc_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not has_timed_lrc_lines(cleaned):
        raise ValueError("LRC text has no timed lyric lines (expected timestamps like [00:12.50]).")

    header: list[str] = []
    lower = cleaned.lower()
    if title and "[ti:" not in lower:
        header.append(f"[ti:{title.strip()}]")
    if artist and "[ar:" not in lower:
        header.append(f"[ar:{artist.strip()}]")
    if header:
        return "\n".join(header) + "\n" + cleaned + "\n"
    return cleaned + "\n"


def search_lrclib(
    query: str | None = None,
    track_name: str | None = None,
    artist_name: str | None = None,
    timeout: float = 8.0,
) -> list[dict]:
    """Query lrclib.net for community-synced (.lrc) and plain lyrics."""
    params: dict[str, str] = {}
    if track_name and track_name.strip():
        params["track_name"] = track_name.strip()
        if artist_name and artist_name.strip():
            params["artist_name"] = artist_name.strip()
    elif query and query.strip():
        params["q"] = clean_media_title(query)
    else:
        return []

    url = "https://lrclib.net/api/search?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "VoxSplit/0.2 (https://github.com/michael-borck/voxsplit)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))

    if not isinstance(raw, list):
        return []

    results: list[dict] = []
    for item in raw[:12]:
        if not isinstance(item, dict):
            continue
        synced = (item.get("syncedLyrics") or "").strip()
        plain = (item.get("plainLyrics") or "").strip()
        if not synced and not plain:
            continue
        results.append(
            {
                "id": item.get("id"),
                "track_name": item.get("trackName") or item.get("name") or "",
                "artist_name": item.get("artistName") or "",
                "album_name": item.get("albumName") or "",
                "duration": item.get("duration"),
                "has_synced": bool(synced and has_timed_lrc_lines(synced)),
                "synced_lyrics": synced or None,
                "plain_lyrics": plain or None,
            }
        )
    # Prefer synced results first.
    results.sort(key=lambda r: (not r["has_synced"],))
    return results


def _stem_tag(path: Path) -> str:
    """Extract normalized stem tag from an audio-separator filename."""
    m = re.search(r"_\(([^)]+)\)(?:_|\.)", path.name)
    if m:
        return m.group(1).strip().lower()
    m = re.search(r"_([a-z0-9_]+)\.[^.]+$", path.name, re.IGNORECASE)
    return m.group(1).strip().lower() if m else path.stem.lower()


def classify_stems(stem_paths: list[Path]) -> tuple[Path | None, Path | None, list[Path]]:
    """Return ``(vocals, instrumental, backing_stems)`` from separation outputs."""
    vocals: Path | None = None
    instrumental: Path | None = None
    backing: list[Path] = []

    for path in stem_paths:
        tag = _stem_tag(path)
        if tag in {"instrumental", "no vocals", "no_vocals", "music", "accompaniment"}:
            instrumental = path
        elif tag in {"vocals", "vocal", "lead vocals", "dry"}:
            vocals = path
        elif tag in {"drums", "bass", "other", "guitar", "piano", "backing vocals"}:
            backing.append(path)

    if vocals is None and instrumental is None and len(stem_paths) == 2:
        vocals, instrumental = stem_paths[0], stem_paths[1]
    elif vocals is not None and instrumental is None and not backing:
        others = [p for p in stem_paths if p != vocals]
        if len(others) == 1:
            instrumental = others[0]
        else:
            backing = others

    return vocals, instrumental, backing


def _run_ffmpeg(args: list[str]) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to encode MP3 karaoke tracks but was not found on PATH")
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"ffmpeg failed: {detail}")


def synthesize_guide_melody(
    vocals_path: Path,
    dst_wav: Path,
    progress_cb: Callable[[str, float | None], None] | None = None,
) -> Path:
    """Extract vocal pitch contour (F0) and synthesize a warm flute/piano guide melody WAV."""
    try:
        import librosa
        import numpy as np
        import soundfile as sf
        from scipy.ndimage import gaussian_filter1d, median_filter
    except ImportError as exc:
        raise RuntimeError(
            "Synth guide melody requires librosa, numpy, scipy, and soundfile."
        ) from exc

    if progress_cb:
        progress_cb("synthesizing_melody", None)

    analysis_sr = 22050
    hop_length = 256
    frame_length = 2048
    out_sr = 44100

    y, _ = librosa.load(str(vocals_path), sr=analysis_sr, mono=True)
    if y.size == 0:
        raise RuntimeError("Vocals stem is empty; cannot synthesize guide melody")

    f0, _voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C6")),
        sr=analysis_sr,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    n_frames = min(len(f0), len(voiced_prob), len(rms))
    f0 = f0[:n_frames]
    voiced_prob = voiced_prob[:n_frames]
    rms = rms[:n_frames]

    rms_peak = float(np.max(rms)) if n_frames > 0 else 0.0
    if rms_peak <= 1e-6:
        raise RuntimeError("Vocals stem is silent; cannot synthesize guide melody")

    active = np.isfinite(f0) & (voiced_prob >= 0.42) & (rms >= 0.04 * rms_peak)
    if not np.any(active):
        raise RuntimeError("No clear vocal pitch detected to synthesize a guide melody")

    # Smooth pitch in MIDI space across active regions to eliminate octave glitches & jitter.
    midi = np.full(n_frames, np.nan, dtype=np.float64)
    midi[active] = librosa.hz_to_midi(f0[active])

    # Interpolate tiny unvoiced gaps (<= ~90ms) so notes stay legato, then median + gaussian smooth.
    valid_idx = np.flatnonzero(np.isfinite(midi))
    filled_midi = np.interp(np.arange(n_frames), valid_idx, midi[valid_idx])
    smoothed_midi = gaussian_filter1d(median_filter(filled_midi, size=7), sigma=1.4)
    smoothed_hz = librosa.midi_to_hz(smoothed_midi)

    # Smooth amplitude envelope so note starts/ends fade gently without clicks.
    env = np.where(active, np.sqrt(np.clip(rms / rms_peak, 0.0, 1.0)), 0.0)
    env = gaussian_filter1d(env.astype(np.float64), sigma=2.2)

    duration = len(y) / float(analysis_sr)
    n_out = max(1, int(round(duration * out_sr)))
    frame_times = librosa.frames_to_time(np.arange(n_frames), sr=analysis_sr, hop_length=hop_length)
    sample_times = np.linspace(0.0, duration, n_out, endpoint=False)

    hz_samples = np.interp(sample_times, frame_times, smoothed_hz)
    env_samples = np.interp(sample_times, frame_times, env)

    # Warm flute/electric-piano harmonic blend (fundamental + soft 2nd & 3rd harmonics).
    phase = 2.0 * np.pi * np.cumsum(hz_samples / float(out_sr))
    wave = (0.68 * np.sin(phase) + 0.24 * np.sin(2.0 * phase) + 0.08 * np.sin(3.0 * phase)) * env_samples

    peak = float(np.max(np.abs(wave)))
    if peak > 1e-6:
        wave = (wave / peak) * 0.45

    stereo = np.stack([wave, wave], axis=-1).astype(np.float32)
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav), stereo, out_sr, subtype="PCM_16")
    return dst_wav


def ensure_karaoke_mp3(
    instrumental: Path | None,
    backing_stems: list[Path],
    dst_mp3: Path,
    vocals: Path | None = None,
    guide_vocal: float = 0.0,
    backing_style: str | None = None,
    bitrate: str = "192k",
    progress_cb: Callable[[str, float | None], None] | None = None,
) -> Path:
    """Create the ``<Title>.mp3`` backing track required by Karaoke Stage.

    Supported ``backing_style`` values:
    - ``"dulled"``: full backing track + lead vocals softened with warm low-pass EQ (~35%)
    - ``"synth_melody"``: full backing track + synthesized guide melody instrument from vocals
    - ``"pure"``: pure instrumental (no lead vocal)
    - ``"guide_soft"``: subtle raw guide vocal (15%)
    - ``"guide_medium"``: clear raw guide vocal (30%)
    """
    dst_mp3.parent.mkdir(parents=True, exist_ok=True)
    guide = max(0.0, min(0.5, float(guide_vocal or 0.0)))

    # Resolve style while keeping legacy numeric `guide_vocal` backward-compatible.
    style = backing_style
    if not style:
        style = "guide_custom" if guide > 0.0 else "pure"
    elif style == "pure" and guide > 0.0:
        style = "guide_custom"

    base_stems = [instrumental] if instrumental is not None else list(backing_stems)
    if not base_stems:
        raise ValueError("No instrumental or backing stems available to create karaoke MP3")

    # Fast path: single instrumental MP3 with pure style.
    if len(base_stems) == 1 and style == "pure":
        src = base_stems[0]
        if src.suffix.lower() == ".mp3":
            if src.resolve() != dst_mp3.resolve():
                shutil.copy2(src, dst_mp3)
            return dst_mp3
        _run_ffmpeg(["-i", str(src), "-c:a", "libmp3lame", "-b:a", bitrate, str(dst_mp3)])
        return dst_mp3

    inputs: list[str] = []
    filter_parts: list[str] = []
    mix_labels: list[str] = []
    temp_melody: Path | None = None

    for idx, stem in enumerate(base_stems):
        inputs.extend(["-i", str(stem)])
        label = f"b{idx}"
        filter_parts.append(f"[{idx}:a]volume=1.0[{label}]")
        mix_labels.append(f"[{label}]")

    try:
        has_vocals = vocals is not None and vocals.is_file()
        if style == "dulled" and has_vocals:
            v_idx = len(base_stems)
            vol = guide if guide > 0.0 else 0.35
            inputs.extend(["-i", str(vocals)])
            filter_parts.append(
                f"[{v_idx}:a]highpass=f=180,lowpass=f=1800,"
                f"equalizer=f=3000:width_type=q:width=1:g=-8,volume={vol:.3f}[gv]"
            )
            mix_labels.append("[gv]")
        elif style == "synth_melody" and has_vocals:
            temp_melody = dst_mp3.with_suffix(".melody.wav")
            synthesize_guide_melody(vocals, temp_melody, progress_cb=progress_cb)
            m_idx = len(base_stems)
            inputs.extend(["-i", str(temp_melody)])
            filter_parts.append(
                f"[{m_idx}:a]lowpass=f=3200,aecho=0.8:0.7:45:0.18,volume=0.55[mel]"
            )
            mix_labels.append("[mel]")
        elif style in ("guide_soft", "guide_medium", "guide_custom") and has_vocals:
            vol = {"guide_soft": 0.15, "guide_medium": 0.30}.get(style, guide)
            if vol > 0.0:
                v_idx = len(base_stems)
                inputs.extend(["-i", str(vocals)])
                filter_parts.append(f"[{v_idx}:a]volume={vol:.3f}[gv]")
                mix_labels.append("[gv]")

        if len(mix_labels) == 1:
            _run_ffmpeg(["-i", str(base_stems[0]), "-c:a", "libmp3lame", "-b:a", bitrate, str(dst_mp3)])
            return dst_mp3

        amix = (
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=longest:normalize=0,"
            "alimiter=limit=0.98"
        )
        filter_complex = ";".join([*filter_parts, amix])
        _run_ffmpeg(
            [*inputs, "-filter_complex", filter_complex, "-c:a", "libmp3lame", "-b:a", bitrate, str(dst_mp3)]
        )
        return dst_mp3
    finally:
        if temp_melody is not None:
            temp_melody.unlink(missing_ok=True)


def _clear_whisper_cache() -> None:
    global _cached_whisper_key, _cached_whisper_model, _cached_aligner_key, _cached_aligner_model
    _cached_whisper_key = None
    _cached_whisper_model = None
    _cached_aligner_key = None
    _cached_aligner_model = None


def _whisper_device() -> tuple[str, str]:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def _load_whisper_model(whisper_model: str, model_dir: Path):
    global _cached_whisper_key, _cached_whisper_model
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Auto-generating .lrc lyrics requires faster-whisper. "
            "Install it with: pip install 'voxsplit[karaoke]' "
            "(or paste/search an existing timed .lrc file)."
        ) from exc

    device, compute_type = _whisper_device()
    cache_dir = model_dir / "whisper"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = (whisper_model, device, str(cache_dir.resolve()))
    if _cached_whisper_key == key and _cached_whisper_model is not None:
        return _cached_whisper_model

    logger.info("Loading Whisper model %s on %s (%s)", whisper_model, device, compute_type)
    model = WhisperModel(
        whisper_model,
        device=device,
        compute_type=compute_type,
        download_root=str(cache_dir),
    )
    _cached_whisper_key = key
    _cached_whisper_model = model
    return model


def _load_stable_aligner(whisper_model: str, model_dir: Path):
    global _cached_aligner_key, _cached_aligner_model
    import stable_whisper

    device, compute_type = _whisper_device()
    cache_dir = model_dir / "whisper"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = (whisper_model, device, str(cache_dir.resolve()))
    if _cached_aligner_key == key and _cached_aligner_model is not None:
        return _cached_aligner_model

    logger.info("Loading stable-ts aligner (%s) on %s (%s)", whisper_model, device, compute_type)
    model = stable_whisper.load_faster_whisper(
        whisper_model,
        device=device,
        compute_type=compute_type,
        download_root=str(cache_dir),
    )
    _cached_aligner_key = key
    _cached_aligner_model = model
    return model


def align_lyrics_to_vocals(
    vocals_path: Path,
    plain_lyrics: str,
    model_dir: Path,
    title: str | None = None,
    artist: str | None = None,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    language: str | None = None,
    progress_cb: Callable[[str, float | None], None] | None = None,
) -> str:
    """Forced-align user-provided plain lyrics onto the isolated vocals stem via stable-ts."""
    if not is_known_whisper_model(whisper_model):
        raise ValueError(f"Unknown Whisper model: {whisper_model}")
    if progress_cb:
        progress_cb("aligning", None)

    model = _load_stable_aligner(whisper_model, model_dir)
    lang = (language or "").strip().lower() or "en"
    aligned = model.align(str(vocals_path), plain_lyrics.strip(), language=lang)

    segments: list[TimedSegment] = []
    for seg in getattr(aligned, "segments", []):
        seg_words: list[TimedWord] | None = None
        if getattr(seg, "words", None):
            seg_words = [
                TimedWord(
                    start=float(w.start),
                    end=float(w.end) if getattr(w, "end", None) is not None else None,
                    text=str(w.word),
                )
                for w in seg.words
                if str(getattr(w, "word", "")).strip()
            ]
        segments.append(
            TimedSegment(
                start=float(seg.start),
                end=float(seg.end),
                text=str(seg.text or "").strip(),
                words=seg_words,
            )
        )

    lrc = build_enhanced_lrc(segments, title=title, artist=artist, split_lines=True)
    if not has_timed_lrc_lines(lrc):
        raise RuntimeError("Forced alignment could not match the lyrics to the vocals audio.")
    return lrc


def transcribe_vocals_to_lrc(
    vocals_path: Path,
    model_dir: Path,
    title: str | None = None,
    artist: str | None = None,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    language: str | None = None,
    lyrics_hint: str | None = None,
    progress_cb: Callable[[str, float | None], None] | None = None,
) -> str:
    """Transcribe an isolated vocals stem into word-timed Enhanced LRC.

    Uses singing-safe Whisper settings: ``vad_filter=False`` (Silero speech VAD
    drops sustained singing notes) and ``condition_on_previous_text=False``
    (prevents numbered-list and loop hallucinations across musical breaks).
    """
    if not is_known_whisper_model(whisper_model):
        raise ValueError(f"Unknown Whisper model: {whisper_model}")

    if progress_cb:
        progress_cb("transcribing", None)

    model = _load_whisper_model(whisper_model, model_dir)
    kwargs: dict = {
        "word_timestamps": True,
        "vad_filter": False,
        "condition_on_previous_text": False,
        "no_speech_threshold": 0.8,
        "compression_ratio_threshold": 2.2,
    }
    if language and language.strip():
        kwargs["language"] = language.strip().lower()
    if lyrics_hint and lyrics_hint.strip():
        kwargs["initial_prompt"] = lyrics_hint.strip()[:1000]

    raw_segments, info = model.transcribe(str(vocals_path), **kwargs)
    total_duration = getattr(info, "duration", None) or 0.0

    segments: list[TimedSegment] = []
    for seg in raw_segments:
        seg_words: list[TimedWord] | None = None
        if getattr(seg, "words", None):
            seg_words = [
                TimedWord(
                    start=float(w.start),
                    end=float(w.end) if getattr(w, "end", None) is not None else None,
                    text=str(w.word),
                )
                for w in seg.words
                if str(getattr(w, "word", "")).strip()
            ]
        segments.append(
            TimedSegment(
                start=float(seg.start),
                end=float(seg.end),
                text=str(seg.text or "").strip(),
                words=seg_words,
            )
        )
        if progress_cb and total_duration > 0:
            pct = round(min(99.0, max(0.0, 100.0 * float(seg.end) / total_duration)), 1)
            progress_cb("transcribing", pct)

    lrc = build_enhanced_lrc(segments, title=title, artist=artist, split_lines=True)
    if not has_timed_lrc_lines(lrc):
        raise RuntimeError(
            "No sung lyrics were detected in the vocals stem. "
            "Try a different model or paste/search an existing .lrc file."
        )
    return lrc


def write_karaoke_zip(mp3_path: Path, lrc_path: Path, zip_path: Path) -> Path:
    """Bundle ``<Title>.mp3`` and ``<Title>.lrc`` into a Karaoke Stage ZIP."""
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(mp3_path, arcname=mp3_path.name, compress_type=zipfile.ZIP_STORED)
        zf.write(lrc_path, arcname=lrc_path.name, compress_type=zipfile.ZIP_DEFLATED)
    tmp_zip.replace(zip_path)
    return zip_path


def build_karaoke_bundle(
    output_dir: Path,
    stem_paths: list[Path],
    model_dir: Path,
    title: str,
    artist: str | None = None,
    lyrics_text: str | None = None,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    language: str | None = None,
    guide_vocal: float = 0.0,
    backing_style: str | None = None,
    progress_cb: Callable[[str, float | None], None] | None = None,
) -> dict:
    """Create ``<Title>.mp3``, ``<Title>.lrc``, and ``<Title>.zip`` in ``output_dir``.

    Lyrics strategy:
    1. If ``lyrics_text`` already has timed ``[mm:ss.xx]`` lines -> validate & pair directly.
    2. If ``lyrics_text`` is plain untimed lyrics AND ``stable-ts`` is installed ->
       forced-align the exact lyrics onto the isolated Vocals stem.
    3. Otherwise -> transcribe the isolated Vocals stem with singing-tuned ``faster-whisper``
       (using ``lyrics_text`` as an ``initial_prompt`` hint if provided).
    """
    clean_title = sanitize_song_title(title)
    clean_artist = artist.strip() if artist and artist.strip() else None
    guide = max(0.0, min(0.5, float(guide_vocal or 0.0)))
    resolved_style = backing_style or ("guide_custom" if guide > 0.0 else "pure")

    vocals, instrumental, backing = classify_stems(stem_paths)
    mp3_path = output_dir / f"{clean_title}.mp3"
    lrc_path = output_dir / f"{clean_title}.lrc"
    zip_path = output_dir / f"{clean_title}.zip"

    if progress_cb:
        progress_cb("packaging", None)
    ensure_karaoke_mp3(
        instrumental,
        backing,
        mp3_path,
        vocals=vocals,
        guide_vocal=guide,
        backing_style=resolved_style,
        progress_cb=progress_cb,
    )

    if lyrics_text and has_timed_lrc_lines(lyrics_text):
        lrc_content = normalize_user_lrc(lyrics_text, title=clean_title, artist=clean_artist)
        lrc_source = "provided"
    elif lyrics_text and lyrics_text.strip() and check_aligner() is not None:
        if vocals is None:
            raise RuntimeError("Could not locate a Vocals stem for forced alignment.")
        lrc_content = align_lyrics_to_vocals(
            vocals_path=vocals,
            plain_lyrics=lyrics_text,
            model_dir=model_dir,
            title=clean_title,
            artist=clean_artist,
            whisper_model=whisper_model,
            language=language,
            progress_cb=progress_cb,
        )
        lrc_source = f"aligned:{whisper_model}"
    else:
        if vocals is None:
            raise RuntimeError(
                "Could not locate a Vocals stem for transcription. "
                "Provide timed .lrc lyrics or use a vocal separation model."
            )
        lrc_content = transcribe_vocals_to_lrc(
            vocals_path=vocals,
            model_dir=model_dir,
            title=clean_title,
            artist=clean_artist,
            whisper_model=whisper_model,
            language=language,
            lyrics_hint=lyrics_text,
            progress_cb=progress_cb,
        )
        lrc_source = f"whisper:{whisper_model}"

    if progress_cb:
        progress_cb("packaging", 99.0)
    lrc_path.write_text(lrc_content, encoding="utf-8")
    write_karaoke_zip(mp3_path, lrc_path, zip_path)

    return {
        "title": clean_title,
        "artist": clean_artist,
        "mp3": mp3_path.name,
        "lrc": lrc_path.name,
        "zip": zip_path.name,
        "lrc_source": lrc_source,
        "guide_vocal": guide,
        "backing_style": resolved_style,
    }


def update_karaoke_lrc(output_dir: Path, karaoke_meta: dict, new_lrc_text: str) -> dict:
    """Validate updated LRC text, overwrite ``<Title>.lrc``, and rebuild ``<Title>.zip``."""
    mp3_path = output_dir / karaoke_meta["mp3"]
    lrc_path = output_dir / karaoke_meta["lrc"]
    zip_path = output_dir / karaoke_meta["zip"]
    if not mp3_path.is_file():
        raise FileNotFoundError(f"Karaoke MP3 not found: {mp3_path.name}")

    normalized = normalize_user_lrc(
        new_lrc_text,
        title=karaoke_meta.get("title"),
        artist=karaoke_meta.get("artist"),
    )
    lrc_path.write_text(normalized, encoding="utf-8")
    write_karaoke_zip(mp3_path, lrc_path, zip_path)

    updated = dict(karaoke_meta)
    updated["lrc_source"] = "edited"
    return updated
