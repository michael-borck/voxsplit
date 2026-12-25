"""Karaoke Stage preparation pipeline (.mp3 backing track + Enhanced .lrc + .zip).

Produces matched ``<Title>.mp3`` + ``<Title>.lrc`` pairs ready for direct import
into Karaoke Stage (single upload or Add Song -> Select Folder).

All heavy speech-recognition dependencies (``faster-whisper``, ``stable-ts``)
are imported lazily so base installs and CI remain lightweight.
"""

from __future__ import annotations

import difflib
import importlib.util
import json
import logging
import re
import shutil
import statistics
import subprocess
import unicodedata
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

WHISPER_MODELS = ("tiny", "base", "small", "medium", "large-v3")
DEFAULT_WHISPER_MODEL = "small"
DEFAULT_KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"

BACKING_STYLES = (
    "dulled",
    "synth_melody",
    "vocal_slider",
    "sing_along",
    "pure",
    "guide_soft",
    "guide_medium",
)
DEFAULT_BACKING_STYLE = "dulled"


@dataclass(frozen=True)
class GuideMix:
    """How a guide (lead vocal or synth melody) is levelled against the backing track."""

    filters: str  # ffmpeg filters applied before the gain ("" for none)
    target_db: float  # guide level relative to the backing while the lead is singing
    max_gain: float
    fallback_gain: float  # used when the levels cannot be measured


GUIDE_MIXES = {
    "dulled": GuideMix(
        "highpass=f=180,lowpass=f=1800,equalizer=f=3000:width_type=q:width=1:g=-8", -7.0, 1.2, 0.35
    ),
    "synth_melody": GuideMix("lowpass=f=3200,aecho=0.8:0.7:45:0.18", -3.0, 2.0, 0.55),
    "guide_soft": GuideMix("", -14.0, 0.7, 0.15),
    "guide_medium": GuideMix("", -8.0, 0.7, 0.30),
}

_LRC_TIMESTAMP_RE = re.compile(r"\[\d{1,2}:\d{2}(?:\.\d{1,3})?\]")
_LRC_WORD_TIMESTAMP_RE = re.compile(r"<\d{1,2}:\d{2}(?:\.\d{1,3})?>")
_LRC_OFFSET_RE = re.compile(r"\[offset:\s*([+-]?\d+)\s*\]", re.IGNORECASE)
_SECTION_LABEL_RE = re.compile(
    r"^[\[(](?:intro|verse|pre-?chorus|chorus|bridge|outro|hook|refrain)\b.*[\])]$", re.IGNORECASE
)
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

# LRCLIB timings are only trusted when the matched recording is about as long as ours.
_LRCLIB_MAX_DURATION_DIFF = 10.0
_LRCLIB_MAX_DURATION_DIFF_UNCHECKED = 4.0  # stricter when no aligner can verify the timings
_LINE_AGREEMENT_SECONDS = 1.5
_MIN_LINE_AGREEMENT = 0.6
_MAX_SYNCED_CANDIDATES = 3

# <Title>.melody.json: see KARAOKE_PACK.md. Karaoke Stage reads this, so bump the version
# if the meaning of a field changes.
CHORDS_FILE = "chords.json"  # Written per job by playalong.build_chords.

_MELODY_VERSION = 1
_MELODY_STEP_SECONDS = 0.02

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


@dataclass
class Melody:
    """The sung pitch of a vocals stem, one value per analysis frame."""

    times: np.ndarray  # seconds
    midi: np.ndarray  # smoothed pitch, also filled in between notes
    voiced: np.ndarray  # True while a note is being sung
    level: np.ndarray  # loudness, 0 to 1
    duration: float


@dataclass
class LyricsMatch:
    """Lyrics found on LRCLIB for a recording."""

    text: str
    synced: bool
    label: str
    artist_known: bool  # False when only the title matched, so it may be another song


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
        # macOS file names can hold decomposed accents, which LRCLIB does not match.
        params["q"] = unicodedata.normalize("NFC", clean_media_title(query))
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


def _match_tokens(text: str) -> set[str]:
    folded = unicodedata.normalize("NFKD", text.lower())
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    folded = re.sub(r"['\u2019\u2018`]", "", folded)
    return set(re.findall(r"\w+", folded))


def _without_brackets(text: str) -> str:
    return re.sub(r"[\(\[].*?[\)\]]", " ", text)


def find_lyrics(
    title: str,
    artist: str | None = None,
    duration: float | None = None,
    can_verify: bool = False,
) -> list[LyricsMatch]:
    """Find this song on LRCLIB, best match first.

    Synced lyrics come first, and only for recordings of about our length. One plain
    entry may follow, for aligning to the vocals. ``can_verify`` says the caller will
    check the timings against the vocals, which allows looser matches.
    """
    query = " ".join(part for part in (artist, title) if part)
    # Drop "| 10th Anniversary" style suffixes and "(ft. ...)" credits.
    query = re.split(r"\s*[|\uff5c]\s*", clean_media_title(query))[0]
    query = re.sub(r"[\(\[]\s*(?:ft|feat|featuring)\b[^)\]]*[\)\]]", " ", query, flags=re.IGNORECASE)
    query = re.sub(r"[-~]\s*(?:lyrics|official.*)$", " ", query, flags=re.IGNORECASE)
    query = re.sub(r"\s+", " ", re.sub(r"\s[-~]\s", " ", query)).strip()
    wanted = _match_tokens(query)
    if not wanted:
        return []
    core_query = re.sub(r"\s+", " ", _without_brackets(query)).strip()
    required = _match_tokens(core_query) or wanted

    def matching(items: list[dict]) -> list[tuple[bool, float, dict]]:
        found = []
        for item in items:
            all_track = _match_tokens(item["track_name"])
            track = _match_tokens(_without_brackets(item["track_name"])) or all_track
            artist_tokens = _match_tokens(item["artist_name"])
            if not track or len(track & wanted) / len(track) < 0.75:
                continue
            # Words left over should name the artist, or this is another song or a cover.
            rest = required - all_track
            if rest and len(rest & (artist_tokens | {"the", "and"})) / len(rest) < 0.5:
                continue
            known = bool(artist_tokens) and len(artist_tokens & wanted) / len(artist_tokens) >= 0.5
            length = item.get("duration")
            diff = abs(float(length) - duration) if length and duration else 0.0
            found.append((not known, diff, item))
        return sorted(found, key=lambda f: f[:2])

    candidates = matching(search_lrclib(query=query))
    if not candidates and core_query and core_query != query:
        candidates = matching(search_lrclib(query=core_query))

    limit = _LRCLIB_MAX_DURATION_DIFF if can_verify else _LRCLIB_MAX_DURATION_DIFF_UNCHECKED
    matches: list[LyricsMatch] = []
    for unknown, diff, item in candidates:
        text = item["synced_lyrics"]
        if len(matches) == _MAX_SYNCED_CANDIDATES:
            break
        if not item["has_synced"] or diff > limit or (unknown and not can_verify):
            continue
        if all(text != m.text for m in matches):
            label = f"{item['track_name']} \u2014 {item['artist_name']}"
            matches.append(LyricsMatch(text, True, label, not unknown))
    for unknown, _, item in candidates:
        if item["plain_lyrics"] and not unknown:
            label = f"{item['track_name']} \u2014 {item['artist_name']}"
            matches.append(LyricsMatch(item["plain_lyrics"], False, label, True))
            break
    return matches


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


def _media_duration(path: Path) -> float | None:
    """Length in seconds, or None if it cannot be read."""
    if shutil.which("ffprobe") is None:
        return None
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
    )
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return None


def track_melody(vocals_path: Path) -> Melody:
    """Follow the sung pitch (F0) through an isolated vocals stem."""
    try:
        import librosa
        import numpy as np
        from scipy.ndimage import gaussian_filter1d, median_filter
    except ImportError as exc:
        raise RuntimeError("Melody tracking requires librosa, numpy, and scipy.") from exc

    sample_rate = 22050
    hop_length = 256
    frame_length = 2048

    y, _ = librosa.load(str(vocals_path), sr=sample_rate, mono=True)
    if y.size == 0:
        raise RuntimeError("Vocals stem is empty; there is no melody to track")

    f0, _voiced_flag, _voiced_prob = librosa.pyin(
        y,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C6")),
        sr=sample_rate,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    n_frames = min(len(f0), len(rms))
    f0 = f0[:n_frames]
    rms = rms[:n_frames]

    rms_peak = float(np.max(rms)) if n_frames > 0 else 0.0
    if rms_peak <= 1e-6:
        raise RuntimeError("Vocals stem is silent; there is no melody to track")

    # pyin already decides voicing (f0 is NaN when unvoiced). Its voiced_prob runs low on
    # real singing, so gating on it as well discards about half of the correct notes.
    voiced = np.isfinite(f0) & (rms >= 0.03 * rms_peak)
    if not np.any(voiced):
        raise RuntimeError("No clear vocal pitch detected")

    # Smooth in MIDI space, with gaps filled in, to remove octave glitches and jitter.
    valid = np.flatnonzero(voiced)
    filled = np.interp(np.arange(n_frames), valid, librosa.hz_to_midi(f0[valid]))
    return Melody(
        times=librosa.frames_to_time(np.arange(n_frames), sr=sample_rate, hop_length=hop_length),
        midi=gaussian_filter1d(median_filter(filled, size=7), sigma=1.4),
        voiced=voiced,
        level=np.clip(rms / rms_peak, 0.0, 1.0),
        duration=len(y) / float(sample_rate),
    )


def write_melody_json(melody: Melody, dst: Path) -> Path:
    """Write the melody as evenly spaced MIDI pitches, null where nothing is sung."""
    import numpy as np

    steps = np.arange(0.0, melody.duration, _MELODY_STEP_SECONDS)
    after = np.clip(np.searchsorted(melody.times, steps), 1, len(melody.times) - 1)
    nearer_before = steps - melody.times[after - 1] < melody.times[after] - steps
    frames = np.where(nearer_before, after - 1, after)
    payload = {
        "format": "karaoke-melody",
        "version": _MELODY_VERSION,
        "step": _MELODY_STEP_SECONDS,
        "midi": [round(float(melody.midi[f]), 1) if melody.voiced[f] else None for f in frames],
    }
    dst.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return dst


def synthesize_guide_melody(
    vocals_path: Path,
    dst_wav: Path,
    progress_cb: Callable[[str, float | None], None] | None = None,
    melody: Melody | None = None,
) -> Path:
    """Play the sung melody on a warm flute/piano-like synth and write it as a WAV."""
    try:
        import librosa
        import numpy as np
        import soundfile as sf
        from scipy.ndimage import gaussian_filter1d
    except ImportError as exc:
        raise RuntimeError(
            "Synth guide melody requires librosa, numpy, scipy, and soundfile."
        ) from exc

    if progress_cb:
        progress_cb("synthesizing_melody", None)
    if melody is None:
        melody = track_melody(vocals_path)

    # Smooth the loudness so notes start and end gently, without clicks.
    env = np.where(melody.voiced, np.sqrt(melody.level), 0.0)
    env = gaussian_filter1d(env.astype(np.float64), sigma=2.2)

    out_sr = 44100
    n_out = max(1, int(round(melody.duration * out_sr)))
    sample_times = np.linspace(0.0, melody.duration, n_out, endpoint=False)
    hz_samples = np.interp(sample_times, melody.times, librosa.midi_to_hz(melody.midi))
    env_samples = np.interp(sample_times, melody.times, env)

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


def _decode_mono(path: Path, sample_rate: int, filters: str = ""):
    import numpy as np

    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path)]
    if filters:
        args += ["-af", filters]
    args += ["-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"]
    proc = subprocess.run(args, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _median_level_diff_db(guide, backing, frame: int) -> float | None:
    """Median guide-minus-backing level in dB over the frames where the guide is sounding."""
    import numpy as np

    n = min(len(guide), len(backing)) // frame
    if n == 0:
        return None

    def level(x):
        power = np.mean(x[: n * frame].reshape(n, frame).astype(np.float64) ** 2, axis=1)
        return 10.0 * np.log10(power + 1e-12)

    guide_db, backing_db = level(guide), level(backing)
    # Skip pauses in the guide and silent backing: neither says how loud the guide should be.
    active = (guide_db > max(guide_db.max() - 30.0, -80.0)) & (backing_db > -60.0)
    return float(np.median((guide_db - backing_db)[active])) if active.any() else None


def _guide_gain(guide_path: Path, backing_stems: list[Path], mix: GuideMix) -> float:
    """Gain that puts the guide at ``mix.target_db`` relative to this song's backing track."""
    sample_rate = 16000
    try:
        guide = _decode_mono(guide_path, sample_rate, mix.filters)
        stems = [_decode_mono(p, sample_rate) for p in backing_stems]
        shortest = min(len(s) for s in stems)
        backing = sum(s[:shortest] for s in stems)
        diff = _median_level_diff_db(guide, backing, frame=sample_rate // 20)
    except (ImportError, OSError, subprocess.CalledProcessError) as exc:
        logger.warning("Could not measure guide level, using a fixed gain: %s", exc)
        return mix.fallback_gain
    if diff is None:
        return mix.fallback_gain
    return min(mix.max_gain, max(0.05, 10.0 ** ((mix.target_db - diff) / 20.0)))


def ensure_karaoke_mp3(
    instrumental: Path | None,
    backing_stems: list[Path],
    dst_mp3: Path,
    vocals: Path | None = None,
    guide_vocal: float = 0.0,
    backing_style: str | None = None,
    bitrate: str = "192k",
    progress_cb: Callable[[str, float | None], None] | None = None,
    melody: Melody | None = None,
) -> Path:
    """Create the ``<Title>.mp3`` backing track required by Karaoke Stage.

    Supported ``backing_style`` values:
    - ``"dulled"``: full backing track + lead vocals softened with warm low-pass EQ
    - ``"synth_melody"``: full backing track + synthesized guide melody instrument from vocals
    - ``"sing_along"``: the original song, rebuilt by adding the stems back together
    - ``"pure"``: pure instrumental (no lead vocal)
    - ``"vocal_slider"``: same audio as ``pure``; the pack carries the vocals separately
    - ``"guide_soft"``: subtle raw guide vocal
    - ``"guide_medium"``: clear raw guide vocal

    Guides are levelled against each song's own backing (see ``GUIDE_MIXES``). A numeric
    ``guide_vocal`` is an explicit choice and is applied as a plain gain.
    """
    dst_mp3.parent.mkdir(parents=True, exist_ok=True)
    guide = max(0.0, min(0.5, float(guide_vocal or 0.0)))

    # Resolve style while keeping legacy numeric `guide_vocal` backward-compatible.
    style = backing_style
    if not style:
        style = "guide_custom" if guide > 0.0 else "pure"
    elif style == "pure" and guide > 0.0:
        style = "guide_custom"
    elif style == "vocal_slider":
        style = "pure"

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
        if has_vocals and style != "pure":
            guide_path = vocals
            filters = ""
            if style == "sing_along":
                gain = 1.0
            elif style in GUIDE_MIXES:
                mix = GUIDE_MIXES[style]
                filters = mix.filters
                if style == "synth_melody":
                    temp_melody = dst_mp3.with_suffix(".melody.wav")
                    guide_path = synthesize_guide_melody(
                        vocals, temp_melody, progress_cb=progress_cb, melody=melody
                    )
                if style == "dulled" and guide > 0.0:
                    gain = guide
                else:
                    gain = _guide_gain(guide_path, base_stems, mix)
            else:
                gain = guide
            if gain > 0.0:
                inputs.extend(["-i", str(guide_path)])
                chain = ",".join(part for part in (filters, f"volume={gain:.3f}") if part)
                filter_parts.append(f"[{len(base_stems)}:a]{chain}[guide]")
                mix_labels.append("[guide]")
        elif style == "sing_along":
            raise ValueError("Sing-along needs the Vocals stem, which this job does not have")

        if len(mix_labels) == 1:
            _run_ffmpeg(["-i", str(base_stems[0]), "-c:a", "libmp3lame", "-b:a", bitrate, str(dst_mp3)])
            return dst_mp3

        amix = f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=longest:normalize=0"
        if backing_style != "vocal_slider":
            # The limiter delays audio by 5 ms, which would put it out of step with the vocals file.
            amix += ",alimiter=limit=0.98"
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


def _aligner_size(whisper_model: str) -> str:
    """Model used to time lyrics that are already known.

    The larger models hear words better but place them worse: on slow songs with long gaps
    they lose their place completely, where "small" stays within a fraction of a second.
    """
    return "small" if whisper_model in ("medium", "large-v3") else whisper_model


def _load_stable_aligner(whisper_model: str, model_dir: Path):
    global _cached_aligner_key, _cached_aligner_model
    import stable_whisper

    whisper_model = _aligner_size(whisper_model)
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


def _alignable_lyrics(text: str) -> str:
    """Drop blank lines and ``[Chorus]``-style labels, which are not sung."""
    lines = (line.strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line and not _SECTION_LABEL_RE.match(line))


def _segments_from_alignment(aligned: object) -> list[TimedSegment]:
    segments: list[TimedSegment] = []
    for seg in getattr(aligned, "segments", None) or []:
        words = [
            TimedWord(
                start=float(w.start),
                end=float(w.end) if getattr(w, "end", None) is not None else None,
                text=str(w.word),
            )
            for w in (getattr(seg, "words", None) or [])
            if str(getattr(w, "word", "")).strip()
        ]
        segments.append(
            TimedSegment(
                start=float(seg.start),
                end=float(seg.end),
                text=str(seg.text or "").strip(),
                words=words or None,
            )
        )
    return segments


def parse_lrc_lines(lrc_text: str) -> list[tuple[float, str]]:
    """Return ``(seconds, text)`` per line in time order. Timed blank lines are kept."""
    offset_match = _LRC_OFFSET_RE.search(lrc_text)
    # By convention a positive offset shows the lyrics earlier.
    offset = int(offset_match.group(1)) / 1000.0 if offset_match else 0.0
    entries: list[tuple[float, str]] = []
    for raw in lrc_text.splitlines():
        stamps = list(_LRC_TIMESTAMP_RE.finditer(raw))
        if not stamps:
            continue
        text = _LRC_WORD_TIMESTAMP_RE.sub("", raw[stamps[-1].end() :]).strip()
        for stamp in stamps:
            minutes, seconds = stamp.group(0)[1:-1].split(":")
            entries.append((max(0.0, int(minutes) * 60 + float(seconds) - offset), text))
    return sorted(entries, key=lambda e: e[0])


def _words_per_line(lines: list[str], words: list[TimedWord]) -> list[list[TimedWord]]:
    """Give each line its own words with the times the aligner found for them.

    The aligner sometimes repeats or drops a word, so the two texts are matched
    approximately. A line is left empty when less than half of it was found.
    """
    line_tokens = [line.split() for line in lines]
    wanted = "".join(token for tokens in line_tokens for token in tokens)
    char_word: list[int] = []  # which aligned word each heard character belongs to
    heard = ""
    for index, word in enumerate(words):
        text = re.sub(r"\s+", "", word.text)
        heard += text
        char_word += [index] * len(text)
    found: dict[int, int] = {}
    matcher = difflib.SequenceMatcher(None, wanted.lower(), heard.lower(), autojunk=False)
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            found[block.a + k] = char_word[block.b + k]

    result: list[list[TimedWord]] = []
    pos = 0
    for tokens in line_tokens:
        length = sum(len(t) for t in tokens)
        hits = sorted({found[c] for c in range(pos, pos + length) if c in found})
        if len(tokens) == 1 and "".join(words[h].text.strip() for h in hits) == tokens[0]:
            # Languages written without spaces: use the aligner's own word breaks.
            result.append([words[h] for h in hits])
            pos += length
            continue
        timed: list[TimedWord | None] = []
        for token in tokens:
            chars = [found[c] for c in range(pos, pos + len(token)) if c in found]
            pos += len(token)
            if len(chars) * 2 >= len(token):
                match = words[chars[0]]
                timed.append(TimedWord(match.start, token, words[chars[-1]].end))
            else:
                timed.append(None)
        known = [w for w in timed if w is not None]
        if len(known) * 2 < len(tokens) or not known:
            result.append([])
            continue
        previous = known[0]
        for k, word in enumerate(timed):
            if word is None:  # Shares its neighbour's time.
                timed[k] = TimedWord(previous.start, tokens[k], previous.end)
            else:
                previous = word
        result.append([w for w in timed if w is not None])
    return result


def _spread_words(text: str, start: float, end: float) -> list[TimedWord]:
    """Estimate word times from word length, for lines the aligner could not place."""
    tokens = text.split()
    span = min(max(end - start, 0.1), 0.45 * len(tokens))
    total = sum(len(t) + 1 for t in tokens)
    words, at = [], start
    for token in tokens:
        length = span * (len(token) + 1) / total
        words.append(TimedWord(start=at, end=at + length, text=token))
        at += length
    return words


def _words_fit(words: list[TimedWord], start: float, end: float) -> bool:
    if not words or abs(words[0].start - start) > 2.5 or words[-1].start > end + 0.5:
        return False
    # Words piled onto one moment mean the aligner ran out of audio to match.
    piled = sum(b.start - a.start < 0.03 for a, b in zip(words, words[1:], strict=False))
    return piled < 2


def add_word_timings(
    lrc_text: str,
    vocals_path: Path,
    model_dir: Path,
    title: str | None = None,
    artist: str | None = None,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    language: str | None = None,
    progress_cb: Callable[[str, float | None], None] | None = None,
) -> str | None:
    """Add word timings to a line-timed LRC while keeping its lines and line times.

    The lyrics are aligned to the vocals and compared with the LRC. If the LRC is
    consistently early or late (a different intro), every line is shifted. Returns None
    when the two disagree too much, meaning the LRC was timed to another recording.
    """
    entries = parse_lrc_lines(lrc_text)
    sung = [i for i, (_, text) in enumerate(entries) if text and not _SECTION_LABEL_RE.match(text)]
    if not sung:
        return None
    if progress_cb:
        progress_cb("aligning", None)

    model = _load_stable_aligner(whisper_model, model_dir)
    lang = (language or "").strip().lower() or "en"
    texts = [entries[i][1] for i in sung]
    aligned = model.align(str(vocals_path), "\n".join(texts), language=lang, original_split=True)
    flat = [w for seg in _segments_from_alignment(aligned) for w in (seg.words or [])]
    per_line = _words_per_line(texts, flat)

    diffs = [words[0].start - entries[i][0] for i, words in zip(sung, per_line, strict=True) if words]
    shift = statistics.median(diffs) if diffs else 0.0
    agreeing = sum(abs(d - shift) <= _LINE_AGREEMENT_SECONDS for d in diffs)
    logger.info("LRC timing check: %d/%d lines agree, shift %+.1fs", agreeing, len(sung), shift)
    if agreeing < len(sung) * _MIN_LINE_AGREEMENT:
        return None
    if abs(shift) < _LINE_AGREEMENT_SECONDS:
        shift = 0.0  # Within the aligner's own error: trust the LRC.

    audio = None
    segments: list[TimedSegment] = []
    for i, words in zip(sung, per_line, strict=True):
        start = max(0.0, entries[i][0] + shift)
        text = entries[i][1]
        has_next = i + 1 < len(entries)
        next_is_blank = has_next and not entries[i + 1][1]
        end = max(entries[i + 1][0] + shift, start + 0.1) if has_next else start + 8.0

        if not _words_fit(words, start, end):
            # The whole-song pass lost its place here, so align just this line's audio.
            rate = 16000
            if audio is None:
                audio = _decode_mono(vocals_path, rate)
            lead_in = max(0.0, start - 0.3)
            clip = audio[int(lead_in * rate) : int(min(end, start + 15.0) * rate)]
            words = []
            if len(clip) >= rate // 2:
                local = model.align(clip, text, language=lang, original_split=True)
                heard = [
                    TimedWord(w.start + lead_in, w.text, None if w.end is None else w.end + lead_in)
                    for seg in _segments_from_alignment(local)
                    for w in (seg.words or [])
                ]
                words = _words_per_line([text], heard)[0]
            if not _words_fit(words, start, end):
                words = _spread_words(text, start, end)

        # The LRC decides when the line starts, unless several words were already sung by
        # then. (One early word is usually the aligner stretching it over a pause.)
        if len(words) > 1 and words[1].start < start:
            earliest = segments[-1].words[-1].start + 0.05 if segments else 0.0
            start = min(start, max(earliest, words[0].start))
        at, timed = start, []
        for word in words:
            at = min(max(at, word.start), end)
            timed.append(TimedWord(start=at, end=word.end, text=word.text))
        timed[0].start = start
        if next_is_blank:
            line_end = max(start, end - 0.5)  # build_enhanced_lrc blanks 0.5s after the line ends
        else:
            line_end = min(end, max(timed[-1].end or timed[-1].start, timed[-1].start))
        segments.append(TimedSegment(start=start, end=line_end, text=text, words=timed))

    return build_enhanced_lrc(segments, title=title, artist=artist, split_lines=False)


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
    lyrics = _alignable_lyrics(plain_lyrics)
    if not lyrics:
        raise ValueError("The lyrics contain no words to align.")
    aligned = model.align(str(vocals_path), lyrics, language=lang, original_split=True)

    segments = _segments_from_alignment(aligned)
    # Keep the line breaks the lyrics came with; only split text pasted as one block.
    lrc = build_enhanced_lrc(segments, title=title, artist=artist, split_lines="\n" not in lyrics)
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


def write_karaoke_zip(
    mp3_path: Path, lrc_path: Path, zip_path: Path, extras: list[Path] | None = None
) -> Path:
    """Bundle ``<Title>.mp3``, ``<Title>.lrc`` and any extra files into a Karaoke Stage ZIP."""
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in (mp3_path, lrc_path, *(extras or [])):
            stored = path.suffix.lower() == ".mp3"  # already compressed
            zf.write(path, path.name, zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
    tmp_zip.replace(zip_path)
    return zip_path


def _rebuild_zip(output_dir: Path, meta: dict) -> None:
    extras = [output_dir / meta[key] for key in ("vocals", "melody", "chords") if meta.get(key)]
    write_karaoke_zip(
        output_dir / meta["mp3"],
        output_dir / meta["lrc"],
        output_dir / meta["zip"],
        [p for p in extras if p.is_file()],
    )


def add_chords_to_pack(output_dir: Path, karaoke_meta: dict) -> dict:
    """Put the job's chords in its pack as ``<Title>.chords.json`` and rebuild the ZIP."""
    updated = dict(karaoke_meta)
    updated["chords"] = f"{karaoke_meta['title']}.chords.json"
    shutil.copy2(output_dir / CHORDS_FILE, output_dir / updated["chords"])
    _rebuild_zip(output_dir, updated)
    return updated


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
    lyrics_lookup: bool = False,
    word_timings: bool = True,
    progress_cb: Callable[[str, float | None], None] | None = None,
) -> dict:
    """Create ``<Title>.mp3``, ``<Title>.lrc``, and ``<Title>.zip`` in ``output_dir``.

    The pack also holds ``<Title>.melody.json`` for scoring and, for the ``vocal_slider``
    style, ``<Title>.vocals.mp3``. Chords are included if the job has a play-along sheet.
    KARAOKE_PACK.md describes the files.

    Lyrics strategy:
    1. With no ``lyrics_text`` and ``lyrics_lookup`` on -> look the song up on LRCLIB.
    2. Timed ``[mm:ss.xx]`` lyrics -> keep the line times and, if ``stable-ts`` is installed
       and ``word_timings`` is on, add word timings from the Vocals stem.
    3. Plain lyrics and ``stable-ts`` installed -> forced-align them onto the Vocals stem.
    4. Otherwise -> transcribe the Vocals stem with singing-tuned ``faster-whisper``
       (using any lyrics as an ``initial_prompt`` hint).
    """
    clean_title = sanitize_song_title(title)
    clean_artist = artist.strip() if artist and artist.strip() else None
    guide = max(0.0, min(0.5, float(guide_vocal or 0.0)))
    resolved_style = backing_style or ("guide_custom" if guide > 0.0 else "pure")

    vocals, instrumental, backing = classify_stems(stem_paths)
    mp3_path = output_dir / f"{clean_title}.mp3"
    lrc_path = output_dir / f"{clean_title}.lrc"
    zip_path = output_dir / f"{clean_title}.zip"
    melody_path = output_dir / f"{clean_title}.melody.json"
    vocals_path = output_dir / f"{clean_title}.vocals.mp3"
    if resolved_style == "vocal_slider" and vocals is None:
        raise ValueError("The vocal slider needs the Vocals stem, which this job does not have")

    melody: Melody | None = None
    earlier_melody = next(iter(sorted(output_dir.glob("*.melody.json"))), None)
    has_melody = False
    if vocals is not None and earlier_melody is not None and resolved_style != "synth_melody":
        # Tracking is slow and a job's vocals never change, so a re-prep reuses the result.
        if earlier_melody != melody_path:
            shutil.copy2(earlier_melody, melody_path)
        has_melody = True
    elif vocals is not None:
        if progress_cb:
            progress_cb("tracking_melody", None)
        try:
            melody = track_melody(vocals)
            write_melody_json(melody, melody_path)
            has_melody = True
        except Exception as exc:
            if resolved_style == "synth_melody":
                raise
            logger.warning("No melody for scoring in this pack: %s", exc)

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
        melody=melody,
    )
    has_vocals_track = resolved_style == "vocal_slider"
    if has_vocals_track:
        # Encoded the same way as the backing track, so the two stay in step.
        ensure_karaoke_mp3(vocals, [], vocals_path, backing_style="pure")

    can_align = vocals is not None and check_aligner() is not None
    matches: list[LyricsMatch] = []
    if lyrics_lookup and not (lyrics_text and lyrics_text.strip()):
        if progress_cb:
            progress_cb("finding_lyrics", None)
        try:
            matches = find_lyrics(clean_title, clean_artist, _media_duration(mp3_path), can_verify=can_align)
        except (OSError, ValueError) as exc:
            logger.warning("LRCLIB lookup failed, transcribing instead: %s", exc)

    match: LyricsMatch | None = None
    lrc_content: str | None = None
    lrc_source = ""
    common = {
        "vocals_path": vocals,
        "model_dir": model_dir,
        "title": clean_title,
        "artist": clean_artist,
        "whisper_model": whisper_model,
        "language": language,
        "progress_cb": progress_cb,
    }

    def with_words(text: str) -> str | None:
        """Word-timed LRC, the line-timed LRC if words cannot be added, or None if it doesn't fit."""
        if word_timings and can_align and not _LRC_WORD_TIMESTAMP_RE.search(text):
            try:
                return add_word_timings(text, **common)
            except Exception as exc:
                logger.warning("Could not add word timings, keeping line timings: %s", exc)
        return normalize_user_lrc(text, title=clean_title, artist=clean_artist)

    def source(origin: str, lrc: str) -> str:
        return f"{origin}+words" if _LRC_WORD_TIMESTAMP_RE.search(lrc) else origin

    if lyrics_text and has_timed_lrc_lines(lyrics_text):
        # The user chose these lyrics, so keep them even if the timings look off.
        lrc_content = with_words(lyrics_text) or normalize_user_lrc(
            lyrics_text, title=clean_title, artist=clean_artist
        )
        lrc_source = source("provided", lrc_content)
    for candidate in matches:
        if candidate.synced:
            lrc_content = with_words(candidate.text)
            if lrc_content is not None:
                match = candidate
                lrc_source = source("lrclib", lrc_content)
                break
        elif can_align:
            # Right song, but no timings that fit this recording: time the words ourselves.
            match = candidate
            lyrics_text = candidate.text
            break

    if lrc_content is None and lyrics_text and lyrics_text.strip() and check_aligner() is not None:
        if vocals is None:
            raise RuntimeError("Could not locate a Vocals stem for forced alignment.")
        lrc_content = align_lyrics_to_vocals(plain_lyrics=lyrics_text, **common)
        lrc_source = f"{'lrclib+' if match is not None else ''}aligned:{_aligner_size(whisper_model)}"
    elif lrc_content is None:
        if vocals is None:
            raise RuntimeError(
                "Could not locate a Vocals stem for transcription. "
                "Provide timed .lrc lyrics or use a vocal separation model."
            )
        lrc_content = transcribe_vocals_to_lrc(lyrics_hint=lyrics_text, **common)
        lrc_source = f"whisper:{whisper_model}"

    if progress_cb:
        progress_cb("packaging", 99.0)
    lrc_path.write_text(lrc_content, encoding="utf-8")
    meta = {
        "title": clean_title,
        "artist": clean_artist,
        "mp3": mp3_path.name,
        "lrc": lrc_path.name,
        "zip": zip_path.name,
        "vocals": vocals_path.name if has_vocals_track else None,
        "melody": melody_path.name if has_melody else None,
        "chords": None,
        "lrc_source": lrc_source,
        "lyrics_match": match.label if match is not None else None,
        "guide_vocal": guide,
        "backing_style": resolved_style,
    }
    if (output_dir / CHORDS_FILE).is_file():
        return add_chords_to_pack(output_dir, meta)
    _rebuild_zip(output_dir, meta)
    return meta


def update_karaoke_lrc(output_dir: Path, karaoke_meta: dict, new_lrc_text: str) -> dict:
    """Validate updated LRC text, overwrite ``<Title>.lrc``, and rebuild ``<Title>.zip``."""
    mp3_path = output_dir / karaoke_meta["mp3"]
    lrc_path = output_dir / karaoke_meta["lrc"]
    if not mp3_path.is_file():
        raise FileNotFoundError(f"Karaoke MP3 not found: {mp3_path.name}")

    normalized = normalize_user_lrc(
        new_lrc_text,
        title=karaoke_meta.get("title"),
        artist=karaoke_meta.get("artist"),
    )
    lrc_path.write_text(normalized, encoding="utf-8")
    _rebuild_zip(output_dir, karaoke_meta)

    updated = dict(karaoke_meta)
    updated["lrc_source"] = "edited"
    return updated
