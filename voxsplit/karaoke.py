"""Karaoke Stage preparation pipeline (.mp3 backing track + Enhanced .lrc + .zip).

Produces matched ``<Title>.mp3`` + ``<Title>.lrc`` pairs ready for direct import
into Karaoke Stage (single upload or Add Song -> Select Folder).

All heavy speech-recognition dependencies (``faster-whisper``) are imported
lazily so base installs and CI remain lightweight.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import shutil
import subprocess
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

WHISPER_MODELS = ("tiny", "base", "small", "medium", "large-v3")
DEFAULT_WHISPER_MODEL = "small"
DEFAULT_KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"

_LRC_TIMESTAMP_RE = re.compile(r"\[\d{1,2}:\d{2}(?:\.\d{1,3})?\]")
_AUDIO_EXT_RE = re.compile(r"\.(?:wav|mp3|flac|ogg|opus|m4a|aac|wma|webm|mp4|mkv|mov)$", re.IGNORECASE)
_BREAK_THRESHOLD_SECONDS = 4.0

# Single-slot Whisper model cache (safe under JobStore's single-worker executor).
_cached_whisper_key: tuple[str, str, str] | None = None
_cached_whisper_model: object | None = None


@dataclass
class TimedWord:
    start: float
    text: str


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


def is_known_whisper_model(name: str) -> bool:
    return name in WHISPER_MODELS


def sanitize_song_title(raw: str) -> str:
    """Turn a filename or user-supplied title into a clean Karaoke Stage base name."""
    base = Path(raw.replace("\\", "/")).name
    name = _AUDIO_EXT_RE.sub("", base)
    cleaned = re.sub(r"[\x00-\x1f<>:\"/\\|?*]+", " ", name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned or "Karaoke Track"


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


def build_enhanced_lrc(
    segments: list[TimedSegment],
    title: str | None = None,
    artist: str | None = None,
    break_threshold: float = _BREAK_THRESHOLD_SECONDS,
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

    prev_end: float | None = None
    for seg in segments:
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


def _stem_tag(path: Path) -> str:
    """Extract normalized stem tag from an audio-separator filename."""
    m = re.search(r"_\(([^)]+)\)(?:_|\.)", path.name)
    if m:
        return m.group(1).strip().lower()
    m = re.search(r"_([a-z0-9_]+)\.[^.]+$", path.name, re.IGNORECASE)
    return m.group(1).strip().lower() if m else path.stem.lower()


def classify_stems(stem_paths: list[Path]) -> tuple[Path | None, Path | None, list[Path]]:
    """Return ``(vocals, instrumental, backing_stems)`` from separation outputs.

    For 2-stem models ``instrumental`` is the single accompaniment file.
    For 4-stem models (e.g. Demucs) ``instrumental`` is None and ``backing_stems``
    contains drums/bass/other so they can be mixed into an instrumental MP3.
    """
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

    # Fallback for 2-stem models with unusual labels (e.g. Noise / No Noise)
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


def ensure_karaoke_mp3(
    instrumental: Path | None,
    backing_stems: list[Path],
    dst_mp3: Path,
    bitrate: str = "192k",
) -> Path:
    """Create the ``<Title>.mp3`` backing track required by Karaoke Stage."""
    dst_mp3.parent.mkdir(parents=True, exist_ok=True)

    if instrumental is not None:
        if instrumental.suffix.lower() == ".mp3":
            if instrumental.resolve() != dst_mp3.resolve():
                shutil.copy2(instrumental, dst_mp3)
            return dst_mp3
        _run_ffmpeg(["-i", str(instrumental), "-c:a", "libmp3lame", "-b:a", bitrate, str(dst_mp3)])
        return dst_mp3

    if not backing_stems:
        raise ValueError("No instrumental or backing stems available to create karaoke MP3")

    if len(backing_stems) == 1:
        return ensure_karaoke_mp3(backing_stems[0], [], dst_mp3, bitrate=bitrate)

    # Mix multiple non-vocal stems (e.g. Demucs drums + bass + other) into a single MP3.
    inputs: list[str] = []
    for stem in backing_stems:
        inputs.extend(["-i", str(stem)])
    filter_complex = f"amix=inputs={len(backing_stems)}:duration=longest:normalize=0"
    _run_ffmpeg(
        [*inputs, "-filter_complex", filter_complex, "-c:a", "libmp3lame", "-b:a", bitrate, str(dst_mp3)]
    )
    return dst_mp3


def _clear_whisper_cache() -> None:
    global _cached_whisper_key, _cached_whisper_model
    _cached_whisper_key = None
    _cached_whisper_model = None


def _load_whisper_model(whisper_model: str, model_dir: Path):
    global _cached_whisper_key, _cached_whisper_model
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Auto-generating .lrc lyrics requires faster-whisper. "
            "Install it with: pip install 'voxsplit[karaoke]' "
            "(or paste an existing timed .lrc file)."
        ) from exc

    device = "cpu"
    compute_type = "int8"
    try:
        import torch

        if torch.cuda.is_available():
            device = "cuda"
            compute_type = "float16"
    except Exception:
        pass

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
    """Transcribe an isolated vocals stem into word-timed Enhanced LRC."""
    if not is_known_whisper_model(whisper_model):
        raise ValueError(f"Unknown Whisper model: {whisper_model}")

    if progress_cb:
        progress_cb("transcribing", None)

    model = _load_whisper_model(whisper_model, model_dir)
    kwargs: dict = {
        "word_timestamps": True,
        "vad_filter": True,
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
                TimedWord(start=float(w.start), text=str(w.word))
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

    lrc = build_enhanced_lrc(segments, title=title, artist=artist)
    if not has_timed_lrc_lines(lrc):
        raise RuntimeError(
            "No sung lyrics were detected in the vocals stem. "
            "Try a different model or paste an existing .lrc file."
        )
    return lrc


def write_karaoke_zip(mp3_path: Path, lrc_path: Path, zip_path: Path) -> Path:
    """Bundle ``<Title>.mp3`` and ``<Title>.lrc`` into a Karaoke Stage ZIP."""
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # MP3 is already compressed — store directly for speed.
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
    progress_cb: Callable[[str, float | None], None] | None = None,
) -> dict:
    """Create ``<Title>.mp3``, ``<Title>.lrc``, and ``<Title>.zip`` in ``output_dir``.

    If ``lyrics_text`` already contains timed LRC lines, it is validated and paired
    directly without needing Whisper. Otherwise, ``lyrics_text`` (if any) is used
    as a prompt hint for local ``faster-whisper`` transcription of the Vocals stem.
    """
    clean_title = sanitize_song_title(title)
    clean_artist = artist.strip() if artist and artist.strip() else None

    vocals, instrumental, backing = classify_stems(stem_paths)
    mp3_path = output_dir / f"{clean_title}.mp3"
    lrc_path = output_dir / f"{clean_title}.lrc"
    zip_path = output_dir / f"{clean_title}.zip"

    if progress_cb:
        progress_cb("packaging", None)
    ensure_karaoke_mp3(instrumental, backing, mp3_path)

    if lyrics_text and has_timed_lrc_lines(lyrics_text):
        lrc_content = normalize_user_lrc(lyrics_text, title=clean_title, artist=clean_artist)
        lrc_source = "provided"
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
