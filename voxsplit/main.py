import argparse
import asyncio
import hmac
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import uuid
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from voxsplit import engine, karaoke, playalong
from voxsplit.jobs import Job, JobStore

logger = logging.getLogger(__name__)


def _app_version() -> str:
    try:
        return pkg_version("voxsplit")
    except PackageNotFoundError:
        return "0.2.0"


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("VOXSPLIT_DATA_DIR", Path.cwd() / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "output"
MODEL_DIR = DATA_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"

ALLOWED_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".opus",
    ".m4a",
    ".aac",
    ".wma",
    ".webm",
    ".mp4",
    ".mkv",
    ".mov",
}
MAX_UPLOAD_BYTES = int(os.environ.get("VOXSPLIT_MAX_UPLOAD_MB", "500")) * 1024 * 1024

store = JobStore(output_dir=OUTPUT_DIR, model_dir=MODEL_DIR)


class KaraokePrepRequest(BaseModel):
    title: str | None = None
    artist: str | None = None
    lyrics: str | None = None
    whisper_model: str = karaoke.DEFAULT_WHISPER_MODEL
    language: str | None = None
    guide_vocal: float = 0.0
    backing_style: str | None = None
    reuse_lrc: bool = False
    lyrics_lookup: bool = True


class LrcUpdateRequest(BaseModel):
    lrc: str


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not engine.check_ffmpeg():
        logger.warning("ffmpeg not found on PATH — non-WAV input/output formats may fail")
    yield
    store.shutdown()


app = FastAPI(
    title="VoxSplit",
    description="Local-first AI stem separation",
    version=_app_version(),
    lifespan=lifespan,
)


def _verify_request_security(request: Request) -> None:
    """Block cross-site browser requests on mutations and enforce optional API token."""
    token = os.environ.get("VOXSPLIT_API_TOKEN", "").strip()
    if token:
        auth = request.headers.get("authorization", "")
        bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        provided = bearer or request.headers.get("x-api-key", "").strip()
        if not provided or not hmac.compare_digest(provided, token):
            raise HTTPException(status_code=401, detail="Invalid or missing API token")

    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        sec_fetch_site = request.headers.get("sec-fetch-site", "").lower()
        if sec_fetch_site == "cross-site":
            raise HTTPException(status_code=403, detail="Cross-site requests are not allowed")
        origin = request.headers.get("origin")
        host = request.headers.get("host")
        if origin and host:
            origin_netloc = urlparse(origin).netloc.lower()
            if origin_netloc and origin_netloc != host.lower():
                raise HTTPException(status_code=403, detail="Cross-origin requests are not allowed")


def _sanitize_filename(name: str) -> str:
    """Keep only a safe basename from a client-supplied filename."""
    base = Path(name.replace("\\", "/")).name
    cleaned = re.sub(r"[\x00-\x1f<>:\"/\\|?*]+", "_", base).strip(" .")
    return cleaned or "upload"


def _friendly_download_name(job_id: str, original_filename: str, stored_name: str) -> str:
    """Replace leading internal job_id prefix with original song stem for downloads."""
    orig_stem = Path(_sanitize_filename(original_filename)).stem or "track"
    prefix = f"{job_id}_"
    if stored_name.startswith(prefix):
        return f"{orig_stem}_{stored_name[len(prefix):]}"
    return stored_name


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": app.version,
        "accelerator": engine.detect_accelerator(),
        "ffmpeg": engine.check_ffmpeg(),
        "formats": list(engine.OUTPUT_FORMATS),
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "karaoke_transcriber": karaoke.check_transcriber(),
        "karaoke_aligner": karaoke.check_aligner(),
        "chord_detector": playalong.check_chord_detector(),
        "default_karaoke_model": karaoke.DEFAULT_KARAOKE_MODEL,
        "backing_styles": list(karaoke.BACKING_STYLES),
        "whisper_models": list(karaoke.WHISPER_MODELS),
    }


@app.get("/api/karaoke/lrclib", dependencies=[Depends(_verify_request_security)])
async def search_lrclib_endpoint(
    q: str | None = None,
    track: str | None = None,
    artist: str | None = None,
) -> list[dict]:
    if not (q and q.strip()) and not (track and track.strip()):
        raise HTTPException(status_code=400, detail="Provide a search query (q) or track name")
    try:
        return await asyncio.to_thread(
            karaoke.search_lrclib, query=q, track_name=track, artist_name=artist
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LRCLIB lookup failed: {exc}") from exc


@app.get("/api/models", dependencies=[Depends(_verify_request_security)])
def models() -> list[dict]:
    return engine.list_models()


@app.get("/api/formats", dependencies=[Depends(_verify_request_security)])
def formats() -> list[str]:
    return list(engine.OUTPUT_FORMATS)


@app.get("/api/jobs", dependencies=[Depends(_verify_request_security)])
def list_jobs() -> list[dict]:
    return [job.to_dict() for job in store.list()]


@app.post("/api/jobs", dependencies=[Depends(_verify_request_security)])
async def create_job(
    file: UploadFile = File(...),
    model: str = Form(engine.DEFAULT_MODEL),
    output_format: str = Form(engine.DEFAULT_OUTPUT_FORMAT),
    karaoke_mode: bool = Form(False, alias="karaoke"),
    title: str | None = Form(None),
    artist: str | None = Form(None),
    lyrics: str | None = Form(None),
    whisper_model: str = Form(karaoke.DEFAULT_WHISPER_MODEL),
    language: str | None = Form(None),
    guide_vocal: float = Form(0.0),
    backing_style: str | None = Form(None),
    lyrics_lookup: bool = Form(True),
    play_along: bool = Form(False),
) -> dict:
    if not engine.is_known_model(model):
        raise HTTPException(status_code=400, detail=f"Unknown model: {model}")
    fmt = output_format.upper()
    if not engine.is_known_format(fmt):
        raise HTTPException(status_code=400, detail=f"Unsupported output format: {output_format}")
    if karaoke_mode and not karaoke.is_known_whisper_model(whisper_model):
        raise HTTPException(status_code=400, detail=f"Unknown Whisper model: {whisper_model}")
    if backing_style is not None and not karaoke.is_known_backing_style(backing_style):
        raise HTTPException(status_code=400, detail=f"Unknown backing style: {backing_style}")
    if not (0.0 <= guide_vocal <= 0.5):
        raise HTTPException(status_code=400, detail="guide_vocal must be between 0.0 and 0.5")
    safe_name = _sanitize_filename(file.filename or "upload")
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix or 'unknown'}")

    job_id = uuid.uuid4().hex[:12]
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    input_path = UPLOAD_DIR / f"{job_id}{suffix}"

    size = 0
    too_large = False
    try:
        with input_path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    too_large = True
                    break
                await asyncio.to_thread(out.write, chunk)
    except Exception:
        input_path.unlink(missing_ok=True)
        raise

    if too_large:
        input_path.unlink(missing_ok=True)
        limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        limit_label = f"{limit_mb}MB" if limit_mb >= 1 else f"{MAX_UPLOAD_BYTES} bytes"
        raise HTTPException(status_code=413, detail=f"File too large ({limit_label} limit)")
    if size == 0:
        input_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    karaoke_opts = None
    if karaoke_mode:
        karaoke_opts = {
            "title": title,
            "artist": artist,
            "lyrics": lyrics,
            "whisper_model": whisper_model,
            "language": language,
            "guide_vocal": guide_vocal,
            "backing_style": backing_style,
            "lyrics_lookup": lyrics_lookup,
        }

    job = store.create(
        filename=safe_name,
        model=model,
        output_format=fmt,
        job_id=job_id,
        karaoke_enabled=karaoke_mode,
    )
    store.submit(job, input_path, karaoke_opts=karaoke_opts, play_along=play_along)
    return job.to_dict()


@app.get("/api/jobs/{job_id}", dependencies=[Depends(_verify_request_security)])
def get_job(job_id: str) -> dict:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()


@app.delete("/api/jobs/{job_id}", dependencies=[Depends(_verify_request_security)])
def delete_job(job_id: str) -> dict:
    if not store.delete(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    return {"deleted": job_id}


@app.post("/api/jobs/{job_id}/karaoke", dependencies=[Depends(_verify_request_security)])
def prep_karaoke_for_job(job_id: str, body: KaraokePrepRequest) -> dict:
    if not karaoke.is_known_whisper_model(body.whisper_model):
        raise HTTPException(status_code=400, detail=f"Unknown Whisper model: {body.whisper_model}")
    if body.backing_style is not None and not karaoke.is_known_backing_style(body.backing_style):
        raise HTTPException(status_code=400, detail=f"Unknown backing style: {body.backing_style}")
    if not (0.0 <= body.guide_vocal <= 0.5):
        raise HTTPException(status_code=400, detail="guide_vocal must be between 0.0 and 0.5")
    try:
        job = store.submit_karaoke(
            job_id=job_id,
            title=body.title,
            artist=body.artist,
            lyrics_text=body.lyrics,
            whisper_model=body.whisper_model,
            language=body.language,
            guide_vocal=body.guide_vocal,
            backing_style=body.backing_style,
            reuse_lrc=body.reuse_lrc,
            lyrics_lookup=body.lyrics_lookup,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return job.to_dict()


@app.get("/api/jobs/{job_id}/karaoke/lrc", dependencies=[Depends(_verify_request_security)])
def get_karaoke_lrc(job_id: str) -> dict:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if not job.karaoke_files or not job.karaoke_files.get("lrc"):
        raise HTTPException(status_code=404, detail="No Karaoke Stage LRC for this job")
    lrc_name = str(job.karaoke_files["lrc"])
    job_dir = (OUTPUT_DIR / job_id).resolve()
    lrc_path = (job_dir / lrc_name).resolve()
    if not lrc_path.is_relative_to(job_dir) or not lrc_path.is_file():
        raise HTTPException(status_code=404, detail="LRC file not found")
    vocals, _, _ = karaoke.classify_stems([job_dir / name for name in job.files])
    return {
        "filename": lrc_name,
        "title": job.karaoke_files.get("title"),
        "artist": job.karaoke_files.get("artist"),
        "mp3_file": job.karaoke_files.get("mp3"),
        "vocals_file": vocals.name if vocals and vocals.is_file() else None,
        "lrc": lrc_path.read_text(encoding="utf-8"),
    }


@app.put("/api/jobs/{job_id}/karaoke/lrc", dependencies=[Depends(_verify_request_security)])
def update_karaoke_lrc(job_id: str, body: LrcUpdateRequest) -> dict:
    try:
        updated = store.update_karaoke_lrc(job_id, body.lrc)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"karaoke_files": updated}


@app.post("/api/jobs/{job_id}/play-along", dependencies=[Depends(_verify_request_security)])
def make_play_along(job_id: str) -> dict:
    try:
        return store.submit_play_along(job_id).to_dict()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _play_along_chords(job_id: str) -> tuple[Job, dict]:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    path = OUTPUT_DIR / job_id / (job.chords or "")
    if not job.chords or not path.is_file():
        raise HTTPException(status_code=404, detail="This job has no play-along sheet yet")
    return job, json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/jobs/{job_id}/play-along", dependencies=[Depends(_verify_request_security)])
def get_play_along(job_id: str) -> dict:
    """Everything the sheet page needs: the chords, plus the lyrics if there is a karaoke pack."""
    job, chords = _play_along_chords(job_id)
    pack = job.karaoke_files or {}
    lrc_path = OUTPUT_DIR / job_id / str(pack.get("lrc") or "")
    vocals, _, _ = karaoke.classify_stems([OUTPUT_DIR / job_id / name for name in job.files])
    return {
        **chords,
        "title": pack.get("title") or karaoke.clean_media_title(job.filename),
        "artist": pack.get("artist"),
        "lrc": lrc_path.read_text(encoding="utf-8") if lrc_path.is_file() else None,
        "has_vocals": vocals is not None,
    }


@app.get(
    "/api/jobs/{job_id}/play-along/audio/{part}",
    response_class=FileResponse,
    dependencies=[Depends(_verify_request_security)],
)
def play_along_audio(job_id: str, part: str, key: int = 0) -> FileResponse:
    """The song or its backing at standard tuning, ``key`` semitones up or down."""
    if part not in playalong.AUDIO_PARTS:
        raise HTTPException(status_code=404, detail="Unknown audio")
    if abs(key) > playalong.MAX_KEY_SHIFT:
        limit = playalong.MAX_KEY_SHIFT
        raise HTTPException(status_code=400, detail=f"key must be between -{limit} and {limit}")
    job, chords = _play_along_chords(job_id)
    job_dir = OUTPUT_DIR / job_id
    path = job_dir / "play-along" / f"{part}{key:+d}.mp3"
    if not path.is_file():
        cents = 100 * key - float(chords.get("tuning_cents") or 0)
        try:
            playalong.render_audio([job_dir / name for name in job.files], part, cents, path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return FileResponse(path, media_type="audio/mpeg")


@app.get(
    "/api/jobs/{job_id}/files/{name}",
    response_class=FileResponse,
    dependencies=[Depends(_verify_request_security)],
)
def job_file(job_id: str, name: str) -> FileResponse:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    job_dir = (OUTPUT_DIR / job_id).resolve()
    path = (job_dir / name).resolve()
    if not path.is_relative_to(job_dir):
        raise HTTPException(status_code=400, detail="Invalid path")
    if name not in job.allowed_filenames():
        raise HTTPException(status_code=404, detail="File not found")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    download_name = _friendly_download_name(job.id, job.filename, name)
    return FileResponse(path, filename=download_name)


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


def _run_karaoke_cli(args: argparse.Namespace) -> None:
    if not engine.is_known_model(args.model):
        sys.exit(f"Unknown separation model: {args.model}")
    if not karaoke.is_known_whisper_model(args.whisper_model):
        sys.exit(f"Unknown Whisper model: {args.whisper_model}")

    tracks = [Path(p) for p in args.files]
    missing = [str(p) for p in tracks if not p.is_file()]
    if missing:
        sys.exit(f"Input file(s) not found: {', '.join(missing)}")
    if len(tracks) > 1 and (args.title or args.lyrics_file):
        sys.exit("--title and --lyrics-file can only be used with a single input file")

    lyrics_text = None
    if args.lyrics_file:
        lpath = Path(args.lyrics_file)
        if not lpath.is_file():
            sys.exit(f"Lyrics file not found: {lpath}")
        lyrics_text = lpath.read_text(encoding="utf-8")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)

    for idx, track in enumerate(tracks, start=1):
        title = args.title or karaoke.clean_media_title(track.name)
        print(f"[{idx}/{len(tracks)}] Preparing '{title}' from {track.name}...")
        with tempfile.TemporaryDirectory(prefix="voxsplit-karaoke-") as tmp:
            tmp_dir = Path(tmp)
            stems_dir = tmp_dir / "stems"
            stems = engine.run_separation(
                input_path=track,
                output_dir=stems_dir,
                model=args.model,
                model_dir=model_dir,
                output_format="MP3",
            )
            bundle = karaoke.build_karaoke_bundle(
                output_dir=tmp_dir,
                stem_paths=stems,
                model_dir=model_dir,
                title=title,
                artist=args.artist,
                lyrics_text=lyrics_text,
                whisper_model=args.whisper_model,
                language=args.language,
                guide_vocal=args.guide_vocal,
                backing_style=args.backing_style,
                lyrics_lookup=not args.no_lrclib,
            )
            dst_mp3 = out_dir / bundle["mp3"]
            dst_lrc = out_dir / bundle["lrc"]
            shutil.copy2(tmp_dir / bundle["mp3"], dst_mp3)
            shutil.copy2(tmp_dir / bundle["lrc"], dst_lrc)
            for extra in (bundle["vocals"], bundle["melody"]):
                if extra:
                    shutil.copy2(tmp_dir / extra, out_dir / extra)
            if args.zip:
                shutil.copy2(tmp_dir / bundle["zip"], out_dir / bundle["zip"])
            if args.keep_stems:
                keep_dir = out_dir / f"{bundle['title']}_stems"
                keep_dir.mkdir(parents=True, exist_ok=True)
                for s in stems:
                    shutil.copy2(s, keep_dir / s.name)
        print(f"  -> {dst_mp3}")
        lyrics_from = bundle["lyrics_match"]
        print(f"  -> {dst_lrc} ({bundle['lrc_source']}{f': {lyrics_from}' if lyrics_from else ''})")

    print(f"Done! Import '{out_dir}' in Karaoke Stage via Add Song -> Select Folder.")


def main(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    parser = argparse.ArgumentParser(
        prog="voxsplit",
        description="Local-first AI stem separation server and Karaoke Stage prep CLI",
    )
    parser.add_argument("--version", action="version", version=f"voxsplit {_app_version()}")
    subparsers = parser.add_subparsers(dest="command")

    serve_p = subparsers.add_parser("serve", help="Run the VoxSplit web server (default)")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8399)

    kar_p = subparsers.add_parser(
        "karaoke",
        help="Batch-prepare matched <Title>.mp3 + <Title>.lrc pairs for Karaoke Stage",
    )
    kar_p.add_argument("files", nargs="+", help="Audio file(s) to separate and transcribe")
    kar_p.add_argument("--out-dir", default="./karaoke_out", help="Folder for <Title>.mp3 + <Title>.lrc")
    kar_p.add_argument("--model", default=karaoke.DEFAULT_KARAOKE_MODEL, help="Separation model ID")
    kar_p.add_argument(
        "--whisper-model",
        default=karaoke.DEFAULT_WHISPER_MODEL,
        choices=karaoke.WHISPER_MODELS,
        help="faster-whisper model size for word-timed .lrc generation",
    )
    kar_p.add_argument("--language", default=None, help="Optional language code (e.g. en, es, ja)")
    kar_p.add_argument("--title", default=None, help="Override song title (single-file mode)")
    kar_p.add_argument("--artist", default=None, help="Artist metadata for [ar:] LRC tag")
    kar_p.add_argument("--lyrics-file", default=None, help="Existing .lrc or plain lyrics .txt hint")
    kar_p.add_argument(
        "--no-lrclib",
        action="store_true",
        help="Don't look lyrics up on lrclib.net (which sends it the song title and artist)",
    )
    kar_p.add_argument(
        "--backing-style",
        default=karaoke.DEFAULT_BACKING_STYLE,
        choices=karaoke.BACKING_STYLES,
        help="Backing track style (default: dulled); sing_along keeps the original vocals",
    )
    kar_p.add_argument(
        "--guide-vocal",
        type=float,
        default=0.0,
        help="Optional custom guide vocal gain (0.0 to 0.5)",
    )
    kar_p.add_argument("--zip", action="store_true", help="Also write <Title>.zip alongside MP3+LRC")
    kar_p.add_argument("--keep-stems", action="store_true", help="Keep raw separated stems")

    # Preserve `voxsplit` / `voxsplit --port 8399` defaulting to `serve`.
    if not raw_argv or (raw_argv[0].startswith("-") and raw_argv[0] not in ("-h", "--help", "--version")):
        raw_argv = ["serve", *raw_argv]

    args = parser.parse_args(raw_argv)

    if args.command == "karaoke":
        _run_karaoke_cli(args)
        return

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
