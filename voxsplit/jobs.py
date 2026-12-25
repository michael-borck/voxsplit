"""Thread-safe job store with JSON persistence, cleanup, and a 1-worker queue."""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from voxsplit import engine, karaoke, playalong

logger = logging.getLogger(__name__)


@dataclass
class Job:
    id: str
    filename: str
    model: str
    output_format: str = engine.DEFAULT_OUTPUT_FORMAT
    status: str = "queued"
    phase: str = "queued"
    progress: float | None = None
    error: str | None = None
    files: list[str] = field(default_factory=list)
    karaoke: bool = False
    karaoke_files: dict | None = None
    karaoke_error: str | None = None
    chords: str | None = None
    chords_error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "model": self.model,
            "output_format": self.output_format,
            "status": self.status,
            "phase": self.phase,
            "progress": self.progress,
            "error": self.error,
            "files": list(self.files),
            "karaoke": self.karaoke,
            "karaoke_files": dict(self.karaoke_files) if self.karaoke_files else None,
            "karaoke_error": self.karaoke_error,
            "chords": self.chords,
            "chords_error": self.chords_error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }

    def copy(self) -> Job:
        return Job(
            id=self.id,
            filename=self.filename,
            model=self.model,
            output_format=self.output_format,
            status=self.status,
            phase=self.phase,
            progress=self.progress,
            error=self.error,
            files=list(self.files),
            karaoke=self.karaoke,
            karaoke_files=dict(self.karaoke_files) if self.karaoke_files else None,
            karaoke_error=self.karaoke_error,
            chords=self.chords,
            chords_error=self.chords_error,
            created_at=self.created_at,
            started_at=self.started_at,
            finished_at=self.finished_at,
        )

    def allowed_filenames(self) -> set[str]:
        names = set(self.files)
        if self.chords:
            names.add(self.chords)
        if self.karaoke_files:
            for key in ("mp3", "lrc", "zip", "vocals", "melody", "chords"):
                val = self.karaoke_files.get(key)
                if val:
                    names.add(str(val))
        return names

    @classmethod
    def from_dict(cls, data: dict) -> Job:
        kf = data.get("karaoke_files")
        return cls(
            id=str(data["id"]),
            filename=str(data.get("filename", "upload")),
            model=str(data.get("model", engine.DEFAULT_MODEL)),
            output_format=str(data.get("output_format", engine.DEFAULT_OUTPUT_FORMAT)).upper(),
            status=str(data.get("status", "failed")),
            phase=str(data.get("phase", "error")),
            progress=data.get("progress"),
            error=data.get("error"),
            files=[Path(f).name for f in data.get("files", [])],
            karaoke=bool(data.get("karaoke", False)),
            karaoke_files=dict(kf) if isinstance(kf, dict) else None,
            karaoke_error=data.get("karaoke_error"),
            chords=Path(data["chords"]).name if data.get("chords") else None,
            chords_error=data.get("chords_error"),
            created_at=float(data.get("created_at", time.time())),
            started_at=data.get("started_at"),
            finished_at=data.get("finished_at"),
        )


class JobStore:
    def __init__(self, output_dir: Path, model_dir: Path, state_file: Path | None = None):
        self._jobs: dict[str, Job] = {}
        self._futures: dict[str, Future] = {}
        self._input_paths: dict[str, Path] = {}
        self._cancelled: set[str] = set()
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voxsplit-worker")
        self.output_dir = output_dir
        self.model_dir = model_dir
        self.state_file = state_file if state_file is not None else (output_dir.parent / "jobs.json")
        self._load_state()

    def _load_state(self) -> None:
        if not self.state_file.is_file():
            return
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to load job state from %s: %s", self.state_file, exc)
            return
        if not isinstance(raw, list):
            return

        dirty = False
        now = time.time()
        with self._lock:
            for item in raw:
                if not isinstance(item, dict) or "id" not in item:
                    dirty = True
                    continue
                try:
                    job = Job.from_dict(item)
                except Exception:
                    dirty = True
                    continue
                if job.status in ("queued", "processing"):
                    job.status = "failed"
                    job.phase = "error"
                    job.error = "Interrupted by server restart"
                    job.finished_at = now
                    dirty = True
                elif job.status == "completed":
                    job_dir = self.output_dir / job.id
                    existing = [name for name in job.files if (job_dir / name).is_file()]
                    if not existing:
                        dirty = True
                        continue
                    if len(existing) != len(job.files):
                        job.files = existing
                        dirty = True
                    if job.karaoke_files:
                        needed = [job.karaoke_files.get(k) for k in ("mp3", "lrc", "zip")]
                        if not all(n and (job_dir / str(n)).is_file() for n in needed):
                            job.karaoke_files = None
                            dirty = True
                    if job.chords and not (job_dir / job.chords).is_file():
                        job.chords = None
                        dirty = True
                self._jobs[job.id] = job
            if dirty:
                self._save_state_locked()

    def _save_state_locked(self) -> None:
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            payload = [
                j.to_dict()
                for j in sorted(self._jobs.values(), key=lambda item: item.created_at, reverse=True)
            ]
            tmp = self.state_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, self.state_file)
        except Exception as exc:
            logger.warning("Failed to persist job state to %s: %s", self.state_file, exc)

    def create(
        self,
        filename: str,
        model: str,
        output_format: str = engine.DEFAULT_OUTPUT_FORMAT,
        job_id: str | None = None,
        karaoke_enabled: bool = False,
    ) -> Job:
        job = Job(
            id=job_id or uuid.uuid4().hex[:12],
            filename=filename,
            model=model,
            output_format=output_format.upper(),
            karaoke=karaoke_enabled,
        )
        with self._lock:
            self._jobs[job.id] = job
            self._save_state_locked()
            return job.copy()

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.copy() if job is not None else None

    def list(self) -> list[Job]:
        with self._lock:
            return [
                j.copy()
                for j in sorted(self._jobs.values(), key=lambda item: item.created_at, reverse=True)
            ]

    def submit(
        self,
        job: Job | str,
        input_path: Path,
        karaoke_opts: dict | None = None,
        play_along: bool = False,
    ) -> None:
        job_id = job.id if isinstance(job, Job) else job
        with self._lock:
            if job_id not in self._jobs or job_id in self._cancelled:
                return
            self._input_paths[job_id] = input_path
            future = self._executor.submit(self._run, job_id, input_path, karaoke_opts, play_along)
            self._futures[job_id] = future

    def submit_karaoke(
        self,
        job_id: str,
        title: str | None = None,
        artist: str | None = None,
        lyrics_text: str | None = None,
        whisper_model: str = karaoke.DEFAULT_WHISPER_MODEL,
        language: str | None = None,
        guide_vocal: float = 0.0,
        backing_style: str | None = None,
        reuse_lrc: bool = False,
        lyrics_lookup: bool = False,
    ) -> Job:
        """Queue Karaoke Stage packaging for an already-completed job."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError("Job not found")
            if job.status != "completed" or not job.files:
                raise ValueError("Job must be completed with output stems before karaoke prep")
            effective_lyrics = lyrics_text
            reused = False
            if reuse_lrc and not (effective_lyrics and effective_lyrics.strip()):
                if job.karaoke_files and job.karaoke_files.get("lrc"):
                    existing_lrc = self.output_dir / job_id / str(job.karaoke_files["lrc"])
                    if existing_lrc.is_file():
                        effective_lyrics = existing_lrc.read_text(encoding="utf-8")
                        reused = True
            job.karaoke = True
            job.karaoke_error = None
            job.status = "processing"
            job.phase = "packaging"
            job.progress = None
            opts = {
                "title": title or karaoke.clean_media_title(job.filename),
                "artist": artist,
                "lyrics": effective_lyrics,
                "whisper_model": whisper_model,
                "language": language,
                "guide_vocal": guide_vocal,
                "backing_style": backing_style,
                "lyrics_lookup": lyrics_lookup,
                "word_timings": not reused,  # Reused lyrics are kept exactly as they are.
            }
            future = self._executor.submit(self._run_karaoke_only, job_id, opts)
            self._futures[job_id] = future
            self._save_state_locked()
            return job.copy()

    def submit_play_along(self, job_id: str) -> Job:
        """Queue finding the chords of an already-completed job."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError("Job not found")
            if job.status != "completed" or not job.files:
                raise ValueError("Job must be completed with output stems before making a play-along sheet")
            job.chords_error = None
            job.status = "processing"
            job.phase = "finding_chords"
            job.progress = None
            self._futures[job_id] = self._executor.submit(self._run_play_along_only, job_id)
            self._save_state_locked()
            return job.copy()

    def update_karaoke_lrc(self, job_id: str, new_lrc_text: str) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError("Job not found")
            if not job.karaoke_files:
                raise ValueError("Job does not have a Karaoke Stage pack yet")
            meta = dict(job.karaoke_files)

        updated = karaoke.update_karaoke_lrc(self.output_dir / job_id, meta, new_lrc_text)
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.karaoke_files = updated
                job.karaoke_error = None
                self._save_state_locked()
        return updated

    def delete(self, job_id: str) -> bool:
        with self._lock:
            if job_id not in self._jobs:
                return False
            self._jobs.pop(job_id, None)
            self._cancelled.add(job_id)
            future = self._futures.pop(job_id, None)
            input_path = self._input_paths.get(job_id)
            can_cleanup_now = True if future is None else future.cancel()
            if can_cleanup_now:
                self._input_paths.pop(job_id, None)
                self._cancelled.discard(job_id)
            self._save_state_locked()

        if can_cleanup_now:
            if input_path is not None:
                input_path.unlink(missing_ok=True)
            shutil.rmtree(self.output_dir / job_id, ignore_errors=True)
        return True

    def remove(self, job_id: str) -> None:
        self.delete(job_id)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        engine.clear_model_cache()
        karaoke._clear_whisper_cache()

    def _make_progress_cb(self, job_id: str):
        def on_progress(phase: str, percent: float | None = None) -> None:
            with self._lock:
                current = self._jobs.get(job_id)
                if current is not None:
                    current.phase = phase
                    current.progress = percent

        return on_progress

    def _find_chords(
        self, job_id: str, stem_paths: list[Path], karaoke_files: dict | None
    ) -> tuple[str | None, dict | None, str | None]:
        """Return ``(chords, karaoke_files, error)``, with the chords added to any karaoke pack."""
        out_dir = self.output_dir / job_id
        try:
            on_progress = self._make_progress_cb(job_id)
            chords = playalong.build_chords(out_dir, stem_paths, self.model_dir, progress_cb=on_progress)
            if karaoke_files:
                karaoke_files = karaoke.add_chords_to_pack(out_dir, karaoke_files)
            return chords, karaoke_files, None
        except Exception as exc:
            logger.warning("Finding chords failed for job %s: %s", job_id, exc)
            return None, karaoke_files, f"{type(exc).__name__}: {exc}"

    def _run(
        self,
        job_id: str,
        input_path: Path,
        karaoke_opts: dict | None = None,
        play_along: bool = False,
    ) -> None:
        with self._lock:
            if job_id in self._cancelled or job_id not in self._jobs:
                should_run = False
            else:
                should_run = True
                job = self._jobs[job_id]
                job.status = "processing"
                job.started_at = time.time()
                model = job.model
                output_format = job.output_format
                filename = job.filename
                do_karaoke = job.karaoke or karaoke_opts is not None

        if not should_run:
            input_path.unlink(missing_ok=True)
            shutil.rmtree(self.output_dir / job_id, ignore_errors=True)
            with self._lock:
                self._input_paths.pop(job_id, None)
                self._futures.pop(job_id, None)
                self._cancelled.discard(job_id)
            return

        on_progress = self._make_progress_cb(job_id)

        try:
            out_dir = self.output_dir / job_id
            results = engine.run_separation(
                input_path,
                out_dir,
                model,
                self.model_dir,
                progress_cb=on_progress,
                output_format=output_format,
            )
            stem_paths = [Path(p) for p in results]
            filenames = [p.name for p in stem_paths]

            karaoke_files: dict | None = None
            karaoke_error: str | None = None
            if do_karaoke:
                with self._lock:
                    cancelled = job_id in self._cancelled
                if not cancelled:
                    opts = karaoke_opts or {}
                    try:
                        karaoke_files = karaoke.build_karaoke_bundle(
                            output_dir=out_dir,
                            stem_paths=stem_paths,
                            model_dir=self.model_dir,
                            title=opts.get("title") or karaoke.clean_media_title(filename),
                            artist=opts.get("artist"),
                            lyrics_text=opts.get("lyrics"),
                            whisper_model=opts.get("whisper_model") or karaoke.DEFAULT_WHISPER_MODEL,
                            language=opts.get("language"),
                            guide_vocal=float(opts.get("guide_vocal") or 0.0),
                            backing_style=opts.get("backing_style"),
                            lyrics_lookup=bool(opts.get("lyrics_lookup")),
                            progress_cb=on_progress,
                        )
                    except Exception as k_exc:
                        logger.warning("Karaoke prep failed for job %s: %s", job_id, k_exc)
                        karaoke_error = f"{type(k_exc).__name__}: {k_exc}"

            chords: str | None = None
            chords_error: str | None = None
            if play_along:
                with self._lock:
                    cancelled = job_id in self._cancelled
                if not cancelled:
                    chords, karaoke_files, chords_error = self._find_chords(job_id, stem_paths, karaoke_files)

            with self._lock:
                current = self._jobs.get(job_id)
                if current is not None and job_id not in self._cancelled:
                    current.files = filenames
                    current.chords = chords
                    current.chords_error = chords_error
                    current.karaoke_files = karaoke_files
                    current.karaoke_error = karaoke_error
                    current.status = "completed"
                    current.phase = "done"
                    current.progress = 100.0
                    current.finished_at = time.time()
                    self._save_state_locked()
        except Exception as exc:
            with self._lock:
                current = self._jobs.get(job_id)
                if current is not None and job_id not in self._cancelled:
                    current.status = "failed"
                    current.phase = "error"
                    current.error = f"{type(exc).__name__}: {exc}"
                    current.finished_at = time.time()
                    self._save_state_locked()
        finally:
            input_path.unlink(missing_ok=True)
            with self._lock:
                self._input_paths.pop(job_id, None)
                self._futures.pop(job_id, None)
                was_cancelled = job_id in self._cancelled
                self._cancelled.discard(job_id)
            if was_cancelled:
                shutil.rmtree(self.output_dir / job_id, ignore_errors=True)

    def _run_karaoke_only(self, job_id: str, opts: dict) -> None:
        with self._lock:
            if job_id in self._cancelled or job_id not in self._jobs:
                return
            job = self._jobs[job_id]
            out_dir = self.output_dir / job_id
            stem_paths = [out_dir / name for name in job.files]

        on_progress = self._make_progress_cb(job_id)
        karaoke_files: dict | None = None
        karaoke_error: str | None = None
        try:
            karaoke_files = karaoke.build_karaoke_bundle(
                output_dir=out_dir,
                stem_paths=stem_paths,
                model_dir=self.model_dir,
                title=opts["title"],
                artist=opts.get("artist"),
                lyrics_text=opts.get("lyrics"),
                whisper_model=opts.get("whisper_model") or karaoke.DEFAULT_WHISPER_MODEL,
                language=opts.get("language"),
                guide_vocal=float(opts.get("guide_vocal") or 0.0),
                backing_style=opts.get("backing_style"),
                lyrics_lookup=bool(opts.get("lyrics_lookup")),
                word_timings=opts.get("word_timings", True),
                progress_cb=on_progress,
            )
        except Exception as exc:
            logger.warning("Post-hoc karaoke prep failed for job %s: %s", job_id, exc)
            karaoke_error = f"{type(exc).__name__}: {exc}"
        finally:
            with self._lock:
                current = self._jobs.get(job_id)
                self._futures.pop(job_id, None)
                was_cancelled = job_id in self._cancelled
                self._cancelled.discard(job_id)
                if current is not None and not was_cancelled:
                    if karaoke_files is not None:
                        current.karaoke_files = karaoke_files
                    current.karaoke_error = karaoke_error
                    current.status = "completed"
                    current.phase = "done"
                    current.progress = 100.0
                    current.finished_at = time.time()
                    self._save_state_locked()
            if was_cancelled:
                shutil.rmtree(self.output_dir / job_id, ignore_errors=True)

    def _run_play_along_only(self, job_id: str) -> None:
        with self._lock:
            if job_id in self._cancelled or job_id not in self._jobs:
                return
            job = self._jobs[job_id]
            stem_paths = [self.output_dir / job_id / name for name in job.files]
            karaoke_files = dict(job.karaoke_files) if job.karaoke_files else None

        chords, karaoke_files, error = self._find_chords(job_id, stem_paths, karaoke_files)
        with self._lock:
            current = self._jobs.get(job_id)
            self._futures.pop(job_id, None)
            was_cancelled = job_id in self._cancelled
            self._cancelled.discard(job_id)
            if current is not None and not was_cancelled:
                if chords is not None:
                    current.chords = chords
                    current.karaoke_files = karaoke_files
                current.chords_error = error
                current.status = "completed"
                current.phase = "done"
                current.progress = 100.0
                current.finished_at = time.time()
                self._save_state_locked()
        if was_cancelled:
            shutil.rmtree(self.output_dir / job_id, ignore_errors=True)
