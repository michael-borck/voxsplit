import argparse
import os
import shutil
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend import engine
from backend.jobs import JobStore

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("VOXSPLIT_DATA_DIR", Path.cwd() / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "output"
MODEL_DIR = DATA_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma"}
MAX_UPLOAD_BYTES = 500 * 1024 * 1024

app = FastAPI(title="VoxSplit", description="Local-first AI stem separation", version="0.1.0")
store = JobStore(output_dir=OUTPUT_DIR, model_dir=MODEL_DIR)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": app.version, "accelerator": engine.detect_accelerator()}


@app.get("/api/models")
def models() -> list[dict]:
    return engine.list_models()


@app.get("/api/jobs")
def list_jobs() -> list[dict]:
    return [job.to_dict() for job in store.list()]


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...), model: str = Form(engine.DEFAULT_MODEL)) -> dict:
    if not engine.is_known_model(model):
        raise HTTPException(status_code=400, detail=f"Unknown model: {model}")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix or 'unknown'}")

    job = store.create(filename=file.filename or "upload", model=model)
    input_path = UPLOAD_DIR / f"{job.id}{suffix}"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    size = 0
    with input_path.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                input_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="File too large (500MB limit)")
            out.write(chunk)
    store.submit(job, input_path)
    return job.to_dict()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    shutil.rmtree(OUTPUT_DIR / job_id, ignore_errors=True)
    store.remove(job_id)
    return {"deleted": job_id}


@app.get("/api/jobs/{job_id}/files/{name}", response_class=FileResponse)
def job_file(job_id: str, name: str) -> FileResponse:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    path = (OUTPUT_DIR / job_id / name).resolve()
    if not str(path).startswith(str((OUTPUT_DIR / job_id).resolve())):
        raise HTTPException(status_code=400, detail="Invalid path")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, filename=name)


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="voxsplit",
        description="Local-first AI stem separation server",
    )
    parser.add_argument("command", nargs="?", default="serve", choices=["serve"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8399)
    try:
        from importlib.metadata import version

        parser.add_argument("--version", action="version", version=f"voxsplit {version('voxsplit')}")
    except Exception:
        pass
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
