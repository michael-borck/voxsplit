# VoxSplit

Local-first AI stem separation with a modern web UI. Drop in a song, get back
vocals, instrumental, or full 4-stem splits — everything runs on your own
machine, no accounts, no uploads to the cloud.

VoxSplit is a greenfield web app built on proven open-source separation
engines. It is inspired by [Ultimate Vocal Remover GUI](https://github.com/Anjok07/ultimatevocalremovergui)
and stands on the shoulders of that project and its model authors.

## Status

Proof of concept: upload → separate → play/download stems, with job status
polling. Works on Apple Silicon (CPU) and any platform supported by
[python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator).

## Quickstart

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
voxsplit            # or: uvicorn backend.main:app --port 8399
```

Open http://127.0.0.1:8399, drop a `.wav`/`.mp3`/`.flac`, pick a model, hit
**Split**. The first run downloads the selected model (~60 MB) to `data/models/`.

## Architecture

```
browser (vanilla JS) ──► FastAPI (backend/main.py)
                            ├── jobs.py     thread-safe job store, 1-worker queue
                            ├── engine.py   python-audio-separator wrapper (lazy import)
                            └── data/       uploads, outputs, model weights
```

- **REST API**: `POST /api/jobs` (upload + model), `GET /api/jobs/{id}` (status),
  `GET /api/jobs/{id}/files/{name}` (stream stem), `DELETE /api/jobs/{id}`.
- **Engines**: models run via `python-audio-separator`, which supports UVR's
  MDX-Net/VR models, Demucs, and Mel-Band RoFormers.

## Credits

This project exists because of the people who built the models and the
original app:

- **Anjok07 & aufr33** — [Ultimate Vocal Remover GUI](https://github.com/Anjok07/ultimatevocalremovergui),
  the project that made high-quality local stem separation accessible.
- **nomadkaraoke** — [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator),
  the maintained headless engine VoxSplit wraps.
- **ZFTurbo** — MDX23C weights and [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training).
- **Kuielab & Woosung Choi** — original MDX-Net AI code.
- **tsurumeso** — original VR architecture code.
- **Alexandre Défossez & Meta (Demucs)** — Demucs AI code.
- **Bas Curtiz** — original UVR logo/icon design.

## Roadmap

- [ ] Progress reporting per-job (engine callbacks)
- [ ] Mel-Band RoFormer models (current SOTA)
- [ ] Apple Silicon MPS / CoreML acceleration
- [ ] Ensemble mode + post-processing (from UVR's playbook)
- [ ] Docker image with NVIDIA CUDA for homelab/server use
- [ ] Optional Tauri desktop wrapper

## License

MIT — see [LICENSE](LICENSE).
