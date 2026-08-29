# VoxSplit

**[voxsplit.borck.dev](https://voxsplit.borck.dev)** — hear real separation output, then self-host.

Local-first AI stem separation with a modern web UI. Drop in a song, get back
vocals, instrumental, or full 4-stem splits — everything runs on your own
machine, no accounts, no uploads to the cloud.

## Why VoxSplit?

The separation *engines* are already excellent and maintained —
[python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator),
[Demucs](https://github.com/facebookresearch/demucs), and the RoFormer model
ecosystem — but they are libraries and CLIs with no UI. The existing GUI
([UVR5](https://github.com/Anjok07/ultimatevocalremovergui)) is a desktop
tkinter app whose development has stalled. VoxSplit fills that gap: a modern,
installable web app over proven headless engines. It stands on their shoulders;
see [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md).

## Use cases

- **Songs** — extract vocals or instrumentals for covers, sampling, karaoke, or
  DJ work. Start with the Mel-Band RoFormer karaoke/vocals models (SOTA quality)
  or the fast MDX-Net models. Demucs gives full 4-stem splits.
- **Interviews & clips** — pull clean speech out of show segments, podcasts, or
  field recordings with music, noise, or effects in the background. Use the
  **Denoise** model to suppress everything that isn't speech, then De-Reverb
  variants (available via the engine) for echoey rooms.

## Status

Working proof of concept: upload → separate with per-job progress → play/download
stems. Models auto-use the best available accelerator: CUDA on Linux/NVIDIA,
MPS on Apple Silicon (torch-based models), CPU everywhere.

## Models

Weights are fetched on demand (first use of each model) into `data/models/`
from the community model repos maintained by the UVR and python-audio-separator
projects. No manual downloads needed.

| Model | Family | Stems | Notes |
|---|---|---|---|
| Mel-Band RoFormer (aufr33/viperx) | RoFormer | 2 | SOTA karaoke quality |
| Mel-Band RoFormer (becruily) | RoFormer | 2 | SOTA karaoke alt |
| Mel-Band RoFormer (KimberleyJSN) | RoFormer | 2 | SOTA vocals |
| Mel-Band RoFormer Denoise (aufr33) | RoFormer | 2 | Speech cleanup: interviews, clips |
| UVR-MDX-NET-Inst HQ 3 | MDX-Net | 2 | Fast, high quality |
| Kim Vocal 2 | MDX-Net | 2 | Vocals, male-leaning |
| UVR MDXNET Kara 2 | MDX-Net | 2 | Karaoke-optimized |
| htdemucs_4s | Demucs | 4 | Vocals/drums/bass/other |

Accelerator notes: RoFormer and Demucs run on CUDA/MPS automatically. MDX-Net
runs via onnxruntime — CPU on macOS, CUDA on Linux with `audio-separator[gpu]`.

## Quickstart

**From PyPI** (Python 3.10+):

```bash
pip install voxsplit
voxsplit            # or: voxsplit serve --port 8399 / --host 0.0.0.0
```

**From source** (requires [uv](https://docs.astral.sh/uv/), or plain `pip`):

```bash
git clone https://github.com/michael-borck/voxsplit
cd voxsplit
uv venv
source .venv/bin/activate
uv pip install -e .
voxsplit
```

Without uv: `python3 -m venv .venv && source .venv/bin/activate && pip install -e .`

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

VoxSplit is a thin layer over much larger work. Full attribution for the
engines, models, and people behind it lives in
[ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md) — please read it before
redistributing.

## Deployment (NVIDIA)

On a Linux box with NVIDIA GPUs and Docker + nvidia-container-toolkit:

```bash
cd deploy
docker compose up -d --build
```

Then browse to `http://<box-ip>:8399`. Model weights persist in `deploy/data/`.

## Roadmap

- [x] Per-job progress reporting (tqdm hooks on torch models)
- [x] Mel-Band RoFormer models (current SOTA)
- [x] Apple Silicon MPS acceleration (automatic for torch models)
- [ ] Ensemble mode + post-processing (from UVR's playbook)
- [ ] Optional Tauri desktop wrapper

## License

MIT — see [LICENSE](LICENSE).
