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
| htdemucs | Demucs | 4 | Fast 4-stem: vocals/drums/bass/other |
| htdemucs_ft | Demucs | 4 | Fine-tuned 4-stem: higher quality, slower |

Accelerator notes: RoFormer and Demucs run on CUDA/MPS automatically. MDX-Net
runs via onnxruntime — CPU on macOS, CUDA on Linux with `audio-separator[gpu]`.

## Quickstart

**Prerequisites**: Python 3.10+ and [ffmpeg](https://ffmpeg.org) on `PATH` (e.g. `brew install ffmpeg` on macOS, `apt install ffmpeg` on Ubuntu/Debian).

**From PyPI**:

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

Open http://127.0.0.1:8399, drop a `.wav`/`.mp3`/`.flac`, pick a model and output format (`WAV`/`FLAC`/`MP3`), and hit **Split**. The first run downloads the selected model (~60 MB for MDX-Net, ~1 GB for RoFormer) to `data/models/`.

### Configuration

- `VOXSPLIT_DATA_DIR` — data directory for uploads, outputs, `jobs.json`, and model weights (default: `./data`).
- `VOXSPLIT_MAX_UPLOAD_MB` — upload size limit in MB (default: `500`).
- `VOXSPLIT_API_TOKEN` — optional bearer / `X-API-Key` token for protecting shared LAN deployments.

## Karaoke Stage prep (`.mp3` + word-timed `.lrc`)

VoxSplit can prepare ready-to-import song packs (`<Title>.mp3` + word-timed Enhanced `<Title>.lrc`) for [Karaoke Stage](https://github.com/retroverse-studios/karaoke-stage):

- Install with the optional Whisper extra for automatic word-timed `.lrc` generation from isolated vocals:
  ```bash
  pip install 'voxsplit[karaoke]'
  ```
  (Without `faster-whisper`, you can still paste existing timed `.lrc` lyrics to bundle cleanly with the instrumental `.mp3`.)
- **Web UI**: toggle **Prep Karaoke Stage pack** before splitting (or click **Prep Karaoke Pack** on any finished job), edit lyrics inline if needed, and download the `.zip` (or `.mp3`/`.lrc` individually).
- **Lyrics**: leave the box empty and VoxSplit looks the song up on
  [LRCLIB](https://lrclib.net) by title, artist and length, checks the timings against the
  vocals, and adds word timing. If there is no match it transcribes with Whisper. The lookup
  sends only the title and artist; untick it in the UI, or pass `--no-lrclib`, to stay offline.
- **Backing styles** (guide volume is set relative to each song's own backing):

  | Style | What you hear |
  |---|---|
  | `dulled` (default) | Backing plus muffled lead vocal |
  | `synth_melody` | Backing plus a synth playing the sung melody |
  | `vocal_slider` | Backing only, with the lead vocal as a separate file so the player can mix it in |
  | `sing_along` | The original song, vocals kept |
  | `guide_soft` / `guide_medium` | Backing plus a quiet / clear original vocal |
  | `pure` | Backing only |

- **Scoring**: every pack carries the sung melody (`<Title>.melody.json`) for a player to
  score against. [KARAOKE_PACK.md](KARAOKE_PACK.md) describes the pack files. The vocal
  slider and melody scoring need a player that reads them; others ignore the extra files.
- **Batch CLI**:
  ```bash
  voxsplit karaoke song1.mp3 song2.flac --out-dir ./karaoke-pack
  ```
  Then import `./karaoke-pack` in Karaoke Stage via **Add Song → Select Folder**.

## Play-along sheets (guitar chords)

Tick **Make a play-along sheet** before splitting, or click **Make Play-Along Sheet** on any
finished job. VoxSplit works out the chords and opens them over the lyrics, so one person can
play while another sings. It works on any recording, including songs with no sheet music.

- Install the chord detector: `pip install 'voxsplit[karaoke,chords]'`. The CUDA Docker image
  includes it. The first sheet downloads an 80 MB beat model.
- Lyrics come from the job's karaoke pack. Without one, the sheet shows chords only.
- **Key** moves the chords and the backing track to suit the singer. **Capo** is chosen for the
  easiest shapes and can be changed.
- **Easier chords** swaps some hard shapes for simpler ones (D for Bm, Fmaj7 for F) and lists
  the swaps.
- Practise with the singer, without, or with only the guitar, at full speed or slower. Use
  **Print** for paper.

Chords are detected by a model, so expect some mistakes, more often in songs with jazzy or
fast-changing harmony.

## Architecture

```
browser (vanilla JS) ──► FastAPI (voxsplit/main.py)
                            ├── jobs.py     thread-safe job store, JSON persistence, 1-worker queue
                            ├── engine.py   python-audio-separator wrapper (lazy import + model cache)
                            ├── karaoke.py  MP3 backing track, Enhanced LRC (faster-whisper), ZIP pack
                            ├── playalong.py chords and beats, practice audio in any key
                            └── data/       uploads (auto-cleaned), outputs, jobs.json, model weights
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
