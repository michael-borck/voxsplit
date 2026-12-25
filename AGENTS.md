# VoxSplit — Agent Notes

Project conventions and environment facts. Read this before running commands.

## Python environment (IMPORTANT)

- The project lives on an **exFAT external drive** (`/Volumes/Crucial X9`), which breaks
  `uv`/pip package installs (AppleDouble `._*` file errors). Never create venvs inside
  the project dir.
- **Venv convention**: `~/.venvs/<project-name>` on the internal disk. For this project:
  `source ~/.venvs/voxsplit/bin/activate`
- When using `uv pip`, always target explicitly:
  `uv pip install --python ~/.venvs/voxsplit/bin/python <pkg>` (with `UV_LINK_MODE=copy`
  if warnings appear).
- macOS metadata junk (`._*`, `.DS_Store`) appears on the external drive — both are
  gitignored; don't commit them.

## Commands

```bash
~/.venvs/voxsplit/bin/python -m pytest -q        # unit tests (no torch needed)
~/.venvs/voxsplit/bin/python -m ruff check .     # lint
~/.venvs/voxsplit/bin/python -m uvicorn voxsplit.main:app --port 8399  # run server
voxsplit serve --port 8399                       # CLI entry point (pip installs)
```

Server: http://127.0.0.1:8399 — `/api/health` reports the detected accelerator.
`VOXSPLIT_DATA_DIR` overrides the data directory (default: `./data` relative to cwd).

## Releasing to PyPI

- Build from a clean copy on the internal disk — exFAT AppleDouble `._*` files
  break sdist creation:
  `rsync -a --exclude='.git' --exclude=data --exclude='._*' --exclude=dist --exclude='*.egg-info' --exclude=__pycache__ . /tmp/opencode/voxsplit-build/ && cd /tmp/opencode/voxsplit-build && uv build`
- Publish: `uvx twine upload --config-file ~/.pypirc --non-interactive dist/*`
- Live at: https://pypi.org/project/voxsplit/

## Architecture facts

- Engine = `python-audio-separator` (lazy-imported in `voxsplit/engine.py` so CI stays
  torch-free — keep all heavy imports inside functions).
- Model IDs must match filenames in the installed package's `audio_separator/models.json`
  (inspect it before adding models to the curated list).
- MDX-Net models run via onnxruntime → **CPU on macOS** (no MPS). Demucs + RoFormer are
  torch-based → auto-use MPS on Apple Silicon, CUDA on Linux/NVIDIA.
- Per-job progress: we monkey-patch `tqdm` inside `mdxc_separator`/`demucs_separator`
  during a run (single worker thread makes this safe). MDX-Net gets phase-level progress
  only.
- Play-along sheets (`voxsplit/playalong.py`, `frontend/sheet.*`, `frontend/chords.js`): the server
  stores chords in the song's own key; the browser does capo, key and easier-chord changes.
  `lv-chordia` model files use an old pickle format, so they load through a tensors-only
  unpickler. Don't replace it with `weights_only=False`.
- `audioread` is a required-but-undeclared transitive dep (pinned in pyproject).

## Deployment target

Michael's inference box on the LAN: Ubuntu, RTX 3090 24GB + RTX 4090 Ti 16GB.
Deploy with `deploy/docker-compose.yml` (CUDA build). Local dev happens on the MacBook
(CPU/MDX + MPS/torch models work there).

## Repo

- GitHub: https://github.com/michael-borck/voxsplit
- Inspired by Ultimate Vocal Remover (MIT) — attribution is in README and must stay.
