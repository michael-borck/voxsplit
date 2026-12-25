# Acknowledgements

VoxSplit is a thin application layer over years of open research and open-source
work. It exists only because of the projects and people below.

## The app gap

The separation *engines* behind VoxSplit are maintained elsewhere. What was
missing was a modern, local-first **app** over them — that is the gap VoxSplit
fills. If you use VoxSplit, these are the projects actually doing the heavy
lifting:

- [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator)
  (nomadkaraoke) — the headless engine VoxSplit wraps: model registry, downloads,
  and inference for every model listed in our UI.
- [lv-chordia](https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition)
  (MIT, Junyan Jiang, Ke Chen, Wei Li & Gus Xia) and
  [Beat This!](https://github.com/CPJKU/beat_this) (MIT, Francesco Foscarin, Jan Schlüter &
  colleagues at JKU Linz) — the chord and beat detection behind play-along sheets.
- [FastAPI](https://github.com/tiangolo/fastapi), [Uvicorn](https://github.com/encode/uvicorn),
  [PyTorch](https://github.com/pytorch/pytorch), and
  [ONNX Runtime](https://github.com/microsoft/onnxruntime) — the server and
  inference stack.
- [ffmpeg](https://ffmpeg.org), librosa, soundfile, and pydub — audio I/O glue.

## Ultimate Vocal Remover

[UVR GUI](https://github.com/Anjok07/ultimatevocalremovergui) (MIT, by
[Anjok07](https://github.com/anjok07) & aufr33) made high-quality local stem
separation accessible to everyone and popularized the model ecosystem VoxSplit
draws from. VoxSplit's UX concepts (model picker, per-stem output, job batch)
follow in its footsteps. UVR's own credits and model lineage are worth reading.

## Model authors

Weights are downloaded on demand from the community model repos. All credit for
separation quality belongs to the trainers:

- **aufr33 & viperx** — Mel-Band RoFormer karaoke (SDR 10.19) and denoise models
- **becruily** — Mel-Band RoFormer karaoke & vocals variants
- **KimberleyJSN** — vocals Mel-Band RoFormer
- **ZFTurbo** — MDX23C weights and the
  [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)
  framework the RoFormer ecosystem grew from
- **Kuielab & Woosung Choi** — original MDX-Net architecture
- **tsurumeso** — original VR architecture
- **Alexandre Défossett / Meta AI** — [Demucs](https://github.com/facebookresearch/demucs)
- **Bas Curtiz** — original UVR logo and icon design

## License

VoxSplit is MIT-licensed. The upstream projects above carry their own licenses —
please honor them if you redistribute.
