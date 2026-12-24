"""Prepare demo clips for the GitHub Pages teaser.

Takes a track you have rights to, separates it with a VoxSplit model, and
writes 30-second Opus clips + manifest.json into docs/demo/ for the teaser page.

Usage:
    python scripts/prepare_demo.py path/to/song.mp3 --label "Song — Artist" [--model MODEL]
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from voxsplit import engine  # noqa: E402

CLIP_SECONDS = 30
DEMO_DIR = BASE_DIR / "docs" / "demo"


def run_ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def encode_opus(src: Path, dst: Path, seconds: int) -> None:
    run_ffmpeg(["-i", str(src), "-t", str(seconds), "-c:a", "libopus", "-b:a", "64k", str(dst)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("track", type=Path, help="Audio file you have rights to")
    parser.add_argument("--label", default="Demo track", help="Display name for the teaser")
    parser.add_argument("--model", default="mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt")
    parser.add_argument("--full", action="store_true", help="Separate the whole track, then clip")
    args = parser.parse_args()

    if not args.track.is_file():
        sys.exit(f"not found: {args.track}")

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    model_dir = BASE_DIR / "data" / "models"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        source = tmp_dir / "source.wav"
        if args.full:
            run_ffmpeg(["-i", str(args.track), "-c:a", "pcm_s16le", str(source)])
        else:
            run_ffmpeg(["-i", str(args.track), "-t", "45", "-c:a", "pcm_s16le", str(source)])

        out_dir = tmp_dir / "stems"
        stems = engine.run_separation(source, out_dir, args.model, model_dir)
        if not stems:
            sys.exit("separation produced no output")
        vocals = next((p for p in stems if "voc" in p.name.lower()), stems[0])
        instrumental = next((p for p in stems if p != vocals), stems[-1])

        clips = {
            "original": ("Original mix", args.track),
            "vocals": (f"Vocals — {args.model.split('.')[0]}", vocals),
            "instrumental": ("Instrumental", instrumental),
        }
        manifest = {"label": args.label, "note": "30-second clip, straight from the model", "clips": []}
        for name, (title, src) in clips.items():
            dst = DEMO_DIR / f"{name}.opus"
            encode_opus(src, dst, CLIP_SECONDS)
            manifest["clips"].append({"title": title, "file": f"demo/{dst.name}"})

    (DEMO_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(manifest['clips'])} clips + manifest to {DEMO_DIR}")


if __name__ == "__main__":
    main()
