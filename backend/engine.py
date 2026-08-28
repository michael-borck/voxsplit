"""Engine wrapper around python-audio-separator.

The heavy audio_separator import happens lazily so the FastAPI app,
tests, and CI can run without torch installed.
"""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

MODELS = [
    {"id": "UVR-MDX-NET-Inst_HQ_3.onnx", "family": "MDX-Net", "stems": 2, "note": "HQ instrumental/vocals"},
    {"id": "Kim_Vocal_2.onnx", "family": "MDX-Net", "stems": 2, "note": "Vocals, stronger on male vocals"},
    {"id": "UVR_MDXNET_KARA_2.onnx", "family": "MDX-Net", "stems": 2, "note": "Karaoke-optimized"},
    {"id": "htdemucs_4s.yaml", "family": "Demucs", "stems": 4, "note": "Vocals/drums/bass/other"},
]

DEFAULT_MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx"


def list_models() -> list[dict]:
    return MODELS


def is_known_model(model: str) -> bool:
    return model in {m["id"] for m in MODELS}


def run_separation(
    input_path: Path,
    output_dir: Path,
    model: str,
    model_dir: Path,
) -> list[Path]:
    from audio_separator.separator import Separator

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading model %s", model)
    separator = Separator(
        model_file_dir=str(model_dir),
        output_dir=str(output_dir),
        output_format="WAV",
    )
    separator.load_model(model_filename=model)
    output_files = separator.separate(str(input_path))
    logger.info("Separation produced %d files", len(output_files))
    return [output_dir / Path(f).name for f in output_files]
