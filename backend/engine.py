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
    {
        "id": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        "family": "Mel-Band RoFormer",
        "stems": 2,
        "note": "SOTA karaoke (~1GB download)",
    },
    {
        "id": "mel_band_roformer_karaoke_becruily.ckpt",
        "family": "Mel-Band RoFormer",
        "stems": 2,
        "note": "SOTA karaoke alt (~1GB download)",
    },
    {
        "id": "vocals_mel_band_roformer.ckpt",
        "family": "Mel-Band RoFormer",
        "stems": 2,
        "note": "SOTA vocals (~1GB download)",
    },
    {
        "id": "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt",
        "family": "Mel-Band RoFormer",
        "stems": 2,
        "note": "Speech/noise cleanup for interviews & clips",
    },
    {"id": "htdemucs_4s.yaml", "family": "Demucs", "stems": 4, "note": "Vocals/drums/bass/other"},
]

DEFAULT_MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx"

PHASES = ("loading_model", "separating", "writing")


def list_models() -> list[dict]:
    return MODELS


def is_known_model(model: str) -> bool:
    return model in {m["id"] for m in MODELS}


def detect_accelerator() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _install_progress_hook(progress_cb):
    """Patch tqdm inside torch-based architectures so chunk loops report progress.

    Returns a list of (module, attr, original) tuples to restore in finally.
    MDX-Net models run through onnxruntime without tqdm loops, so callers get
    phase-level progress only for that family.
    """
    from audio_separator.separator.architectures import demucs_separator, mdxc_separator
    from tqdm import tqdm

    class HookedTqdm(tqdm):
        def update(self, n=1):
            super().update(n)
            if self.total:
                progress_cb("separating", min(100.0, 100.0 * self.n / self.total))

    saved = []
    for module in (mdxc_separator, demucs_separator):
        if hasattr(module, "tqdm"):
            saved.append((module, "tqdm", module.tqdm))
            module.tqdm = HookedTqdm
    return saved


def run_separation(
    input_path: Path,
    output_dir: Path,
    model: str,
    model_dir: Path,
    progress_cb=None,
) -> list[Path]:
    from audio_separator.separator import Separator

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    def report(phase: str, percent: float | None = None) -> None:
        if progress_cb:
            progress_cb(phase, percent)

    report("loading_model", 0.0)
    logger.info("Loading model %s", model)
    saved = _install_progress_hook(report)
    try:
        separator = Separator(
            model_file_dir=str(model_dir),
            output_dir=str(output_dir),
            output_format="WAV",
        )
        separator.load_model(model_filename=model)
        output_files = separator.separate(str(input_path))
    finally:
        for module, attr, original in saved:
            setattr(module, attr, original)
    report("writing", 99.0)
    logger.info("Separation produced %d files", len(output_files))
    return [output_dir / Path(f).name for f in output_files]
