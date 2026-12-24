"""Engine wrapper around python-audio-separator.

The heavy audio_separator import happens lazily so the FastAPI app,
tests, and CI can run without torch installed.
"""

from __future__ import annotations

import gc
import logging
import shutil
from collections.abc import Callable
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
    {"id": "htdemucs.yaml", "family": "Demucs", "stems": 4, "note": "4-stem: vocals/drums/bass/other"},
    {
        "id": "htdemucs_ft.yaml",
        "family": "Demucs",
        "stems": 4,
        "note": "4-stem fine-tuned: higher quality, slower",
    },
]

DEFAULT_MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx"
OUTPUT_FORMATS = ("WAV", "FLAC", "MP3")
DEFAULT_OUTPUT_FORMAT = "WAV"

PHASES = ("loading_model", "separating", "writing")

# Single-slot model cache (safe under JobStore's single-worker executor).
_cached_key: tuple[str, str, str, str] | None = None
_cached_separator: object | None = None


def list_models() -> list[dict]:
    return MODELS


def is_known_model(model: str) -> bool:
    return model in {m["id"] for m in MODELS}


def is_known_format(fmt: str) -> bool:
    return fmt.upper() in OUTPUT_FORMATS


def check_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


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


def _clear_accelerator_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
    except Exception:
        pass


def clear_model_cache() -> None:
    """Release any cached Separator instance and free accelerator memory."""
    global _cached_key, _cached_separator
    if _cached_separator is not None:
        _cached_separator = None
        _cached_key = None
        _clear_accelerator_cache()


def _install_progress_hook(progress_cb: Callable[[str, float | None], None]):
    """Patch tqdm inside torch-based architectures so chunk loops report progress.

    Returns a list of (module, attr, original) tuples to restore in finally.
    Degrades gracefully if upstream audio_separator changes internal modules.
    """
    try:
        from audio_separator.separator.architectures import demucs_separator, mdxc_separator
        from tqdm import tqdm
    except Exception as exc:
        logger.debug("Progress hook unavailable: %s", exc)
        return []

    class HookedTqdm(tqdm):
        def update(self, n=1):
            super().update(n)
            if self.total:
                pct = round(min(100.0, max(0.0, 100.0 * self.n / self.total)), 1)
                progress_cb("separating", pct)

    saved = []
    for module in (mdxc_separator, demucs_separator):
        if hasattr(module, "tqdm"):
            saved.append((module, "tqdm", module.tqdm))
            module.tqdm = HookedTqdm
    return saved


def _get_or_load_separator(
    model: str,
    model_dir: Path,
    staging_dir: Path,
    output_format: str,
    report: Callable[[str, float | None], None],
):
    global _cached_key, _cached_separator
    from audio_separator.separator import Separator

    key = (model, str(model_dir.resolve()), output_format, str(staging_dir.resolve()))
    if _cached_key == key and _cached_separator is not None:
        logger.info("Reusing cached model %s (%s)", model, output_format)
        return _cached_separator

    if _cached_separator is not None:
        clear_model_cache()

    report("loading_model", None)
    logger.info("Loading model %s (%s)", model, output_format)
    separator = Separator(
        model_file_dir=str(model_dir),
        output_dir=str(staging_dir),
        output_format=output_format,
    )
    separator.load_model(model_filename=model)
    _cached_key = key
    _cached_separator = separator
    return separator


def run_separation(
    input_path: Path,
    output_dir: Path,
    model: str,
    model_dir: Path,
    progress_cb: Callable[[str, float | None], None] | None = None,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
) -> list[Path]:
    fmt = output_format.upper()
    if fmt not in OUTPUT_FORMATS:
        raise ValueError(f"Unsupported output format: {output_format}")

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir.parent / "_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)

    def report(phase: str, percent: float | None = None) -> None:
        if progress_cb:
            progress_cb(phase, percent)

    saved = _install_progress_hook(report)
    try:
        separator = _get_or_load_separator(model, model_dir, staging_dir, fmt, report)
        report("separating", None)
        output_files = separator.separate(str(input_path))
    except Exception:
        # Don't retain a potentially corrupted separator instance after failure.
        clear_model_cache()
        raise
    finally:
        for module, attr, original in saved:
            setattr(module, attr, original)

    report("writing", 99.0)
    final_paths: list[Path] = []
    for f in output_files:
        p = Path(f)
        src = p if p.is_absolute() and p.is_file() else staging_dir / p.name
        if not src.is_file():
            # Fallback if a mock/custom separator wrote directly into output_dir.
            alt = output_dir / p.name
            if alt.is_file():
                final_paths.append(alt)
                continue
            raise FileNotFoundError(f"Expected stem file not found: {src}")
        dst = output_dir / src.name
        shutil.move(str(src), str(dst))
        final_paths.append(dst)

    logger.info("Separation produced %d files", len(final_paths))
    return final_paths
