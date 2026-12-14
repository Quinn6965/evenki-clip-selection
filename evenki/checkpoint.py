# Store the trained recognizer and restore its matching audio frontend for WAV inference.

from collections.abc import Mapping
from pathlib import Path
from pickle import UnpicklingError

import torch

from .audio import frontend_settings
from .data import MelNormalization
from .model import LinearCTC, TemporalCNN, XLSRCTC, model_checkpoint, model_from_checkpoint
from .prepare import sha256
from .xlsr import load_encoder, xlsr_frontend_settings


FORMAT_VERSION = 1


def checkpoint_payload(
    model: LinearCTC | TemporalCNN | XLSRCTC, normalization: MelNormalization | None,
    *, xlsr_frontend: dict | None = None,
) -> dict:
    """Store the trainable recognizer and the frontend settings needed for reload."""
    if isinstance(model, XLSRCTC):
        if xlsr_frontend is None or normalization is not None:
            raise ValueError("An XLS-R checkpoint requires frozen encoder settings")
        frontend = xlsr_frontend
        scale = None
    else:
        if normalization is None or xlsr_frontend is not None:
            raise ValueError("A log-Mel checkpoint requires training normalization")
        frontend = frontend_settings()
        # Copy the CPU statistics so the saved inference inputs are a snapshot.
        scale = {
            "mean": normalization.mean.detach().cpu().clone(),
            "std": normalization.std.detach().cpu().clone(),
            "frame_count": normalization.frame_count,
        }
    return {
        "format_version": FORMAT_VERSION,
        "frontend": frontend,
        "normalization": scale,
        "model": model_checkpoint(model),
    }


def _load_normalization(settings: object) -> MelNormalization:
    # Check the stored types before applying the per-band shape and scale checks.
    if not isinstance(settings, Mapping):
        raise ValueError("Checkpoint is missing the training normalization")
    mean, std = settings.get("mean"), settings.get("std")
    frame_count = settings.get("frame_count")
    if (
        not isinstance(mean, torch.Tensor) or not mean.is_floating_point()
        or not isinstance(std, torch.Tensor) or not std.is_floating_point()
        or type(frame_count) is not int
    ):
        raise ValueError("Expected floating-point mean and std tensors and a checkpoint frame count")
    return MelNormalization(mean, std, frame_count)


def load_checkpoint(
    path: str | Path, *, xlsr_weights: str | Path | None = None,
) -> tuple[LinearCTC | TemporalCNN | XLSRCTC, MelNormalization | torch.nn.Module]:
    """Restore the CPU recognizer with its Mel scale or pinned frozen encoder."""
    try:
        # Limit deserialization to the types supported by the weights-only loader.
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, Mapping) or checkpoint.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"Expected an Evenki inference checkpoint with format version {FORMAT_VERSION}")
        model_state = checkpoint.get("model")
        if not isinstance(model_state, Mapping):
            raise ValueError("Checkpoint is missing the recognizer architecture, vocabulary, and weights")
        model = model_from_checkpoint(model_state)
        if isinstance(model, XLSRCTC):
            if xlsr_weights is None:
                raise ValueError("Supply the same local --xlsr-weights file used for training")
            expected = xlsr_frontend_settings(sha256(Path(xlsr_weights)))
            if checkpoint.get("frontend") != expected or checkpoint.get("normalization") is not None:
                raise ValueError("XLS-R weight hash or frontend settings differ from training")
            return model, load_encoder(xlsr_weights)
        if checkpoint.get("frontend") != frontend_settings():
            raise ValueError("Checkpoint frontend settings differ from this version of the Evenki audio frontend")
        normalization = _load_normalization(checkpoint.get("normalization"))
    except (OSError, EOFError, RuntimeError, TypeError, ValueError, UnpicklingError, IndexError) as error:
        raise ValueError(f"Cannot load Evenki checkpoint {path}: {error}") from error
    return model, normalization
