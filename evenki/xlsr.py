"""Extract frozen XLS-R features and align them to the Evenki CTC clock."""

from pathlib import Path

import torch
from torchaudio.pipelines import WAV2VEC2_XLSR_300M

from . import SAMPLE_RATE
from .audio import HOP_SAMPLES, MAX_SAMPLES, WINDOW_SAMPLES


XLSR_LAYER = 18
XLSR_WIDTH = 1024
XLSR_HOP_SAMPLES = 320


def xlsr_frontend_settings(weights_sha256: str) -> dict:
    """Record the frozen weight identity and the two excerpt-local frame grids."""
    return {
        "bundle": "WAV2VEC2_XLSR_300M",
        "weights_sha256": weights_sha256,
        "layer": XLSR_LAYER,
        "feature_width": XLSR_WIDTH,
        "sample_rate": SAMPLE_RATE,
        "window_samples": WINDOW_SAMPLES,
        "native_hop_samples": XLSR_HOP_SAMPLES,
        "ctc_hop_samples": HOP_SAMPLES,
        "waveform_normalization": "TorchAudio bundle, one excerpt at a time",
        "alignment": "linear interpolation with the last native frame held at the edge",
    }


def load_encoder(weights: str | Path) -> torch.nn.Module:
    """Load the official bundle from a local weight file and freeze it on CPU."""
    path = Path(weights).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"XLS-R weights are missing: {path}")
    encoder = WAV2VEC2_XLSR_300M.get_model(dl_kwargs={
        "model_dir": str(path.parent),
        "file_name": path.name,
        "weights_only": True,
    })
    return encoder.requires_grad_(False).eval()


@torch.no_grad()
def extract_xlsr(encoder: torch.nn.Module, waveform: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return native layer-18 vectors and the number of valid 10 ms CTC frames."""
    samples = waveform.numel()
    if waveform.ndim != 1 or waveform.dtype != torch.float32 or waveform.device.type != "cpu":
        raise ValueError("Expected one float32 CPU waveform at 16 kHz")
    if not WINDOW_SAMPLES <= samples <= MAX_SAMPLES or not torch.isfinite(waveform).all():
        raise ValueError(f"Expected {WINDOW_SAMPLES} to {MAX_SAMPLES} finite waveform samples")

    # Both frontends start with a 400-sample window. XLS-R advances by 20 ms.
    native_frames = 1 + (samples - WINDOW_SAMPLES) // XLSR_HOP_SAMPLES
    ctc_frames = 1 + (samples - WINDOW_SAMPLES) // HOP_SAMPLES
    # The bundle normalizes over the input tensor. Encode each excerpt by itself
    # so neither normalization nor attention can use padding from other excerpts.
    encoder.eval()
    layers, _ = encoder.extract_features(waveform.unsqueeze(0), num_layers=XLSR_LAYER)
    vectors = layers[-1].squeeze(0)
    if vectors.shape != (native_frames, XLSR_WIDTH) or not torch.isfinite(vectors).all():
        raise ValueError(f"Expected finite XLS-R features with shape [{native_frames}, {XLSR_WIDTH}]")
    return vectors, ctc_frames


def align_to_ctc_grid(projected: torch.Tensor, ctc_frames: int) -> torch.Tensor:
    """Interleave native vectors and half-step interpolations on the 10 ms grid."""
    if ctc_frames < 1 or projected.ndim != 2 or projected.shape[0] != (ctc_frames + 1) // 2:
        raise ValueError("Native XLS-R frames do not match the requested 10 ms length")
    # Both clocks have the same first center. The even CTC frames coincide
    # with native vectors, and the odd frames are midpoints except at the edge.
    midpoints = (projected[:-1] + projected[1:]) * 0.5
    odd_frames = torch.cat((midpoints, projected[-1:]), dim=0)
    interleaved = torch.stack((projected, odd_frames), dim=1).flatten(0, 1)
    return interleaved[:ctc_frames]
