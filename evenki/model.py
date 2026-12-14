"""Evenki framewise CTC logits, length-aware loss, and model checkpoint state."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from . import BLANK_ID, SYMBOLS
from .audio import MEL_BANDS
from .xlsr import XLSR_WIDTH, align_to_ctc_grid


CLASS_COUNT = len(SYMBOLS) + 1  # The phone inventory plus the CTC blank.


def _check_frame_lengths(frame_lengths: torch.Tensor, batch_size: int, frames: int) -> None:
    # Each excerpt needs a positive frame count within the padded time axis.
    if frame_lengths.shape != (batch_size,) or frame_lengths.dtype != torch.long:
        raise ValueError("Frame lengths must be one torch.long value per example")
    if batch_size == 0 or ((frame_lengths < 1) | (frame_lengths > frames)).any():
        raise ValueError("Expected a nonempty batch with frame lengths inside the time axis")


def _valid_frames(frame_lengths: torch.Tensor, frames: int, device: torch.device) -> torch.Tensor:
    # Compare every time index with each excerpt's length to build a [batch, time] mask.
    return torch.arange(frames, device=device) < frame_lengths.to(device).unsqueeze(1)


def _feature_mask(features: torch.Tensor, frame_lengths: torch.Tensor) -> torch.Tensor:
    # Validate the 40-channel feature grid and put its frame mask on the same device.
    if features.ndim != 3 or features.shape[-1] != MEL_BANDS or not features.is_floating_point():
        raise ValueError(f"Expected floating-point features with shape [batch, frames, {MEL_BANDS}]")
    batch_size, frames, _ = features.shape
    _check_frame_lengths(frame_lengths, batch_size, frames)
    return _valid_frames(frame_lengths, frames, features.device)


class LinearCTC(nn.Module):
    """Score the 42 classes from one 40-band frame at a time."""

    architecture = "linear"

    def __init__(self):
        # Apply the same learned 40-to-42 affine map at every frame.
        super().__init__()
        self.head = nn.Linear(MEL_BANDS, CLASS_COUNT)

    def forward(self, features: torch.Tensor, frame_lengths: torch.Tensor) -> torch.Tensor:
        # Clear padded inputs before scoring and clear the bias they acquire afterward.
        valid = _feature_mask(features, frame_lengths).unsqueeze(2)
        logits = self.head(features.masked_fill(~valid, 0.0))
        return logits.masked_fill(~valid, 0.0)


class _ResidualBlock(nn.Module):
    """Add a learned two-convolution correction on the same frame grid."""

    def __init__(self, dilation: int):
        # Padding by the dilation keeps the width-three convolutions aligned with the skip.
        super().__init__()
        self.first = nn.Conv1d(256, 256, 3, dilation=dilation, padding=dilation)
        self.second = nn.Conv1d(256, 256, 3, dilation=dilation, padding=dilation)

    def forward(self, hidden: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        # A convolution's bias and neighboring frames can activate padding.
        # Clear it before another kernel can feed those values into valid frames.
        correction = torch.relu(self.first(hidden)).masked_fill(~valid, 0.0)
        correction = self.second(correction)
        # Add the learned correction to the original activations before ReLU.
        return torch.relu(hidden + correction).masked_fill(~valid, 0.0)


class TemporalCNN(nn.Module):
    """Predict phone logits from a 33-frame acoustic receptive field."""

    architecture = "cnn"

    def __init__(self):
        super().__init__()
        # The stem mixes the 40 input channels into 256 channels over five frames.
        self.stem = nn.Conv1d(MEL_BANDS, 256, 5, padding=2)
        # Two width-three convolutions per block add 4 * (1 + 2 + 4) frames
        # to the stem's receptive field of five, giving 33 frames in total.
        self.blocks = nn.ModuleList(_ResidualBlock(dilation) for dilation in (1, 2, 4))
        # Score each frame from its contextual features using a width-one kernel.
        self.head = nn.Conv1d(256, CLASS_COUNT, 1)

    def forward(self, features: torch.Tensor, frame_lengths: torch.Tensor) -> torch.Tensor:
        # One [batch, 1, time] mask broadcasts across all convolution channels.
        valid = _feature_mask(features, frame_lengths).unsqueeze(1)
        # Conv1d expects channels before time. Unit stride preserves the frame grid.
        channels_first = features.transpose(1, 2).masked_fill(~valid, 0.0)
        hidden = torch.relu(self.stem(channels_first)).masked_fill(~valid, 0.0)
        for block in self.blocks:
            hidden = block(hidden, valid)
        logits = self.head(hidden).masked_fill(~valid, 0.0)
        # Return [batch, time, class] to match the linear head and decoder.
        return logits.transpose(1, 2)


class XLSRCTC(nn.Module):
    """Project native XLS-R vectors to 40 channels and score them with the same CNN."""

    architecture = "xlsr"

    def __init__(self):
        super().__init__()
        # Initialize the CNN first so the same seed matches the log-Mel backbone.
        self.cnn = TemporalCNN()
        self.projection = nn.Linear(XLSR_WIDTH, MEL_BANDS)

    def forward(self, features: torch.Tensor, frame_lengths: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != XLSR_WIDTH or not features.is_floating_point():
            raise ValueError(f"Expected floating-point XLS-R features with width {XLSR_WIDTH}")
        batch_size, padded_frames, _ = features.shape
        _check_frame_lengths(frame_lengths, batch_size, 2 * padded_frames)

        aligned = []
        for row, ctc_frames in zip(features, frame_lengths.tolist()):
            # Slice before projection and interpolation so the last valid vector
            # of a short excerpt is held at the edge instead of mixing with padding.
            native_frames = (ctc_frames + 1) // 2
            projected = self.projection(row[:native_frames])
            aligned.append(align_to_ctc_grid(projected, ctc_frames))
        return self.cnn(pad_sequence(aligned, batch_first=True), frame_lengths)


@dataclass(frozen=True)
class CTCLossResult:
    """Mean loss over feasible examples and the positions excluded by length."""

    # An all-infeasible batch returns None so the caller can skip the optimizer update.
    loss: torch.Tensor | None
    feasible_count: int
    infeasible_indices: tuple[int, ...]


def ctc_loss(
    logits: torch.Tensor, frame_lengths: torch.Tensor, targets: torch.Tensor,
    target_lengths: torch.Tensor,
) -> CTCLossResult:
    """Score feasible targets with PyTorch's per-target-length mean reduction."""
    # Check the logits and lengths before unpacking the concatenated target IDs.
    if logits.ndim != 3 or logits.shape[-1] != CLASS_COUNT or not logits.is_floating_point():
        raise ValueError(f"Expected floating-point logits with shape [batch, frames, {CLASS_COUNT}]")
    batch_size, frames, _ = logits.shape
    _check_frame_lengths(frame_lengths, batch_size, frames)
    if target_lengths.shape != (batch_size,) or target_lengths.dtype != torch.long:
        raise ValueError("Target lengths must be one torch.long value per example")
    if targets.ndim != 1 or targets.dtype != torch.long:
        raise ValueError("CTC targets must be a concatenated one-dimensional torch.long tensor")
    counts = target_lengths.tolist()
    if min(counts) < 0 or sum(counts) != targets.numel():
        raise ValueError("Target lengths must be nonnegative and sum to the target tensor size")
    if ((targets <= BLANK_ID) | (targets >= CLASS_COUNT)).any():
        raise ValueError(f"CTC targets must contain only phone IDs 1 through {CLASS_COUNT - 1}")

    # Each adjacent repeated phone needs a separating blank, so U phones with
    # R adjacent repeats need at least U + R valid frames.
    sequences = targets.split(counts)
    feasible, infeasible = [], []
    for index, (target, available) in enumerate(zip(sequences, frame_lengths.tolist())):
        repeats = int(target[1:].eq(target[:-1]).sum())
        if available < target.numel() + repeats:
            infeasible.append(index)
        else:
            feasible.append(index)
    if not feasible:
        return CTCLossResult(None, 0, tuple(infeasible))

    # Keep the same feasible row order for logits, lengths, and target sequences.
    input_lengths = frame_lengths[feasible]
    valid = _valid_frames(input_lengths, frames, logits.device).unsqueeze(2)
    selected_logits = logits[feasible].masked_fill(~valid, 0.0)
    # CTC takes log probabilities on the class axis in [time, batch, class] order.
    log_probs = selected_logits.log_softmax(dim=-1).transpose(0, 1)
    selected_targets = torch.cat([sequences[index] for index in feasible]).to(logits.device)
    # PyTorch divides each example's loss by its target length, floored at one,
    # then averages over the feasible examples.
    objective = nn.CTCLoss(blank=BLANK_ID, reduction="mean")
    loss = objective(log_probs, selected_targets, input_lengths, target_lengths[feasible])
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite CTC loss for a length-feasible batch. Check the logits.")
    return CTCLossResult(loss, len(feasible), tuple(infeasible))


# Map the architecture name in a checkpoint to the constructor used to reload it.
_MODEL_TYPES = {model.architecture: model for model in (LinearCTC, TemporalCNN, XLSRCTC)}


def build_model(architecture: str) -> LinearCTC | TemporalCNN | XLSRCTC:
    # Training and checkpoint reload use the same names for the two CTC heads.
    if not isinstance(architecture, str) or architecture not in _MODEL_TYPES:
        raise ValueError(f"Unknown model architecture: {architecture!r}")
    return _MODEL_TYPES[architecture]()


def model_checkpoint(model: LinearCTC | TemporalCNN | XLSRCTC) -> dict:
    """Capture a portable snapshot of the weights and ordered class inventory."""
    if not isinstance(model, (LinearCTC, TemporalCNN, XLSRCTC)):
        raise ValueError("Expected an Evenki CTC model")
    # CPU copies stay portable and keep later optimizer updates out of the snapshot.
    weights = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    return {
        "architecture": model.architecture,
        "blank_id": BLANK_ID,
        "symbols": list(SYMBOLS),
        "state_dict": weights,
    }


def model_from_checkpoint(checkpoint: Mapping[str, object]) -> LinearCTC | TemporalCNN | XLSRCTC:
    """Restore model weights after checking architecture and class IDs."""
    # Check that each output column will still refer to the same phone or blank.
    symbols = checkpoint.get("symbols")
    if (
        checkpoint.get("blank_id") != BLANK_ID
        or not isinstance(symbols, (list, tuple)) or tuple(symbols) != SYMBOLS
    ):
        raise ValueError("Checkpoint vocabulary does not match the Evenki CTC inventory")
    architecture = checkpoint.get("architecture")
    if not isinstance(architecture, str) or architecture not in _MODEL_TYPES:
        raise ValueError(f"Unknown checkpoint architecture: {architecture!r}")
    weights = checkpoint.get("state_dict")
    if not isinstance(weights, Mapping):
        raise ValueError("Checkpoint is missing the model state_dict")
    model = build_model(architecture)
    # Preserve the saved dtype while keeping the restored parameters independent.
    model.load_state_dict(deepcopy(dict(weights)), strict=True, assign=True)
    return model
