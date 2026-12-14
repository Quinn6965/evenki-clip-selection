# Decode one PCM WAV excerpt using the frontend, scale, and model in a checkpoint.

import argparse
import json
from pathlib import Path

import torch

from .audio import load_recording, log_mel
from .checkpoint import load_checkpoint
from .model import XLSRCTC
from .sequence import greedy_decode
from .xlsr import extract_xlsr


def transcribe(
    wav_path: str | Path, checkpoint_path: str | Path, *, xlsr_weights: str | Path | None = None,
) -> tuple[str, ...]:
    """Return the greedy sequence of X-SAMPA phones for one PCM WAV excerpt."""
    model, frontend = load_checkpoint(checkpoint_path, xlsr_weights=xlsr_weights)
    # Apply the same excerpt-level feature recipe used during training.
    try:
        waveform = load_recording(wav_path)
        if isinstance(model, XLSRCTC):
            features, ctc_frames = extract_xlsr(frontend, waveform)
        else:
            features = frontend.apply(log_mel(waveform))
            ctc_frames = features.shape[0]
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot use WAV {wav_path}: {error}") from error
    features = features.to(dtype=next(model.parameters()).dtype)
    frame_lengths = torch.tensor([ctc_frames], dtype=torch.long)
    model.eval()
    with torch.inference_mode():
        logits = model(features.unsqueeze(0), frame_lengths)
        predictions = greedy_decode(logits, frame_lengths)
    return predictions[0]


def main() -> None:
    # Keep stdout as a single JSON array so other tools can parse it directly.
    parser = argparse.ArgumentParser(description="Transcribe a PCM WAV excerpt into X-SAMPA phones.")
    parser.add_argument("--wav", type=Path, required=True, help="PCM WAV excerpt of 25 ms to 5 seconds")
    parser.add_argument("--checkpoint", type=Path, required=True, help="trained Evenki checkpoint")
    parser.add_argument("--xlsr-weights", type=Path, help="Local encoder weights for an XLS-R checkpoint")
    args = parser.parse_args()
    try:
        phones = transcribe(args.wav, args.checkpoint, xlsr_weights=args.xlsr_weights)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Transcription failed: {error}\n")
    print(json.dumps(phones))


if __name__ == "__main__":
    main()
