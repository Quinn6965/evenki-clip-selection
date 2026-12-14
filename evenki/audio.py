# Decode Evenki recordings and compute unnormalized log-Mel features for one
# excerpt. Training and transcription use the same 16 kHz clock and filter bank.

import wave
from operator import index
from pathlib import Path

import numpy as np
import torch
import torchaudio

from . import CLIP_MS, SAMPLE_RATE


WINDOW_SAMPLES = 400  # 25 ms at 16 kHz
HOP_SAMPLES = 160     # 10 ms between consecutive window starts
MEL_BANDS = 40
POWER_FLOOR = 1e-10
MAX_SAMPLES = SAMPLE_RATE * CLIP_MS // 1_000
RESAMPLE_METHOD = "sinc_interp_hann"
RESAMPLE_WIDTH = 6
RESAMPLE_ROLLOFF = 0.99
MEL_SCALE = "htk"
MEL_POWER = 2.0

# Every excerpt uses the same periodic Hann window and HTK Mel filters.
_MEL_TRANSFORM = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=WINDOW_SAMPLES,
    win_length=WINDOW_SAMPLES,
    hop_length=HOP_SAMPLES,
    window_fn=torch.hann_window,
    wkwargs={"periodic": True},
    center=False,
    power=MEL_POWER,
    n_mels=MEL_BANDS,
    f_min=0.0,
    f_max=SAMPLE_RATE / 2,
    norm=None,
    mel_scale=MEL_SCALE,
).float()


def frontend_settings() -> dict:
    """Describe the fixed PCM-to-log-Mel recipe stored in each checkpoint."""
    # Compare these settings at reload so the checkpoint uses the training frontend.
    return {
        "version": 1,
        "sample_rate": SAMPLE_RATE,
        "n_fft": WINDOW_SAMPLES,
        "window_samples": WINDOW_SAMPLES,
        "hop_samples": HOP_SAMPLES,
        "center": False,
        "window": "periodic Hann",
        "mel_bands": MEL_BANDS,
        "mel_scale": MEL_SCALE.upper(),
        "mel_norm": None,
        "f_min": 0.0,
        "f_max": SAMPLE_RATE / 2,
        "power": MEL_POWER,
        "log": "natural",
        "power_floor": POWER_FLOOR,
        "resampling": (
            f"torchaudio {RESAMPLE_METHOD}, width {RESAMPLE_WIDTH}, "
            f"rolloff {RESAMPLE_ROLLOFF}, recording-level"
        ),
        "mixdown": "arithmetic channel mean on normalized float32 PCM",
        "clip_seconds": CLIP_MS // 1_000,
        "include_tail": False,
        "minimum_samples": WINDOW_SAMPLES,
        "maximum_samples": MAX_SAMPLES,
    }


# Integer PCM represents amplitude relative to full scale. Eight-bit WAVs use
# unsigned values centered at 128. Wider WAVs use signed two's complement.
def _decode_pcm(payload: bytes, width: int) -> np.ndarray:
    if width == 1:
        unsigned = np.frombuffer(payload, dtype=np.uint8)
        return (unsigned.astype(np.float32) - 128.0) / 128.0
    if width == 3:
        # NumPy has no 24-bit integer type. Placing the three bytes in the high
        # bytes of a signed 32-bit value preserves sign and relative amplitude.
        packed = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((len(packed), 4), dtype=np.uint8)
        padded[:, 1:] = packed
        integers = padded.view("<i4").ravel()
    elif width in (2, 4):
        integers = np.frombuffer(payload, dtype=f"<i{width}")
    else:
        raise ValueError(f"Unsupported PCM width: {width} bytes per sample")
    full_scale = 2 ** (8 * integers.itemsize - 1)
    return integers.astype(np.float32) / float(full_scale)


# Return the complete recording as a mono float32 CPU tensor. Resampling before
# cutting gives adjacent excerpts the same time base and surrounding filter context.
def load_recording(path: str | Path) -> torch.Tensor:
    try:
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            rate = wav.getframerate()
            frames = wav.getnframes()
            if rate <= 0 or frames <= 0:
                raise ValueError(f"Expected a nonempty WAV with a positive sample rate: {path}")
            # One extra frame also detects a data chunk ending in a partial frame.
            payload = wav.readframes(frames + 1)
    except (wave.Error, EOFError) as error:
        raise ValueError(f"Cannot decode {path} as an integer PCM WAV: {error}") from error

    if len(payload) != frames * channels * width:
        raise ValueError(f"Truncated or incomplete PCM frames in {path}")
    samples = _decode_pcm(payload, width)
    if channels > 1:
        samples = samples.reshape(frames, channels).mean(axis=1)
    recording = torch.from_numpy(samples)
    if rate != SAMPLE_RATE:
        recording = torchaudio.functional.resample(
            recording, rate, SAMPLE_RATE,
            resampling_method=RESAMPLE_METHOD, lowpass_filter_width=RESAMPLE_WIDTH,
            rolloff=RESAMPLE_ROLLOFF,
        )
    return recording


# The fixed frontend runs on mono float32 samples on the CPU.
def _check_waveform(waveform: torch.Tensor) -> None:
    if waveform.ndim != 1 or waveform.dtype != torch.float32 or waveform.device.type != "cpu":
        raise ValueError("Expected a one-dimensional float32 CPU waveform at 16 kHz")


# One full window is required. The upper limit is the five-second annotation unit.
def _check_excerpt_length(length: int) -> None:
    if not WINDOW_SAMPLES <= length <= MAX_SAMPLES:
        raise ValueError(f"Expected {WINDOW_SAMPLES} to {MAX_SAMPLES} samples, got {length}")


# Return a view of [start_sample, end_sample) on the resampled recording.
# Explicit checks prevent Python slicing from silently clipping an invalid bound.
def slice_excerpt(recording: torch.Tensor, start_sample: int, end_sample: int) -> torch.Tensor:
    _check_waveform(recording)
    start, end = index(start_sample), index(end_sample)
    if not 0 <= start < end <= recording.numel():
        raise ValueError(f"Invalid excerpt [{start}, {end}) for {recording.numel()} samples")
    _check_excerpt_length(end - start)
    return recording[start:end]


# Return [frames, 40] natural-log powers. With no padding, N samples contain
# 1 + (N - 400) // 160 complete frames. Flooring power keeps silence finite.
def log_mel(excerpt: torch.Tensor) -> torch.Tensor:
    _check_waveform(excerpt)
    _check_excerpt_length(excerpt.numel())
    if not torch.isfinite(excerpt).all():
        raise ValueError("Excerpt contains non-finite samples")
    power = _MEL_TRANSFORM(excerpt)
    return power.clamp_min(POWER_FLOOR).log().T.contiguous()
