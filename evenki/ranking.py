"""Choose five-second training clips from public audio and the preceding CTC model."""

from collections import defaultdict
import random

import numpy as np
from scipy.cluster.vq import kmeans2, vq
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import torch

from . import BLANK_ID, SYMBOLS
from .audio import HOP_SAMPLES, MAX_SAMPLES, MEL_BANDS, WINDOW_SAMPLES, log_mel
from .data import MIN_BAND_STD
from .stage2 import balanced_draw


CLIP_FRAMES = 1 + (MAX_SAMPLES - WINDOW_SAMPLES) // HOP_SAMPLES
ACTIVE_DBFS = -45
CLUSTERS = 32
SAMPLE_FRAMES = 12_000
CLUSTER_SEED = 300


def control_orders(clip_speakers, seed):
    """Both controls buy the same 36 clips before their sampling rules diverge."""
    balanced = balanced_draw(clip_speakers, 240, seed)
    starter = balanced[:36]
    remaining = sorted(set(clip_speakers) - set(starter))
    rng = random.Random(1000 + seed)
    return {"balanced": balanced, "random": starter + rng.sample(remaining, 204)}


def active_mask(waveform):
    """Test the unweighted 25 ms RMS on the original 16 kHz clip, before XLS-R."""
    if waveform.shape != (MAX_SAMPLES,) or not torch.isfinite(waveform).all():
        raise ValueError(f"Expected a whole clip with {MAX_SAMPLES} finite samples")
    frames = waveform.unfold(0, WINDOW_SAMPLES, HOP_SAMPLES)
    # Squaring the amplitude threshold 10^(dBFS/20) gives this power threshold.
    return frames.square().mean(dim=1) >= 10 ** (ACTIVE_DBFS / 10)


def acoustic_features(manifest):
    """Return per-clip cluster fractions and activity masks in sorted training-ID order."""
    clips = manifest.eligible_train_clips
    positions = {clip.clip_id: i for i, clip in enumerate(clips)}
    features = torch.zeros(len(clips), CLIP_FRAMES, MEL_BANDS, dtype=torch.float32)
    masks = torch.zeros(len(clips), CLIP_FRAMES, dtype=torch.bool)
    by_recording = defaultdict(list)
    for clip, waveform in manifest.training_waveforms(list(positions)):
        row = positions[clip.clip_id]
        mask = active_mask(waveform)
        count = int(mask.sum())
        if not count or clip.speech_fraction is None or count != round(CLIP_FRAMES * clip.speech_fraction):
            raise ValueError(f"Activity disagrees with the public catalog for {clip.clip_id}")
        masks[row] = mask
        features[row] = log_mel(waveform)
        by_recording[clip.recording_id].append(row)

    # Only the diversity calculation uses recording-specific scales. Include
    # quiet frames in these statistics, then cluster only the active frames.
    for rows in by_recording.values():
        frames = features[rows].reshape(-1, MEL_BANDS).double()
        mean = frames.mean(dim=0).float()
        std = frames.std(dim=0, correction=0).clamp_min(MIN_BAND_STD).float()
        features[rows] = (features[rows] - mean) / std

    # Indexing both leading axes by the mask preserves clip-ID then frame order.
    active = features[masks].numpy()
    if len(active) < SAMPLE_FRAMES or not np.isfinite(active).all():
        raise ValueError(f"Clustering needs at least {SAMPLE_FRAMES} finite active frames")
    rng = np.random.default_rng(CLUSTER_SEED)
    sample = rng.choice(len(active), size=SAMPLE_FRAMES, replace=False)
    with threadpool_limits(limits=1, user_api="blas"):
        centers, _ = kmeans2(
            active[sample], CLUSTERS, iter=15, minit="++", seed=CLUSTER_SEED, missing="raise",
        )
        groups, _ = vq(active, centers)

    # Each clip contributes one unit of coverage regardless of active duration.
    fractions = np.zeros((len(clips), CLUSTERS), dtype=np.float64)
    start = 0
    for row, count in enumerate(masks.sum(dim=1).tolist()):
        end = start + count
        fractions[row] = np.bincount(groups[start:end], minlength=CLUSTERS) / count
        start = end
    if not np.isfinite(fractions).all() or not np.allclose(fractions.sum(axis=1), 1):
        raise ValueError("Every eligible clip needs finite cluster fractions summing to one")
    return fractions, masks


@torch.inference_mode()
def uncertainty(logits, mask):
    """Return mean mass-weighted phone entropy in nats, mass and nonblank argmax rate."""
    if logits.ndim != 2 or logits.shape[1] != len(SYMBOLS) + 1 or not torch.isfinite(logits).all():
        raise ValueError("Expected finite CTC logits with shape [frames, 42]")
    if mask.dtype != torch.bool or mask.shape != (len(logits),) or not mask.any():
        raise ValueError("Expected a matching boolean mask with at least one active frame")
    active = logits[mask]
    # Sum phone probabilities directly to avoid subtracting a near-one blank.
    mass = active.softmax(dim=1)[:, 1:].sum(dim=1)
    log_q = active[:, 1:].log_softmax(dim=1)
    entropy = -(log_q.exp() * log_q).sum(dim=1)
    nonblank = active.argmax(dim=1) != BLANK_ID
    return (mass * entropy).mean().item(), mass.mean().item(), nonblank.float().mean().item()


def percentiles(values):
    """Map average ranks to [0, 1], giving a constant component zero weight."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Percentiles require a nonempty vector of finite scores")
    if values.min() == values.max():
        return np.zeros_like(values)
    return (rankdata(values, method="average") - 1) / (len(values) - 1)


def diversity_gain(coverage, fractions):
    """Gain in summed square-root coverage from adding each candidate separately."""
    coverage = np.asarray(coverage, dtype=np.float64)
    fractions = np.asarray(fractions, dtype=np.float64)
    if coverage.ndim != 1 or fractions.ndim != 2 or fractions.shape[1] != len(coverage):
        raise ValueError("Expected one coverage value per column of the clip fractions")
    if not np.isfinite(coverage).all() or not np.isfinite(fractions).all():
        raise ValueError("Coverage and clip fractions must be finite")
    if (coverage < 0).any() or (fractions < 0).any():
        raise ValueError("Coverage and clip fractions cannot be negative")
    gain = np.sqrt(1 + coverage + fractions) - np.sqrt(1 + coverage)
    return gain.sum(axis=1)


def select_batch(policy, candidates, count, fractions, coverage, scores):
    """Pick greedily, updating coverage after each pick but keeping CTC scores fixed."""
    if policy not in ("diversity", "uncertainty", "hybrid"):
        raise ValueError(f"Unknown acoustic policy: {policy!r}")
    remaining = sorted(candidates)
    if len(set(remaining)) != len(remaining) or not 0 <= count <= len(remaining):
        raise ValueError("Need distinct candidate IDs and a count within the remaining pool")

    selected = []
    for _ in range(count):
        # Re-rank both components among the candidates still available at this pick.
        diversity = diversity_pct = None
        uncertainty_pct = constant_uncertainty = None
        if policy != "uncertainty":
            diversity = diversity_gain(coverage, [fractions[key] for key in remaining])
            diversity_pct = percentiles(diversity)
        if policy != "diversity":
            raw = np.array([scores[key][0] for key in remaining])
            constant_uncertainty = bool(raw.min() == raw.max())
            uncertainty_pct = percentiles(raw)

        if policy == "uncertainty":
            values = uncertainty_pct
        elif policy == "diversity" or constant_uncertainty:
            values = diversity_pct
        else:
            values = (diversity_pct + uncertainty_pct) / 2

        # Average ranks are half-integers. In units of 1 / (4(n-1)), even
        # the hybrid scores are integers. Remove floating-point roundoff so
        # argmax takes the first (smallest ID) among mathematically tied clips.
        units = np.rint(values * (4 * (len(remaining) - 1)))
        winner = int(np.argmax(units))
        clip_id = remaining.pop(winner)
        u = mass = nonblank = None
        if policy != "diversity":
            u, mass, nonblank = scores[clip_id]
        selected.append({
            "clip_id": clip_id,
            "diversity": None if diversity is None else float(diversity[winner]),
            "diversity_pct": None if diversity_pct is None else float(diversity_pct[winner]),
            "uncertainty": u,
            "uncertainty_pct": None if uncertainty_pct is None else float(uncertainty_pct[winner]),
            "mass": mass, "nonblank_fraction": nonblank,
            "score": float(values[winner]), "constant_uncertainty": constant_uncertainty,
        })
        if policy != "uncertainty":
            coverage = coverage + fractions[clip_id]
    return selected
