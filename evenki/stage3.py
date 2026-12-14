"""Replay five-second acquisitions and refit the qualified recognizer on development."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

import numpy as np
import scipy
import torch

from . import SAMPLE_RATE, SYMBOLS
from .checkpoint import load_checkpoint
from .data import ExcerptManifest, collate_examples, load_examples
from .model import XLSRCTC
from .prepare import PROJECT, sha256, write_json
from .ranking import (
    CLIP_FRAMES, acoustic_features, control_orders, diversity_gain, select_batch, uncertainty,
)
from .sequence import greedy_decode
from .stage2 import MANIFEST, PILOT_SEED, balanced_draw, check_run, seed_stats
from .xlsr import XLSR_WIDTH, extract_xlsr, load_encoder


AUDIO = PROJECT / "archive/data/audio"
WEIGHTS = PROJECT / "data/pretrained/wav2vec2_xlsr_300m.pth"
# Same inputs recorded by all three qualifying XLS-R fits.
MANIFEST_SHA256 = "b7b5d43a8ba1fe40e8d0c1134329d888c20106720b7e7bfba9d7c9b54207617d"
WEIGHTS_SHA256 = "2ad6f8ff9711c7acc72fbc6ffcdba6bc2582fba92c6b056d71de8a4ed77b6b22"
PILOT = PROJECT / "runs/stage2_qualification/pilot_3m"
SEEDS = (403, 404, 405)
POLICIES = ("random", "balanced", "hybrid", "diversity", "uncertainty")
CLIP_COUNTS = {3: 36, 5: 60, 10: 120, 20: 240}


def schedule(mode):
    """List the rounds after the shared starter, including any selection-only step."""
    if mode == "pilot":
        return [("hybrid", 5, True)]
    if mode not in ("targeted", "full"):
        raise ValueError("Choose pilot, targeted or full")
    rounds = []
    for policy in POLICIES:
        for minutes in (5, 10, 20):
            if mode == "targeted" and policy in ("diversity", "uncertainty") and minutes == 20:
                continue
            skip_fit = mode == "targeted" and policy == "diversity" and minutes == 5
            rounds.append((policy, minutes, not skip_fit))
    return rounds


def pilot_candidates(clip_speakers):
    """Recreate the 56 random Stage 3A clips using only public IDs and speakers."""
    excluded = set(balanced_draw(clip_speakers, 120, PILOT_SEED))
    groups = defaultdict(list)
    for key in sorted(clip_speakers):
        if key not in excluded:
            groups[clip_speakers[key]].append(key)
    rng = random.Random(300)
    sample = []
    for speaker in sorted(groups):
        sample.extend(rng.sample(groups[speaker], 4))
    return sorted(sample)


def cache_public_features(root, manifest, ids):
    """Encode each whole clip alone. Save and reload one float32 array in ID order."""
    encoder = load_encoder(WEIGHTS)
    shape = (len(ids), (CLIP_FRAMES + 1) // 2, XLSR_WIDTH)
    vectors = np.empty(shape, dtype=np.float32)
    positions = {key: i for i, key in enumerate(ids)}
    print(f"Encoding {len(ids)} public clips for ranking", flush=True)
    for clip, waveform in manifest.training_waveforms(ids):
        features, frames = extract_xlsr(encoder, waveform)
        if frames != CLIP_FRAMES or features.dtype != torch.float32:
            raise ValueError(f"Unexpected XLS-R grid or dtype for {clip.clip_id}")
        vectors[positions[clip.clip_id]] = features.numpy()
    del encoder
    np.save(root / "public.npy", vectors, allow_pickle=False)
    write_json(root / "public_ids.json", ids)
    del vectors
    saved_ids = json.loads((root / "public_ids.json").read_bytes())
    cache = np.load(root / "public.npy", allow_pickle=False)
    if saved_ids != ids or cache.shape != shape or cache.dtype != np.float32:
        raise ValueError("Public feature cache disagrees with the requested clips")
    return {key: torch.from_numpy(cache[i]) for i, key in enumerate(ids)}


@torch.inference_mode()
def score_candidates(checkpoint, candidates, cache, masks):
    """Use the previous head on fixed public vectors. The loader checks the encoder identity."""
    model, encoder = load_checkpoint(checkpoint, xlsr_weights=WEIGHTS)
    del encoder
    if not isinstance(model, XLSRCTC):
        raise ValueError("Ranking requires the qualified XLS-R recognizer")
    model.eval()
    lengths = torch.tensor([CLIP_FRAMES])
    scores = {}
    for key in candidates:
        logits = model(cache[key].unsqueeze(0), lengths)[0]
        scores[key] = uncertainty(logits, masks[key])
    return scores


def score_range(values):
    low, median, high = np.percentile(values, [0, 50, 100])
    return {"min": float(low), "median": float(median), "max": float(high)}


def rank_round(policy, selected, candidates, count, fractions, masks, cache, checkpoint):
    """Fix a complete acquisition order without access to supervised excerpts."""
    diagnostics = {"candidates": len(candidates)}
    scores = coverage = None
    if policy in ("uncertainty", "hybrid"):
        scores = score_candidates(checkpoint, candidates, cache, masks)
        for i, name in enumerate(("uncertainty", "mass", "nonblank_fraction")):
            diagnostics[name] = score_range([row[i] for row in scores.values()])
    if policy in ("diversity", "hybrid"):
        coverage = np.sum([fractions[key] for key in selected], axis=0)
        gains = diversity_gain(coverage, [fractions[key] for key in candidates])
        diagnostics["initial_diversity"] = score_range(gains)
    picks = select_batch(policy, candidates, count, fractions, coverage, scores)
    diagnostics["constant_uncertainty_picks"] = sum(bool(row["constant_uncertainty"]) for row in picks)
    return picks, diagnostics


def record_picks(root, clips, seed, policy, minutes, selected, picks, checkpoint):
    """Commit public decisions before revealing any labels for this round."""
    ids = selected + [row["clip_id"] for row in picks]
    if len(set(ids)) != len(ids) or len(ids) != CLIP_COUNTS[minutes] or not set(ids) <= clips.keys():
        raise ValueError("Repeated, ineligible or wrong number of acquisitions")
    columns = [
        "seed", "policy", "minutes", "rank_in_round", "cumulative_rank", "clip_id",
        "recording_id", "speaker_id", "start_seconds", "end_seconds", "speech_fraction",
        "checkpoint", "diversity", "diversity_pct", "uncertainty", "uncertainty_pct",
        "mass", "nonblank_fraction", "score", "constant_uncertainty",
    ]
    with (root / "acquisitions.csv").open("a", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        if output.tell() == 0:
            writer.writeheader()
        for rank, row in enumerate(picks, 1):
            clip = clips[row["clip_id"]]
            writer.writerow({
                **row, "seed": seed, "policy": policy, "minutes": minutes,
                "rank_in_round": rank, "cumulative_rank": len(selected) + rank,
                "recording_id": clip.recording_id, "speaker_id": clip.speaker_id,
                "start_seconds": clip.start_sample / SAMPLE_RATE,
                "end_seconds": clip.end_sample / SAMPLE_RATE,
                "speech_fraction": clip.speech_fraction, "checkpoint": checkpoint,
            })
    return ids


def exposure(manifest, clips, ids):
    """Count what the cumulative purchases yielded, including zero-label purchases."""
    rows = manifest.training_excerpts(ids)
    counts = Counter()
    speakers = defaultdict(set)
    samples = 0
    for row in rows:
        samples += row.end_sample - row.start_sample
        counts.update(row.phones)
        for phone in row.phones:
            speakers[phone].add(row.speaker_id)
    used = {row.clip_id for row in rows}
    return {
        "annotation_seconds": 5 * len(ids), "excerpts": len(rows),
        "usable_seconds": samples / SAMPLE_RATE, "phone_tokens": sum(counts.values()),
        "empty_clip_ids": [key for key in ids if key not in used],
        "clips_by_speaker": Counter(clips[key].speaker_id for key in ids),
        "clips_by_recording": Counter(clips[key].recording_id for key in ids),
        "phone_counts": {phone: counts[phone] for phone in SYMBOLS},
        "speakers_per_phone": {phone: len(speakers[phone]) for phone in SYMBOLS},
    }


def refit(directory, clip_list, seed, ids, manifest):
    """Run the unchanged Stage 2 command from scratch and verify the saved scores."""
    started = perf_counter()
    subprocess.run([
        sys.executable, "-B", "-u", "-m", "evenki.train", "--manifest", str(MANIFEST),
        "--train-clips", str(clip_list), "--model", "xlsr", "--xlsr-weights", str(WEIGHTS),
        "--seed", str(seed), "--epochs", "18", "--torch-threads", "2", "--run-dir", str(directory),
    ], cwd=PROJECT, check=True)
    wall = perf_counter() - started
    fit, history, config = check_run(directory, "xlsr", seed, ids, manifest.development_excerpts())
    fit["command_seconds"] = wall
    fit["training_seconds"] = sum(row["training_seconds"] for row in history)
    fit["validation_seconds"] = sum(row["validation_seconds"] for row in history)
    fit["optimizer_updates"] = sum(row["optimizer_updates"] for row in history)
    fit["training_excerpts"] = config["training_excerpts"]
    return fit


@torch.inference_mode()
def check_reload(directory, manifest):
    """Compare one reloaded prediction per development speaker to the pilot report."""
    model, encoder = load_checkpoint(directory / "best.pt", xlsr_weights=WEIGHTS)
    model.eval()
    saved = json.loads((directory / "development.json").read_bytes())["predictions"]
    first = {}
    development = manifest.development_excerpts()
    for i, row in enumerate(development):
        first.setdefault(row.speaker_id, i)
    indices = list(first.values())
    examples = load_examples([development[i] for i in indices], AUDIO, None, xlsr_encoder=encoder)
    batch = collate_examples(examples)
    predictions = greedy_decode(model(batch.features, batch.frame_lengths), batch.frame_lengths)
    for i, prediction in zip(indices, predictions):
        if list(prediction) != saved[i]["prediction"]:
            raise ValueError(f"Checkpoint reload changed prediction for {development[i].span_id}")
    return [development[i].span_id for i in indices]


def prepare_pool(root, manifest, mode, report):
    """The pilot uses the same acoustic clusters but encodes just 56 candidates."""
    if sha256(MANIFEST / "manifest.json") != MANIFEST_SHA256 or sha256(WEIGHTS) != WEIGHTS_SHA256:
        raise ValueError("Use the same ctc_v1 manifest and XLS-R weights as Stage 2")
    header = json.loads((MANIFEST / "manifest.json").read_bytes())
    if sha256(MANIFEST / "clips.csv") != header["output_sha256"]["clips.csv"]:
        raise ValueError("Training catalog does not match the manifest")
    for recording in manifest.eligible_train_recording_ids:
        if sha256(AUDIO / f"{recording}.wav") != header["inputs"]["wav_sha256"][recording]:
            raise ValueError(f"Unexpected audio for {recording}")
    ids = list(manifest.eligible_train_clip_ids)
    report["weights_sha256"] = WEIGHTS_SHA256
    started = perf_counter()
    fractions, masks = acoustic_features(manifest)
    if len(ids) != 1327 or int(masks.sum()) != 304_282:
        raise ValueError("Expected the frozen training pool and activity counts")
    report["clustering_seconds"] = perf_counter() - started
    candidates = ids
    if mode == "pilot":
        candidates = pilot_candidates(manifest.train_clip_speakers)
    started = perf_counter()
    cache = cache_public_features(root, manifest, candidates)
    report["public_cache_seconds"] = perf_counter() - started
    report["encoded_clips"] = len(cache)
    return dict(zip(ids, fractions)), dict(zip(ids, masks)), cache


def finish_round(root, manifest, clips, report, seed, policy, minutes, ids, diagnostics, train):
    """Save the selection, then reveal labels and optionally run a fresh fit."""
    name = f"{seed}_{policy}_{minutes}m"
    clip_list = root / f"{name}.txt"
    clip_list.write_text("\n".join(ids) + "\n", encoding="utf-8")
    entry = {"ranking": diagnostics, "exposure": exposure(manifest, clips, ids)}
    if train:
        fit = refit(root / name, clip_list, seed, ids, manifest)
        if fit["training_excerpts"] != entry["exposure"]["excerpts"]:
            raise ValueError("Training and exposure totals differ")
        entry["development"] = fit
    report["rounds"][name] = entry
    write_json(root / "replay.json", report)


def replay_seed(root, mode, seed, manifest, fractions, masks, cache, report):
    """Share one starter, then advance each policy using only its own preceding fit."""
    clips = {clip.clip_id: clip for clip in manifest.eligible_train_clips}
    controls = control_orders(manifest.train_clip_speakers, seed)
    starter = controls["balanced"][:36]
    starter_model = root / f"{seed}_shared_3m" / "best.pt"
    if mode == "pilot":
        config = json.loads((PILOT / "config.json").read_bytes())
        if config["selected_clip_ids"] != starter or config["settings"]["seed"] != seed:
            raise ValueError("Seed-402 starter does not match the saved pilot")
        starter_model = PILOT / "best.pt"

    first = [{"clip_id": key} for key in starter]
    record_picks(root, clips, seed, "shared", 3, [], first, None)
    finish_round(root, manifest, clips, report, seed, "shared", 3, starter, {}, mode != "pilot")

    for policy, minutes, train in schedule(mode):
        if minutes == 5:
            selected = starter
            previous = starter_model
        started = perf_counter()
        checkpoint = None
        if policy in controls:
            order = controls[policy]
            if order[:len(selected)] != selected:
                raise ValueError("Control changed its earlier selections")
            picks = [{"clip_id": key} for key in order[len(selected):CLIP_COUNTS[minutes]]]
            diagnostics = {"candidates": len(clips) - len(selected)}
        else:
            if policy in ("uncertainty", "hybrid"):
                checkpoint = previous
            candidates = sorted(set(cache) - set(selected))
            count = CLIP_COUNTS[minutes] - len(selected)
            picks, diagnostics = rank_round(
                policy, selected, candidates, count, fractions, masks, cache, checkpoint,
            )
        diagnostics["ranking_seconds"] = perf_counter() - started
        selected = record_picks(root, clips, seed, policy, minutes, selected, picks, checkpoint)
        finish_round(root, manifest, clips, report, seed, policy, minutes, selected, diagnostics, train)
        if train:
            previous = root / f"{seed}_{policy}_{minutes}m" / "best.pt"


def paired_contrast(rounds):
    """Report the signed ten-minute development contrast in percentage points."""
    differences = []
    for seed in SEEDS:
        hybrid = rounds[f"{seed}_hybrid_10m"]["development"]["uncommon"]
        balanced = rounds[f"{seed}_balanced_10m"]["development"]["uncommon"]
        differences.append(100 * (hybrid["macro_recall"] - balanced["macro_recall"]))
    return seed_stats(differences)


def run(root, mode):
    started = perf_counter()
    root = root.resolve()
    if root.is_relative_to(PROJECT / "archive") or root.is_relative_to(PROJECT / "data"):
        raise ValueError("Choose a fresh run directory outside the archive and data")
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    manifest = ExcerptManifest(MANIFEST)
    seeds = (PILOT_SEED,) if mode == "pilot" else SEEDS
    report = {"mode": mode, "seeds": seeds, "scipy": scipy.__version__, "rounds": {}}
    fractions, masks, cache = prepare_pool(root, manifest, mode, report)
    for seed in seeds:
        replay_seed(root, mode, seed, manifest, fractions, masks, cache, report)
    if mode == "pilot":
        reload_started = perf_counter()
        report["reload_matches"] = check_reload(root / "402_hybrid_5m", manifest)
        report["reload_seconds"] = perf_counter() - reload_started
    else:
        report["development_hybrid_minus_balanced_10m_pp"] = paired_contrast(report["rounds"])
    report["elapsed_seconds"] = perf_counter() - started
    write_json(root / "replay.json", report)
    print(f"Completed {mode} in {report['elapsed_seconds']:.1f} seconds. See {root / 'replay.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "targeted", "full"))
    parser.add_argument("root", type=Path, help="Fresh output directory")
    args = parser.parse_args()
    run(args.root, args.mode)
