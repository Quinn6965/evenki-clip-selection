# Train one Evenki CTC model on an explicit clip selection and score development.

import argparse
import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchaudio
from torch.utils.data import DataLoader

from . import CLIP_MS
from .audio import frontend_settings
from .checkpoint import checkpoint_payload
from .data import Batch, ExcerptManifest, collate_examples, load_examples
from .model import CTCLossResult, build_model, ctc_loss
from .prepare import PROJECT, sha256, write_json
from .sequence import greedy_decode, score_predictions
from .xlsr import load_encoder, xlsr_frontend_settings


BATCH_SIZE = 8
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.01


@dataclass
class _LossTotals:
    weighted_sum: float = 0.0
    feasible: int = 0
    infeasible: int = 0
    updates: int = 0

    def add(self, result: CTCLossResult) -> None:
        # Undo the batch mean so each feasible excerpt has equal weight for the epoch.
        if result.loss is not None:
            self.weighted_sum += result.loss.item() * result.feasible_count
        self.feasible += result.feasible_count
        self.infeasible += len(result.infeasible_indices)

    @property
    def mean(self) -> float | None:
        # A split with zero feasible targets has no CTC loss to report.
        return self.weighted_sum / self.feasible if self.feasible else None


def _batch_objective(model: torch.nn.Module, batch: Batch) -> tuple[torch.Tensor, CTCLossResult]:
    # Keep the full logits so development decoding also sees loss-excluded rows.
    logits = model(batch.features, batch.frame_lengths)
    result = ctc_loss(logits, batch.frame_lengths, batch.targets, batch.target_lengths)
    return logits, result


def _train_epoch(
    model: torch.nn.Module, batches: DataLoader, optimizer: torch.optim.Optimizer,
) -> _LossTotals:
    # Follow the course's minibatch loop, skipping the update if CTC has no feasible rows.
    model.train()
    totals = _LossTotals()
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        _, result = _batch_objective(model, batch)
        if result.loss is not None:
            result.loss.backward()
            optimizer.step()
            totals.updates += 1
        totals.add(result)
    if totals.feasible == 0:
        raise ValueError("The selected training clips contain no CTC-feasible excerpts")
    return totals


@torch.inference_mode()
def _evaluate(model: torch.nn.Module, batches: DataLoader) -> tuple[_LossTotals, dict]:
    # Loss uses feasible rows. PER covers every development reference in manifest order.
    model.eval()
    totals = _LossTotals()
    excerpts, predictions = [], []
    for batch in batches:
        logits, result = _batch_objective(model, batch)
        totals.add(result)
        excerpts.extend(batch.excerpts)
        predictions.extend(greedy_decode(logits, batch.frame_lengths))
    return totals, score_predictions(excerpts, predictions)


def _manifest_inputs(directory: Path) -> tuple[dict, dict]:
    # Validate the files read in full here. The training label table is read by selected ranges.
    contents = (directory / "manifest.json").read_bytes()
    header = json.loads(contents)
    if not isinstance(header, dict):
        raise ValueError(f"Expected a JSON object in {directory / 'manifest.json'}")
    expected = header.get("output_sha256", {})
    observed = {}
    for name in ("clips.csv", "references/train_index.json", "references/dev.jsonl"):
        observed[name] = sha256(directory / name)
        if observed[name] != expected.get(name):
            raise ValueError(f"Missing or incorrect SHA-256 for {directory / name}. Rebuild the manifest.")

    pinned_frontend = header.get("inputs", {}).get("frontend", {})
    # The ctc_v1 archive omits these five settings recorded by the checkpoint.
    checkpoint_only = {"f_min", "f_max", "mel_norm", "minimum_samples", "maximum_samples"}
    for key, value in frontend_settings().items():
        if key in checkpoint_only and key not in pinned_frontend:
            continue
        if pinned_frontend.get(key) != value:
            raise ValueError(f"Missing or incompatible manifest frontend setting {key!r}")
    return header, {
        "manifest_sha256": hashlib.sha256(contents).hexdigest(),
        "verified_manifest_files_sha256": observed,
        "pinned_manifest_files_sha256": expected,
        "pinned_source_inputs": header.get("inputs", {}),
    }


def _wav_fingerprints(audio_dir: Path, recording_ids: set[str], expected: dict) -> dict[str, str]:
    # Verify the audio used for normalization or development against the manifest pins.
    observed = {}
    for recording_id in sorted(recording_ids):
        path = audio_dir / f"{recording_id}.wav"
        observed[recording_id] = sha256(path)
        if observed[recording_id] != expected.get(recording_id):
            raise ValueError(f"Missing or incorrect WAV SHA-256 for {path}. Check the manifest and release.")
    return observed


def _run(args: argparse.Namespace) -> None:
    # Existing directories identify prior runs, including interrupted ones.
    started = perf_counter()
    run_dir = args.run_dir.resolve()
    if run_dir.is_relative_to(PROJECT / "archive"):
        raise ValueError("Choose a run directory outside the read-only archive")
    if run_dir.exists():
        raise FileExistsError(f"Choose a fresh run directory; already exists: {run_dir}")
    if args.epochs < 1 or args.torch_threads < 1 or not 0 <= args.seed < 2**63:
        raise ValueError("Use positive epochs and Torch thread counts and a seed from 0 to 2**63 - 1")
    if args.model == "xlsr" and args.xlsr_weights is None:
        raise ValueError("Supply --xlsr-weights with the local XLS-R 300M weight file")
    if args.model != "xlsr" and args.xlsr_weights is not None:
        raise ValueError("--xlsr-weights applies to --model xlsr")

    xlsr_frontend = None
    if args.xlsr_weights is not None:
        xlsr_frontend = xlsr_frontend_settings(sha256(args.xlsr_weights))

    clip_list = args.train_clips.read_bytes()
    clip_ids = [line.strip() for line in clip_list.decode("utf-8-sig").splitlines() if line.strip()]
    if not clip_ids:
        raise ValueError("List at least one eligible clip ID in --train-clips (one ID per line)")
    header, fingerprints = _manifest_inputs(args.manifest)
    fingerprints["train_clips_sha256"] = hashlib.sha256(clip_list).hexdigest()
    manifest = ExcerptManifest(args.manifest)
    train_rows = manifest.training_excerpts(clip_ids)
    if not train_rows:
        raise ValueError("The selected training clips have no labeled excerpts")
    dev_rows = manifest.development_excerpts()
    if not dev_rows:
        raise ValueError("The manifest has no development references to score")

    # Fingerprint the labels returned by the selected ranges and the WAVs used by this run.
    selected_rows = json.dumps([asdict(row) for row in train_rows], sort_keys=True).encode("utf-8")
    fingerprints["selected_references_sha256"] = hashlib.sha256(selected_rows).hexdigest()
    recordings = {row.recording_id for row in train_rows + dev_rows}
    if xlsr_frontend is None:
        recordings.update(manifest.eligible_train_recording_ids)
    pinned_wavs = header.get("inputs", {}).get("wav_sha256", {})
    fingerprints["used_wav_sha256"] = _wav_fingerprints(args.audio_dir, recordings, pinned_wavs)

    # Seed model initialization and minibatch shuffling independently on the course CPU.
    torch.set_num_threads(args.torch_threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    shuffle = torch.Generator().manual_seed(args.seed)
    model = build_model(args.model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    run_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "manifest_version": header["version"],
        "manifest_dir": str(args.manifest.resolve()),
        "audio_dir": str(args.audio_dir.resolve()),
        "train_clips_path": str(args.train_clips.resolve()),
        "selected_clip_ids": clip_ids,
        "annotation_seconds": len(clip_ids) * CLIP_MS // 1_000,
        "training_excerpts": len(train_rows),
        "development_excerpts": len(dev_rows),
        "input_fingerprints": fingerprints,
        "software": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "torchaudio": str(torchaudio.__version__),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "settings": {
            "model": args.model,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": BATCH_SIZE,
            "optimizer": "AdamW",
            "optimizer_defaults": optimizer.defaults,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "device": "cpu",
            "torch_threads": args.torch_threads,
            "deterministic_algorithms": True,
            "ctc_reduction": "mean_over_feasible_normalized_by_target_length",
            "decoder": "greedy_ctc",
            "frontend": frontend_settings() if xlsr_frontend is None else xlsr_frontend,
        },
    }
    if args.xlsr_weights is not None:
        config["xlsr_weights_path"] = str(args.xlsr_weights.resolve())
    write_json(run_dir / "config.json", config)

    # Materialize both feature sets once. The XLS-R encoder is only needed during setup.
    features_started = perf_counter()
    if xlsr_frontend is None:
        normalization = manifest.fit_normalization(args.audio_dir)
        train_examples = load_examples(train_rows, args.audio_dir, normalization)
        dev_examples = load_examples(dev_rows, args.audio_dir, normalization)
    else:
        normalization = None
        encoder = load_encoder(args.xlsr_weights)
        print(f"Extracting frozen XLS-R features for {len(train_rows):,} training excerpts", flush=True)
        train_examples = load_examples(train_rows, args.audio_dir, None, xlsr_encoder=encoder)
        print(f"Extracting frozen XLS-R features for {len(dev_rows):,} development excerpts", flush=True)
        dev_examples = load_examples(dev_rows, args.audio_dir, None, xlsr_encoder=encoder)
        del encoder
    feature_seconds = perf_counter() - features_started
    train_batches = DataLoader(
        train_examples, batch_size=BATCH_SIZE, shuffle=True, generator=shuffle,
        collate_fn=collate_examples,
    )
    dev_batches = DataLoader(dev_examples, batch_size=BATCH_SIZE, collate_fn=collate_examples)
    setup_seconds = perf_counter() - started

    best_per = float("inf")
    best_checkpoint, best_report = None, None
    history = []
    for epoch in range(1, args.epochs + 1):
        epoch_started = perf_counter()
        training = _train_epoch(model, train_batches, optimizer)
        validation_started = perf_counter()
        development, report = _evaluate(model, dev_batches)
        validation_seconds = perf_counter() - validation_started
        per = report["pooled"]["per"]
        entry = {
            "epoch": epoch,
            "train_loss": training.mean,
            "train_feasible": training.feasible,
            "train_infeasible": training.infeasible,
            "optimizer_updates": training.updates,
            "training_seconds": validation_started - epoch_started,
            "validation_seconds": validation_seconds,
            "dev_loss": development.mean,
            "dev_feasible": development.feasible,
            "dev_infeasible": development.infeasible,
            "dev_per": per,
            "seconds": perf_counter() - epoch_started,
        }
        history.append(entry)
        # An interrupted write should leave the previous completed epoch's history readable.
        pending_history = run_dir / "history.json.tmp"
        write_json(pending_history, history)
        pending_history.replace(run_dir / "history.json")

        # A strict improvement retains the earliest checkpoint when PER ties.
        if per < best_per:
            best_per = per
            best_checkpoint = checkpoint_payload(model, normalization, xlsr_frontend=xlsr_frontend)
            best_checkpoint["epoch"] = epoch
            best_report = {**report, "epoch": epoch}
        dev_loss = f"{entry['dev_loss']:.6f}" if entry["dev_loss"] is not None else "unavailable"
        print(f"Epoch {epoch}: train loss {training.mean:.6f}, dev loss {dev_loss}, "
              f"dev PER {per:.2%}", flush=True)

    # Write the summary last so it marks a run with a matching checkpoint and score report.
    torch.save(best_checkpoint, run_dir / "best.pt")
    write_json(run_dir / "development.json", best_report)
    write_json(run_dir / "summary.json", {
        "best_epoch": best_checkpoint["epoch"],
        "best_dev_per": best_per,
        "feature_seconds": feature_seconds,
        "data_setup_seconds": setup_seconds,
        "runtime_seconds": perf_counter() - started,
    })


def main() -> None:
    # Keep the manifest, explicit selection, and output directory visible in the command.
    parser = argparse.ArgumentParser(description="Train and score an Evenki CTC recognizer.")
    parser.add_argument("--manifest", type=Path, required=True, help="Directory of the manifest version")
    parser.add_argument("--train-clips", type=Path, required=True, help="UTF-8 file with one clip ID per line")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--model", choices=("linear", "cnn", "xlsr"), required=True)
    parser.add_argument("--xlsr-weights", type=Path, help="Local XLS-R 300M weights for --model xlsr")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--run-dir", type=Path, required=True, help="Fresh directory for run outputs")
    parser.add_argument("--audio-dir", type=Path, default=PROJECT / "archive/data/audio")
    parser.add_argument("--torch-threads", type=int, default=2)
    args = parser.parse_args()
    try:
        _run(args)
    except (OSError, ValueError, KeyError, RuntimeError, FloatingPointError) as error:
        parser.exit(1, f"Training failed: {error}\n")


if __name__ == "__main__":
    main()
