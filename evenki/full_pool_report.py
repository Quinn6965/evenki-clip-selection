"""Reproduce the figures and excerpt comparisons for the two 18-epoch fits."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .prepare import PROJECT, write_json
from .sequence import align_phones


MEL_RUN = Path("runs/stage2_full_pool_cnn_e18")
XLSR_RUN = Path("runs/stage2_full_pool_xlsr_e18")
OUTPUT = Path("runs/stage2_full_pool_e18_comparison")
EDIT_FIELDS = ("substitutions", "deletions", "insertions")


def read_run(directory):
    return {
        name: json.loads((directory / f"{name}.json").read_bytes())
        for name in ("config", "history", "development", "summary")
    }


def summarize(run):
    """Count phone matches using the same edit alignment as the PER scorer."""
    report = run["development"]
    references = Counter()
    predictions = Counter()
    matches = Counter()
    exact_excerpts = 0
    empty_excerpts = 0
    long_a_to_short = 0
    for row in report["predictions"]:
        reference, prediction = row["reference"], row["prediction"]
        references.update(reference)
        predictions.update(prediction)
        exact_excerpts += reference == prediction
        empty_excerpts += not prediction
        for edit in align_phones(reference, prediction):
            if edit.operation == "match":
                matches[edit.reference] += 1
            elif edit.reference == "a:" and edit.prediction == "a":
                long_a_to_short += 1

    best = min(run["history"], key=lambda epoch: epoch["dev_per"])
    summary = run["summary"]
    if (
        best["epoch"] != summary["best_epoch"] or best["epoch"] != report["epoch"]
        or best["dev_per"] != summary["best_dev_per"] or best["dev_per"] != report["pooled"]["per"]
    ):
        raise ValueError("Saved development report does not match the best epoch")
    return {
        **summary,
        "pooled": report["pooled"],
        "per_speaker": report["per_speaker"],
        "exact_excerpts": exact_excerpts,
        "empty_excerpts": empty_excerpts,
        "reference_classes_with_no_predictions": sorted(references.keys() - predictions.keys()),
        "long_a": {"references": references["a:"], "matches": matches["a:"],
                   "substituted_with_short_a": long_a_to_short},
        "per_phone": {
            phone: {"references": count, "predictions": predictions[phone], "matches": matches[phone]}
            for phone, count in sorted(references.items())
        },
    }


def paired_rows(mel_rows, xlsr_rows):
    """Join predictions only when the saved excerpt identity and labels agree."""
    rows = []
    for mel, xlsr in zip(mel_rows, xlsr_rows, strict=True):
        for key in ("span_id", "speaker_id", "reference"):
            if mel[key] != xlsr[key]:
                raise ValueError(f"Development reports disagree on {key} for {mel['span_id']}")
        row = {
            "excerpt_id": mel["span_id"].rsplit("/", 1)[-1],
            "speaker_id": mel["speaker_id"],
            "reference": " ".join(mel["reference"]),
            "log_mel_prediction": " ".join(mel["prediction"]) or "[]",
            "xlsr_prediction": " ".join(xlsr["prediction"]) or "[]",
            "log_mel_per_percent": f"{100 * mel['per']:.2f}",
            "xlsr_per_percent": f"{100 * xlsr['per']:.2f}",
            "reference_phones": len(mel["reference"]),
        }
        for field in EDIT_FIELDS:
            row[f"log_mel_{field}"] = mel[field]
            row[f"xlsr_{field}"] = xlsr[field]
        row["span_id"] = mel["span_id"]
        rows.append(row)
    return rows


def plot_curves(path, mel, xlsr):
    """Show checkpoint PER and the two losses from saved epoch histories."""
    figure, (per_axis, loss_axis) = plt.subplots(1, 2, figsize=(11.4, 5.0))
    figure.subplots_adjust(left=0.08, right=0.97, top=0.74, bottom=0.15, wspace=0.31)
    figure.text(0.08, 0.91, "Evenki full-pool CNN comparison", fontsize=21, weight="bold", color="#16263d")
    figure.text(0.08, 0.835, "2,694 training excerpts  |  497 validation excerpts  |  Seed 398",
                fontsize=10.5, color="#536176")
    for label, run, color, marker in (
        ("Log-Mel", mel, "#1456a4", "o"),
        ("XLS-R", xlsr, "#b54516", "s"),
    ):
        history = run["history"]
        epochs = [row["epoch"] for row in history]
        per_axis.plot(epochs, [100 * row["dev_per"] for row in history],
                      label=label, color=color, marker=marker, markersize=3.5, linewidth=2)
        summary = run["summary"]
        per_axis.scatter(summary["best_epoch"], 100 * summary["best_dev_per"],
                         marker=marker, color=color, edgecolor="white", s=78, zorder=4)
        loss_axis.plot(epochs, [row["train_loss"] for row in history],
                       color=color, linewidth=1.9, linestyle="--", label=f"{label} train")
        loss_axis.plot(epochs, [row["dev_loss"] for row in history],
                       color=color, linewidth=2, label=f"{label} validation")
    per_axis.set_title("Validation phone error rate", loc="left", weight="bold")
    per_axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    per_axis.axhline(30, color="#7a889a", linestyle=":", label="30% target")
    per_axis.set_ylim(bottom=0)
    loss_axis.set_title("Mean CTC loss", loc="left", weight="bold")
    loss_axis.set_ylim(bottom=0)
    for axis in (per_axis, loss_axis):
        axis.set_xlabel("Epoch")
        axis.set_xticks([1, 3, 6, 9, 12, 15, 18])
        axis.grid(axis="y", color="#e8edf3")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=9)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Compare the saved Evenki full-pool diagnostics.")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Fresh directory for the report")
    output = parser.parse_args().output.resolve()
    if output.is_relative_to(PROJECT / "archive"):
        raise ValueError("Choose a report directory outside the read-only archive")
    mel = read_run(MEL_RUN)
    xlsr = read_run(XLSR_RUN)
    for key in ("selected_clip_ids", "input_fingerprints", "development_excerpts", "training_excerpts"):
        if mel["config"][key] != xlsr["config"][key]:
            raise ValueError(f"Full-pool runs disagree on {key}")
    for key in ("seed", "epochs", "batch_size", "optimizer_defaults", "decoder", "torch_threads"):
        if mel["config"]["settings"][key] != xlsr["config"]["settings"][key]:
            raise ValueError(f"Full-pool runs disagree on training setting {key}")

    mel_summary, xlsr_summary = summarize(mel), summarize(xlsr)
    rows = paired_rows(mel["development"]["predictions"], xlsr["development"]["predictions"])
    if len(rows) != 497:
        raise ValueError(f"Expected 497 paired development excerpts, found {len(rows)}")

    output.mkdir()
    write_json(output / "comparison.json", {"log_mel": mel_summary, "xlsr": xlsr_summary})
    with (output / "validation_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_curves(output / "learning_curves.png", mel, xlsr)
    print(f"Saved {len(rows)} paired comparisons to {output}")


if __name__ == "__main__":
    main()
