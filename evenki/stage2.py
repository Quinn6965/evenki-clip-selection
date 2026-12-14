"""Check the nine saved qualification fits and, after a pass, the balanced pilot."""

import argparse
from collections import Counter, defaultdict
from math import ceil, isfinite
from pathlib import Path
import random
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .data import ExcerptManifest
from .full_pool_report import read_run, summarize
from .prepare import PROJECT, sha256, write_json
from .sequence import UNCOMMON_PHONES, score_predictions, uncommon_recall


MANIFEST = PROJECT / "data/ctc_v1"
SEEDS = (399, 400, 401)
MODELS = ("linear", "cnn", "xlsr")
PILOT_SEED = 402


def uncommon_support(development):
    """Recover the fixed lower quartile from development references alone."""
    counts = Counter()
    speakers = defaultdict(set)
    for excerpt in development:
        counts.update(excerpt.phones)
        for phone in excerpt.phones:
            speakers[phone].add(excerpt.speaker_id)

    supported = []
    for phone, count in counts.items():
        if count >= 5 and len(speakers[phone]) >= 2:
            supported.append((count, phone))
    supported.sort()
    if not supported:
        raise ValueError("No development phones meet the support rule")
    cutoff = supported[ceil(len(supported) / 4) - 1][0]
    return {phone: count for count, phone in supported if count <= cutoff}


def balanced_draw(clip_speakers, size, seed):
    """Draw from a least-represented speaker, then draw a clip without replacement."""
    rng = random.Random(seed)
    remaining = defaultdict(list)
    for clip_id in sorted(clip_speakers):
        remaining[clip_speakers[clip_id]].append(clip_id)

    selected = []
    counts = Counter()
    for step in range(size):
        available = [speaker for speaker in sorted(remaining) if remaining[speaker]]
        if not available:
            raise ValueError("Selection exceeds the available training pool")
        minimum = min(counts[speaker] for speaker in available)
        tied = [speaker for speaker in available if counts[speaker] == minimum]
        speaker = rng.choice(tied)
        clip_id = rng.choice(remaining[speaker])
        remaining[speaker].remove(clip_id)
        selected.append(clip_id)
        counts[speaker] += 1
    return selected


def subset_scores(rows):
    """Pool edit counts before division, then weight uncommon classes equally."""
    references = sum(row["reference_phones"] for row in rows)
    edits = 0
    for row in rows:
        edits += row["substitutions"] + row["deletions"] + row["insertions"]
    recall = uncommon_recall(rows)
    return {
        "reference_phones": references, "per": edits / references,
        "macro_recall": recall["macro_recall"], "classes_scored": recall["classes_scored"],
        "uncommon_matches": recall["matches"],
    }


def check_run(directory, model, seed, clip_ids, development):
    """Check the protocol and reconstruct every saved score before aggregation."""
    run = read_run(directory)
    config = run["config"]
    settings = config["settings"]
    expected = {
        "model": model, "seed": seed, "epochs": 18, "torch_threads": 2,
        "optimizer": "AdamW", "learning_rate": 0.0003, "weight_decay": 0.01,
        "batch_size": 8, "decoder": "greedy_ctc", "deterministic_algorithms": True,
    }
    for key, value in expected.items():
        if settings[key] != value:
            raise ValueError(f"{directory}: expected {key} = {value}")
    if model == "xlsr":
        if settings["frontend"]["layer"] != 18 or settings.get("projection_channels", 40) != 40:
            raise ValueError(f"{directory}: expected layer 18 and a 40-channel projection")
    if config["selected_clip_ids"] != clip_ids or config["annotation_seconds"] != 5 * len(clip_ids):
        raise ValueError(f"{directory}: wrong clip selection or annotation budget")
    if config["input_fingerprints"]["manifest_sha256"] != sha256(MANIFEST / "manifest.json"):
        raise ValueError(f"{directory}: development and training manifest mismatch")
    if not (directory / "best.pt").is_file() or len(run["history"]) != 18:
        raise ValueError(f"{directory}: incomplete fit")
    for epoch, entry in enumerate(run["history"], start=1):
        if entry["epoch"] != epoch:
            raise ValueError(f"{directory}: out-of-order history")
        for metric in ("train_loss", "dev_loss", "dev_per"):
            if not isfinite(entry[metric]):
                raise ValueError(f"{directory}: non-finite {metric}")

    report = run["development"]
    rows = report["predictions"]
    rescored = score_predictions(development, [row["prediction"] for row in rows])
    for key, value in rescored.items():
        if value != report[key]:
            raise ValueError(f"{directory}: rescoring disagrees on {key}")
    # The original comparison also checks the earliest minimum-PER checkpoint.
    result = summarize(run)
    result["uncommon"] = uncommon_recall(rows)
    result["without_speaker"] = {}
    for speaker, scores in result["per_speaker"].items():
        only = [row for row in rows if row["speaker_id"] == speaker]
        others = [row for row in rows if row["speaker_id"] != speaker]
        scores.update(subset_scores(only))
        result["without_speaker"][speaker] = subset_scores(others)
    return result, run["history"], config


def seed_stats(values):
    """Sample SD describes variation between seeds on the same development set."""
    return {"by_seed": values, "mean": mean(values), "sample_sd": stdev(values)}


def per_stats(counts):
    """With equal denominators, divide once so an exact 30% tie passes."""
    references = counts[0]["reference_phones"]
    total_edits = 0
    for row in counts:
        if row["reference_phones"] != references:
            raise ValueError("PER denominators differ between paired seeds")
        total_edits += row["substitutions"] + row["deletions"] + row["insertions"]
    summary = seed_stats([row["per"] for row in counts])
    summary["mean"] = total_edits / (len(counts) * references)
    return summary


def qualification(results):
    """Compare the two CNNs against their same-seed linear baselines."""
    speakers = results["linear"][0]["per_speaker"]
    summary = {}
    for model in MODELS:
        fits = results[model]
        if len(fits) != len(SEEDS):
            raise ValueError("All three paired seeds are required")
        per = per_stats([fit["pooled"] for fit in fits])
        recall = seed_stats([fit["uncommon"]["macro_recall"] for fit in fits])
        by_speaker = {}
        for speaker in speakers:
            by_speaker[speaker] = per_stats([fit["per_speaker"][speaker] for fit in fits])
        summary[model] = {"per": per, "macro_recall": recall, "speaker_per": by_speaker}

    selected = None
    for model in ("cnn", "xlsr"):
        candidate = summary[model]
        differences = []
        for i in range(len(SEEDS)):
            baseline = summary["linear"]["per"]["by_seed"][i]
            differences.append(candidate["per"]["by_seed"][i] - baseline)
        wins = sum(difference < 0 for difference in differences)
        worst = max(score["mean"] for score in candidate["speaker_per"].values())
        passed = candidate["per"]["mean"] <= 0.30 and wins >= 2 and worst <= 0.50
        candidate["per_minus_linear"] = seed_stats(differences)
        candidate["wins_over_linear"] = wins
        candidate["qualifies"] = passed
        # Examine log-Mel first and require strict improvement to displace it.
        if passed and (selected is None or
                       candidate["per"]["mean"] < summary[selected]["per"]["mean"]):
            selected = model

    paired = {}
    for metric in ("per", "macro_recall"):
        differences = []
        for i in range(len(SEEDS)):
            mel = summary["cnn"][metric]["by_seed"][i]
            differences.append(summary["xlsr"][metric]["by_seed"][i] - mel)
        paired[metric] = seed_stats(differences)
    return {"seeds": list(SEEDS), "models": summary, "xlsr_minus_cnn": paired, "selected": selected}


def pilot_decision(three, ten):
    """Count distinct speakers with a match at ten minutes, even if phones differ."""
    speakers = []
    for speaker, scores in ten["per_speaker"].items():
        if scores["uncommon_matches"] > 0:
            speakers.append(speaker)
    difference = ten["best_dev_per"] - three["best_dev_per"]
    return {"per_change": difference, "matched_speakers": speakers,
            "passed": difference < 0 and len(speakers) >= 2}


def plot_histories(path, title, histories):
    """Each column is a separate fit. Mark the selected epoch on both panels."""
    figure, axes = plt.subplots(2, len(histories), sharex=True, sharey="row",
                                figsize=(4.3 * len(histories), 6.5), layout="constrained")
    figure.suptitle(title, fontsize=16, weight="bold", color="#142e48")
    for column, (label, history) in enumerate(histories.items()):
        epochs = [entry["epoch"] for entry in history]
        per = [entry["dev_per"] for entry in history]
        best = per.index(min(per))
        loss_axis, per_axis = axes[:, column]
        loss_axis.set_title(label, loc="left")
        loss_axis.plot(epochs, [entry["train_loss"] for entry in history],
                       color="#17639d", label="Training", linestyle="--")
        loss_axis.plot(epochs, [entry["dev_loss"] for entry in history],
                       color="#ab4c12", label="Development")
        if column == 0:
            loss_axis.legend(frameon=False)
        per_axis.plot(epochs, per, color="#106862", marker=".", linewidth=1.8)
        per_axis.scatter(epochs[best], per[best], s=60, color="#142e48", zorder=4)
        per_axis.set_title(f"Epoch {epochs[best]} selected  ·  {per[best]:.2%} PER", loc="left", fontsize=10)
        per_axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        per_axis.set_xlabel("Epoch")
        for axis in (loss_axis, per_axis):
            axis.axvline(epochs[best], color="#667889", linestyle=":", linewidth=1.2)
            axis.set_xticks([1, 3, 6, 9, 12, 15, 18])
            axis.grid(axis="y", color="#e4ebef")
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Mean CTC loss")
    axes[1, 0].set_ylabel("Development phone error rate")
    figure.savefig(path, dpi=155)
    plt.close(figure)


def make_report(root, output):
    """Reproduce the decision from logs. Only a qualifying model unlocks the pilot."""
    if output.resolve().is_relative_to(PROJECT / "archive"):
        raise ValueError("Choose a fresh report directory outside the archive")
    manifest = ExcerptManifest(MANIFEST)
    clips = list(manifest.eligible_train_clip_ids)
    development = manifest.development_excerpts()
    support = uncommon_support(development)
    if tuple(support) != UNCOMMON_PHONES or sum(support.values()) != 241:
        raise ValueError("Development support disagrees with the frozen uncommon phones")
    if len(clips) != 1327 or len(development) != 497 or sum(len(row.phones) for row in development) != 5560:
        raise ValueError("Unexpected Stage 2 training pool or development size")

    results = {}
    curves = {}
    fingerprints = None
    frontends = {}
    for model in MODELS:
        results[model] = []
        curves[model] = {}
        for seed in SEEDS:
            directory = root / f"{model}_{seed}"
            fit, history, config = check_run(directory, model, seed, clips, development)
            if fingerprints is None:
                fingerprints = config["input_fingerprints"]
            if config["input_fingerprints"] != fingerprints or config["training_excerpts"] != 2694:
                raise ValueError(f"{directory}: full-pool inputs differ")
            feature = "xlsr" if model == "xlsr" else "log_mel"
            frontend = config["settings"]["frontend"]
            if frontends.setdefault(feature, frontend) != frontend:
                raise ValueError(f"{directory}: feature settings differ")
            results[model].append(fit)
            curves[model][f"Seed {seed}"] = history

    decision = qualification(results)
    selected = decision["selected"]
    output.mkdir()
    write_json(output / "qualification.json", decision)
    write_json(output / "development_scores.json", results)
    titles = {"linear": "Linear log-Mel", "cnn": "Log-Mel CNN", "xlsr": "Frozen XLS-R + CNN"}
    for model in MODELS:
        plot_histories(output / f"{model}.png", f"Evenki full pool   /   {titles[model]}", curves[model])
        print(f"{titles[model]} mean PER {decision['models'][model]['per']['mean']:.2%}")
    if selected is None:
        print("Neither CNN qualified. Stop before the pilot and clip-selection replay.")
        return

    print(f"Full-pool selection: {selected}")
    draw = balanced_draw(manifest.train_clip_speakers, 120, PILOT_SEED)
    pilot = {}
    histories = {}
    for minutes in (3, 10):
        ids = draw[:12 * minutes]
        filename = output / f"clips_{minutes}m.txt"
        filename.write_text("\n".join(ids) + "\n", encoding="utf-8")
        directory = root / f"pilot_{minutes}m"
        if directory.exists():
            fit, history, config = check_run(directory, selected, PILOT_SEED, ids, development)
            feature = "xlsr" if selected == "xlsr" else "log_mel"
            if config["settings"]["frontend"] != frontends[feature]:
                raise ValueError(f"{directory}: pilot frontend differs from qualification")
            pilot[minutes] = fit
            histories[f"{minutes} minutes"] = history
    if len(pilot) < 2:
        print("Pilot pending. Use the two saved clip lists and seed 402.")
        return
    verdict = pilot_decision(pilot[3], pilot[10])
    write_json(output / "pilot.json", {"decision": verdict, "by_minutes": pilot})
    plot_histories(output / "pilot.png", f"Balanced pilot   /   {titles[selected]}   /   Seed 402", histories)
    print(f"Pilot passed: {verdict['passed']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Directory with the nine Stage 2 runs")
    parser.add_argument("output", type=Path, help="Fresh report directory")
    args = parser.parse_args()
    make_report(args.runs, args.output)
