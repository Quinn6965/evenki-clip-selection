"""Score the fixed Stage 2 and 3 checkpoints once on the five reserved speakers."""

import argparse
from collections import Counter
import csv
import json
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from . import SYMBOLS
from . import stage2, stage3
from .audio import frontend_settings
from .checkpoint import FORMAT_VERSION, _load_normalization
from .data import ExcerptManifest, collate_examples, load_examples
from .model import model_from_checkpoint
from .prepare import PROJECT, prepare_test, sha256, write_json
from .sequence import UNCOMMON_PHONES, align_phones, score_predictions, uncommon_recall
from .train import BATCH_SIZE, _evaluate
from .xlsr import load_encoder, xlsr_frontend_settings


QUALIFICATION = PROJECT / "runs/stage2_qualification"
REPLAY = PROJECT / "runs/stage3_full"
TEST = PROJECT / "data/ctc_test_v1"
OUTPUT = PROJECT / "runs/stage4"


def checkpoint_list():
    """Enumerate the preregistered fits. The three-minute budgets share one fit per seed."""
    jobs = {}
    for model in stage2.MODELS:
        for seed in stage2.SEEDS:
            jobs[f"{model}_{seed}"] = (model, seed, None, None)
    for seed in stage3.SEEDS:
        jobs[f"{seed}_shared_3m"] = ("xlsr", seed, "shared", 3)
        for policy in stage3.POLICIES:
            for minutes in (5, 10, 20):
                jobs[f"{seed}_{policy}_{minutes}m"] = ("xlsr", seed, policy, minutes)
    return jobs


def load_frozen_models():
    """Check selection against development before any test references are built."""
    if sha256(stage2.MANIFEST / "manifest.json") != stage3.MANIFEST_SHA256:
        raise ValueError("Unexpected train/dev manifest")
    if sha256(stage3.WEIGHTS) != stage3.WEIGHTS_SHA256:
        raise ValueError("Unexpected frozen XLS-R weights")
    decision = json.loads((QUALIFICATION / "full_report/qualification.json").read_bytes())
    pilot = json.loads((QUALIFICATION / "pilot_report/pilot.json").read_bytes())
    if decision["selected"] != "xlsr" or not pilot["decision"]["passed"]:
        raise ValueError("Stage 2 qualification and pilot must both have passed")

    manifest = ExcerptManifest(stage2.MANIFEST)
    dev = manifest.development_excerpts()
    all_ids = list(manifest.eligible_train_clip_ids)
    replay = json.loads((REPLAY / "replay.json").read_bytes())
    jobs = checkpoint_list()
    replay_names = {name for name, job in jobs.items() if job[2] is not None}
    if (len(jobs) != 57 or len(replay_names) != 48 or replay["mode"] != "full"
            or set(replay["rounds"]) != replay_names or "elapsed_seconds" not in replay):
        raise ValueError("Expected the completed 48-fit replay and nine qualification fits")

    models, roster = {}, {}
    normalization = None
    for name, (model, seed, policy, minutes) in jobs.items():
        directory = QUALIFICATION / name
        ids = all_ids
        if policy is not None:
            directory = REPLAY / name
            ids = (REPLAY / f"{name}.txt").read_text(encoding="utf-8").splitlines()
            if len(ids) != 12 * minutes or len(set(ids)) != len(ids) or not set(ids) <= set(all_ids):
                raise ValueError(f"Invalid acquisition budget or selection for {name}")
        fit, _, config = stage2.check_run(directory, model, seed, ids, dev)
        if policy is not None:
            saved = replay["rounds"][name]["development"]
            if saved["best_epoch"] != fit["best_epoch"] or saved["uncommon"] != fit["uncommon"]:
                raise ValueError(f"Development checkpoint disagrees with replay for {name}")

        path = directory / "best.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        head = model_from_checkpoint(state["model"])
        if (state["format_version"] != FORMAT_VERSION or head.architecture != model
                or state["epoch"] != fit["best_epoch"]
                or state["frontend"] != config["settings"]["frontend"]
                or not all(torch.isfinite(p).all() for p in head.parameters())):
            raise ValueError(f"Invalid saved checkpoint for {name}")
        if model == "xlsr":
            expected = xlsr_frontend_settings(stage3.WEIGHTS_SHA256)
            if state["frontend"] != expected or state["normalization"] is not None:
                raise ValueError(f"Unexpected XLS-R frontend for {name}")
        else:
            scale = _load_normalization(state["normalization"])
            if normalization is None:
                normalization = scale
            if (state["frontend"] != frontend_settings()
                    or scale.frame_count != normalization.frame_count
                    or not torch.equal(scale.mean, normalization.mean)
                    or not torch.equal(scale.std, normalization.std)):
                raise ValueError(f"Training log-Mel scales differ for {name}")
        models[name] = head.eval()
        roster[name] = {
            "path": path.relative_to(PROJECT).as_posix(), "epoch": state["epoch"],
            "model": model, "seed": seed, "policy": policy, "minutes": minutes,
        }
    return models, normalization, roster


def score_models(models, normalization, excerpts):
    """Use the training evaluator and identical ordered batches for each saved head."""
    # The checkpoints above share two verified frontends. Compute each frozen
    # representation once per excerpt. Never reuse five-second ranking features.
    for xlsr in (False, True):
        if xlsr:
            print(f"Extracting frozen XLS-R for {len(excerpts)} excerpts", flush=True)
            encoder = load_encoder(stage3.WEIGHTS)
            examples = load_examples(excerpts, stage3.AUDIO, None, xlsr_encoder=encoder)
            del encoder
        else:
            examples = load_examples(excerpts, stage3.AUDIO, normalization)
        batches = DataLoader(examples, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_examples)
        for name, model in models.items():
            if (model.architecture == "xlsr") == xlsr:
                totals, report = _evaluate(model, batches)
                yield name, {
                    **report, "ctc_loss": totals.mean, "feasible": totals.feasible,
                    "infeasible": totals.infeasible,
                }


def check_development(models, normalization, roster):
    """Use an original minibatch from each development speaker for exact reload checks."""
    dev = ExcerptManifest(stage2.MANIFEST).development_excerpts()
    first_batch = {}
    for i, row in enumerate(dev):
        first_batch.setdefault(row.speaker_id, i // BATCH_SIZE)
    indices = [i for i in range(len(dev)) if i // BATCH_SIZE in first_batch.values()]
    excerpts = [dev[i] for i in indices]
    for name, result in score_models(models, normalization, excerpts):
        path = PROJECT / roster[name]["path"]
        saved = json.loads(path.with_name("development.json").read_bytes())
        if result["predictions"] != [saved["predictions"][i] for i in indices]:
            raise ValueError(f"Reloaded prediction mismatch for {name}")
    print(f"Development matched for {len(excerpts)} excerpts across {len(models)} models.")


def test_references():
    """Check the test-only build against the original catalog, rules and speaker split."""
    original = json.loads((stage2.MANIFEST / "manifest.json").read_bytes())
    header = json.loads((TEST / "manifest.json").read_bytes())
    expected = {**original["rules"], "reference_splits": ["test"]}
    if (header["inputs"] != original["inputs"] or header["rules"] != expected
            or sha256(TEST / "clips.csv") != original["output_sha256"]["clips.csv"]):
        raise ValueError("Held-out manifest changed the frozen data or excerpt rules")
    for filename in ("references/test.jsonl", "audit.json"):
        if sha256(TEST / filename) != header["output_sha256"][filename]:
            raise ValueError(f"Unexpected contents of {filename}")
    rows = ExcerptManifest(TEST).test_excerpts()
    splits = original["inputs"]["speakers_by_split"]
    held_out = {row.speaker_id for row in rows}
    if (len(held_out) != 5 or held_out != set(splits["test"])
            or held_out.intersection(splits["train"] + splits["dev"])):
        raise ValueError("Held-out speaker set changed or overlaps train/dev")
    audit = json.loads((TEST / "audit.json").read_bytes())["splits"]["test"]
    if (len({row.span_id for row in rows}) != len(rows) or len(rows) != audit["excerpts"]
            or sum(len(row.phones) for row in rows) != audit["phone_tokens"]):
        raise ValueError("Test IDs or coverage disagree with the audit")
    return rows


def subset(rows):
    """Pool edits before dividing. Average only supported fixed uncommon classes."""
    counts = {}
    for field in ("reference_phones", "substitutions", "deletions", "insertions"):
        counts[field] = sum(row[field] for row in rows)
    edits = counts["substitutions"] + counts["deletions"] + counts["insertions"]
    counts["per"] = edits / counts["reference_phones"]
    counts["uncommon"] = uncommon_recall(rows)
    return counts


def fit_metrics(rows):
    """Retain token evidence and recompute speaker subsets from the same predictions."""
    result = subset(rows)
    result["per_speaker"] = {}
    result["without_speaker"] = {}
    for speaker in sorted({row["speaker_id"] for row in rows}):
        result["per_speaker"][speaker] = subset([row for row in rows if row["speaker_id"] == speaker])
        result["without_speaker"][speaker] = subset([row for row in rows if row["speaker_id"] != speaker])

    references, predictions, matches = Counter(), Counter(), Counter()
    shortened = 0
    for row in rows:
        references.update(row["reference"])
        predictions.update(row["prediction"])
        for edit in align_phones(row["reference"], row["prediction"]):
            if edit.operation == "match":
                matches[edit.reference] += 1
            elif edit.reference == "a:" and edit.prediction == "a":
                shortened += 1
    result["long_a_to_short_a"] = shortened
    result["per_phone"] = {}
    for phone in SYMBOLS:
        result["per_phone"][phone] = {
            "references": references[phone], "matches": matches[phone],
            "false_positives": predictions[phone] - matches[phone],
            "recall": matches[phone] / references[phone] if references[phone] else None,
        }
    return result


def full_pool_gate(xlsr, linear):
    """Check the chosen transfer recognizer without selecting another model on test."""
    pooled = stage2.per_stats(xlsr)
    wins = sum(a["per"] < b["per"] for a, b in zip(xlsr, linear, strict=True))
    speakers = {}
    for speaker in xlsr[0]["per_speaker"]:
        speakers[speaker] = stage2.per_stats([fit["per_speaker"][speaker] for fit in xlsr])
    worst = max(item["mean"] for item in speakers.values())
    passed = pooled["mean"] <= 0.30 and wins >= 2 and worst <= 0.50
    return {
        "passed": passed, "per": pooled, "wins_over_linear": wins,
        "speaker_per": speakers, "worst_speaker_mean": worst,
    }


def paired_difference(hybrid, balanced):
    """One signed difference per paired seed, in percentage points."""
    differences = []
    for first, second in zip(hybrid, balanced, strict=True):
        a = first["uncommon"]["macro_recall"]
        b = second["uncommon"]["macro_recall"]
        if a is None or b is None:
            return None
        differences.append(100 * (a - b))
    return stage2.seed_stats(differences)


def summarize(fits):
    """Aggregate in seed order, with a single primary ten-minute contrast."""
    groups = {}
    for name, (model, _, policy, minutes) in checkpoint_list().items():
        key = model if policy is None else f"{policy}_{minutes}m"
        groups.setdefault(key, []).append(fits[name])

    curves = {}
    for key, group in groups.items():
        recall = [item["uncommon"]["macro_recall"] for item in group]
        curves[key] = {
            "per": stage2.per_stats(group),
            "macro_recall": None if None in recall else stage2.seed_stats(recall),
        }

    gate = full_pool_gate(groups["xlsr"], groups["linear"])
    hybrid = groups["hybrid_10m"]
    balanced = groups["balanced_10m"]
    primary = {
        "hybrid_minus_balanced_pp": paired_difference(hybrid, balanced),
        "exploratory": not gate["passed"],
    }
    for view in ("per_speaker", "without_speaker"):
        primary[view] = {}
        for speaker in hybrid[0][view]:
            first = [result[view][speaker] for result in hybrid]
            second = [result[view][speaker] for result in balanced]
            primary[view][speaker] = {
                "classes_scored": first[0]["uncommon"]["classes_scored"],
                "hybrid_minus_balanced_pp": paired_difference(first, second),
            }
    return {
        "full_pool_seeds": list(stage2.SEEDS), "replay_seeds": list(stage3.SEEDS),
        "uncommon_phones": list(UNCOMMON_PHONES), "classes_scored": hybrid[0]["uncommon"]["classes_scored"],
        "full_pool_gate": gate, "primary": primary, "groups": curves, "fits": fits,
    }


def saved_results(excerpts):
    """Rebuild the entire comparison from saved sequences, with no model calls."""
    fits = {}
    for name in checkpoint_list():
        saved = json.loads((OUTPUT / "predictions" / f"{name}.json").read_bytes())
        predictions = [row["prediction"] for row in saved["predictions"]]
        report = score_predictions(excerpts, predictions)
        if any(saved[key] != value for key, value in report.items()):
            raise ValueError(f"Recomputed edits or reference order disagree for {name}")
        fits[name] = fit_metrics(report["predictions"])
    return summarize(fits)


def write_scores(roster, fits):
    """Join held-out scores to the amount of supervision obtained during training."""
    rounds = json.loads((REPLAY / "replay.json").read_bytes())["rounds"]
    with (OUTPUT / "scores.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "fit", "model", "seed", "policy", "minutes", "epoch", "per", "macro_recall",
            "classes_scored", "reference_phones", "substitutions", "deletions", "insertions",
            "long_a_to_short_a", "empty_purchases", "usable_seconds", "training_phone_tokens",
        ])
        for name, info in roster.items():
            fit = fits[name]
            training = [None, None, None]
            if info["policy"] is not None:
                exposure = rounds[name]["exposure"]
                training = [
                    len(exposure["empty_clip_ids"]), exposure["usable_seconds"], exposure["phone_tokens"],
                ]
            writer.writerow([
                name, info["model"], info["seed"], info["policy"], info["minutes"], info["epoch"],
                fit["per"], fit["uncommon"]["macro_recall"], fit["uncommon"]["classes_scored"],
                fit["reference_phones"], fit["substitutions"], fit["deletions"], fit["insertions"],
                fit["long_a_to_short_a"], *training,
            ])


def evaluate(models, normalization, roster):
    """Freeze the roster, prepare the separate test split, then run each head once."""
    if TEST.exists() or OUTPUT.exists():
        raise FileExistsError("Stage 4 is a single evaluation. Use 'report' for saved results.")
    started = perf_counter()
    predictions = OUTPUT / "predictions"
    predictions.mkdir(parents=True)
    write_json(OUTPUT / "checkpoints.json", roster)
    prepare_test(PROJECT / "archive/data", TEST)
    excerpts = test_references()
    print(f"Verified {len(excerpts)} test excerpts from five speakers.", flush=True)
    for name, report in score_models(models, normalization, excerpts):
        write_json(predictions / f"{name}.json", report)
        print(f"Saved {name}", flush=True)
    summary = saved_results(excerpts)
    write_scores(roster, summary["fits"])
    write_json(OUTPUT / "summary.json", summary)
    print(f"Stage 4 completed in {perf_counter() - started:.2f} seconds.")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "evaluate", "report"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.action == "report":
        summary = saved_results(test_references())
        if summary != json.loads((OUTPUT / "summary.json").read_bytes()):
            raise ValueError("Saved and recomputed Stage 4 results differ")
        print("All saved scores reproduced from the frozen predictions.")
    else:
        models, normalization, roster = load_frozen_models()
        check_development(models, normalization, roster)
        if args.action == "check":
            return
        summary = evaluate(models, normalization, roster)
    print("Full-pool XLS-R passed:", summary["full_pool_gate"]["passed"])
    print("Ten-minute hybrid minus balanced, percentage points:",
          summary["primary"]["hybrid_minus_balanced_pp"])


if __name__ == "__main__":
    main()
