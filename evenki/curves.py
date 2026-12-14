"""Rebuild the Evenki training-curve appendix from the 57 saved histories."""

import json
from math import isfinite
from statistics import mean, stdev

from matplotlib import rc_context
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


NAVY = "#173349"
TEAL = "#08766E"
ORANGE = "#B54929"
SLATE = "#496175"


def read_history(root, name, checkpoint):
    """Check the first minimum of development PER against both saved records."""
    directory = (root / checkpoint["path"]).parent
    history = json.loads((directory / "history.json").read_bytes())
    summary = json.loads((directory / "summary.json").read_bytes())
    if directory.name != name or [row["epoch"] for row in history] != list(range(1, 19)):
        raise ValueError(f"Wrong run or incomplete epoch history for {name}")
    for row in history:
        for field in ("train_loss", "dev_loss", "dev_per"):
            if not isfinite(row[field]):
                raise ValueError(f"Nonfinite {field} for {name}")

    per = [row["dev_per"] for row in history]
    epoch = 1 + per.index(min(per))
    if (epoch != checkpoint["epoch"] or epoch != summary["best_epoch"]
            or min(per) != summary["best_dev_per"]):
        raise ValueError(f"Selected epoch or development PER differs for {name}")
    return history


def curve_page(title, section, histories, page):
    """Share each row's scale across seeds and mark the selected epoch in both rows."""
    fig = Figure(figsize=(12, 8.5))
    axes = fig.subplots(2, 3, sharex=True, sharey="row")
    fig.subplots_adjust(left=0.105, right=0.95, bottom=0.165, top=0.735,
                        wspace=0.17, hspace=0.42)
    fig.text(0.05, 0.941, f"EVENKI    /    TRAINING CURVES    /    {section}",
             color=TEAL, weight="bold", size=10)
    fig.text(0.95, 0.941, f"{page:02d}    /    19", ha="right", color=SLATE, size=10)
    fig.text(0.05, 0.877, title, color=NAVY, weight="bold", size=22)
    best_rates = []
    for column, (seed, history) in enumerate(histories.items()):
        epochs = [row["epoch"] for row in history]
        train = [row["train_loss"] for row in history]
        dev = [row["dev_loss"] for row in history]
        per = [row["dev_per"] for row in history]
        best = per.index(min(per))
        selected = epochs[best]
        best_rates.append(per[best])

        loss_axis = axes[0, column]
        per_axis = axes[1, column]
        loss_axis.set_title(f"Seed {seed}", loc="left", color=NAVY, weight="bold", pad=9)
        loss_axis.plot(epochs, train, color=TEAL, lw=2, label="Training loss")
        loss_axis.plot(epochs, dev, color=ORANGE, lw=2, ls="--", label="Development loss")
        per_axis.set_title(f"Epoch {selected} selected   /   {per[best]:.2%} PER",
                           loc="left", color=NAVY, size=11, pad=8)
        per_axis.plot(epochs, per, color=NAVY, lw=1.8, marker=".", label="Development PER")
        per_axis.scatter(selected, per[best], s=64, color=NAVY, edgecolor="white", zorder=4)
        per_axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        per_axis.set_xlabel("Epoch", color=SLATE)
        for axis in (loss_axis, per_axis):
            axis.axvline(selected, color=SLATE, ls=":", lw=1.4, label="Selected epoch")
            axis.set_xticks([1, 3, 6, 9, 12, 15, 18])
            axis.margins(x=0.04, y=0.08)
            axis.tick_params(colors=SLATE, length=0, pad=5)
            axis.grid(axis="y", color="#DFE7EA")
            axis.spines[:].set_visible(False)
            axis.set_axisbelow(True)

    axes[0, 0].set_ylabel("Mean CTC loss", labelpad=9, color=NAVY)
    axes[1, 0].set_ylabel("Development PER", labelpad=9, color=NAVY)
    lines = axes[0, 0].lines[:2] + axes[1, 0].lines[:2]
    fig.legend(handles=lines, loc="center left", bbox_to_anchor=(0.04, 0.822),
               ncols=4, labelcolor=NAVY, frameon=False, handlelength=3)
    fig.text(0.95, 0.884, f"Mean development PER   {mean(best_rates):.2%}",
             ha="right", color=NAVY, weight="bold", size=11)
    fig.text(0.95, 0.852, f"Sample SD   {100 * stdev(best_rates):.2f} points",
             ha="right", color=SLATE, size=10)
    fig.text(0.05, 0.058, "Selection uses the earliest minimum phone error rate (PER) "
             "pooled over 497 development excerpts.", color=SLATE, size=10)
    return fig


def write_curves(root, output):
    """Write three qualification pages and sixteen replay pages from saved logs."""
    roster = json.loads((root / "runs/stage4/checkpoints.json").read_bytes())
    models = {"linear": "Linear log-Mel CTC", "cnn": "Log-Mel CNN", "xlsr": "XLS-R CNN"}
    policies = {"random": "Uniform random", "balanced": "Speaker-balanced random",
                "diversity": "Acoustic diversity", "uncertainty": "Uncertainty",
                "hybrid": "Hybrid"}
    groups = {}
    for model, title in models.items():
        groups[title] = [f"{model}_{seed}" for seed in (399, 400, 401)]
    groups["Shared starter   /   3 minutes"] = [f"{seed}_shared_3m" for seed in (403, 404, 405)]
    for minutes in (5, 10, 20):
        for policy, title in policies.items():
            names = [f"{seed}_{policy}_{minutes}m" for seed in (403, 404, 405)]
            groups[f"{title}   /   {minutes} minutes"] = names

    # Read and verify every run before opening the output file.
    histories = {}
    for names in groups.values():
        for name in names:
            histories[name] = read_history(root, name, roster[name])
    if len(histories) != 57 or set(histories) != set(roster):
        raise ValueError("Expected the 57 registered qualification and replay fits")

    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"Title": "Evenki training and development curves", "CreationDate": None}
    # Keep the PDF page size fixed even when a notebook crops inline figures.
    settings = {"savefig.bbox": None, "pdf.fonttype": 42, "font.family": "DejaVu Sans"}
    with rc_context(settings), PdfPages(output, metadata=metadata) as pdf:
        for page, (title, names) in enumerate(groups.items(), start=1):
            section = "FULL TRAINING POOL" if page <= 3 else "XLS-R CNN REPLAY"
            by_seed = {roster[name]["seed"]: histories[name] for name in names}
            pdf.savefig(curve_page(title, section, by_seed, page))
