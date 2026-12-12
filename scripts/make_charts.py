"""Charts, drawn only from reports/report.json.

Nothing here recomputes anything. If a number is in a chart it is in the report
file, and if the report file changes the charts change with it.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPORTS = Path(__file__).resolve().parents[1] / "reports"

INK = "#1d2a32"
MUTED = "#8a9aa5"
ACCENT = "#1f6f8b"
WARM = "#c97b3c"
ALERT = "#9e3b2f"
PALE = "#cfdbe2"
GREEN = "#3f7d5c"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": PALE,
        "grid.linewidth": 0.6,
    }
)


def load() -> dict:
    return json.loads((REPORTS / "report.json").read_text())


def _save(figure, name: str) -> None:
    figure.tight_layout()
    figure.savefig(REPORTS / name, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote reports/{name}")


def domains(report: dict) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    water, deck = report["domains"]["water"], report["domains"]["deck"]

    names = ["in water", "on a surface"]
    axes[0].bar(names, [water["objects_per_image_mean"], deck["objects_per_image_mean"]],
                color=[ACCENT, WARM], width=0.55)
    axes[0].set_ylabel("objects per image")
    axes[0].set_title("how crowded a frame is", loc="left")
    for index, value in enumerate([water["objects_per_image_mean"], deck["objects_per_image_mean"]]):
        axes[0].text(index, value, f"{value:.1f}", ha="center", va="bottom")

    shares = [water["median_object_share_of_frame"] * 100,
              deck["median_object_share_of_frame"] * 100]
    axes[1].bar(names, shares, color=[ACCENT, WARM], width=0.55)
    axes[1].set_ylabel("median object, % of frame")
    axes[1].set_yscale("log")
    axes[1].set_title("how big one object is", loc="left")
    for index, value in enumerate(shares):
        axes[1].text(index, value, f"{value:.2f}%", ha="center", va="bottom")

    strict = {
        name: next(row for row in report["leakage"][name]["sensitivity"] if row["bits"] == 0)
        for name in ("water", "deck")
    }
    counts = [strict["water"]["images_in_crossing_groups"],
              strict["deck"]["images_in_crossing_groups"]]
    axes[2].bar(names, counts, color=ALERT, width=0.55)
    axes[2].set_ylabel("images")
    axes[2].set_title("identical copies across the\npublisher's own split", loc="left")
    for index, value in enumerate(counts):
        axes[2].text(index, value, str(value), ha="center", va="bottom")
    _save(figure, "domains.png")


def counting(report: dict) -> None:
    summary = report["counting"]["summary"]["means"]
    order = ["the training mean", "difference of Gaussians", "the network", "the labels themselves"]
    order = [name for name in order if name in summary]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.4))

    errors = [summary[name]["count_mae"] for name in order]
    colours = [GREEN if name == "the network" else (PALE if name == "the labels themselves" else MUTED)
               for name in order]
    axes[0].barh(order, errors, color=colours)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("mean absolute error, fish per frame (lower is better)")
    axes[0].set_title("counting a haul", loc="left")
    axes[0].set_xlim(0, max(errors) * 1.25)
    for index, value in enumerate(errors):
        axes[0].text(value, index, f" {value:.2f}", va="center")

    f1 = [summary[name]["point_f1"] for name in order]
    axes[1].barh(order, f1, color=colours)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("point F1 (higher is better)")
    axes[1].set_xlim(0, 1.05)
    ceiling = report["counting"]["summary"]["point_f1_ceiling"]
    axes[1].axvline(ceiling, color=ALERT, linestyle="--", linewidth=1)
    axes[1].text(ceiling, -0.45, f"  ceiling {ceiling:.2f}", color=ALERT, va="bottom", fontsize=8)
    axes[1].set_title("putting the fish in the right place", loc="left")
    for index, value in enumerate(f1):
        axes[1].text(value, index, f" {value:.3f}", va="center")
    _save(figure, "counting.png")


def species_chart(report: dict) -> None:
    summary = report["species"]["summary"]["means"]
    order = ["the commonest species", "colour and gradient statistics", "the network"]
    order = [name for name in order if name in summary]
    figure, axis = plt.subplots(figsize=(7.6, 3.2))
    positions = np.arange(len(order))
    axis.bar(positions - 0.2, [summary[n]["accuracy"] for n in order], width=0.38,
             color=PALE, label="accuracy")
    axis.bar(positions + 0.2, [summary[n]["balanced_accuracy"] for n in order], width=0.38,
             color=ACCENT, label="balanced accuracy")
    axis.set_xticks(positions)
    axis.set_xticklabels([n.replace(" ", "\n", 1) for n in order])
    axis.set_ylabel("share correct")
    axis.set_ylim(0, 1.0)
    axis.set_title("telling nineteen species apart", loc="left")
    axis.legend(frameon=False, loc="upper left")
    for position, name in zip(positions, order):
        axis.text(position - 0.2, summary[name]["accuracy"], f"{summary[name]['accuracy']:.2f}",
                  ha="center", va="bottom", fontsize=8)
        axis.text(position + 0.2, summary[name]["balanced_accuracy"],
                  f"{summary[name]['balanced_accuracy']:.2f}", ha="center", va="bottom", fontsize=8)
    _save(figure, "species.png")


def weather(report: dict) -> None:
    rows = report["weather"]["species"]
    labels = [f"{r['condition']}\n{r['strength']}" if r["condition"] != "clean" else "clean"
              for r in rows]
    values = [r["balanced_accuracy"] for r in rows]
    clean = values[0]
    figure, axis = plt.subplots(figsize=(11, 3.4))
    colours = [GREEN] + [ALERT if v < clean * 0.75 else WARM for v in values[1:]]
    axis.bar(labels, values, color=colours)
    axis.axhline(clean, color=MUTED, linestyle="--", linewidth=1)
    axis.set_ylabel("balanced accuracy")
    axis.set_title("what the sea costs the species classifier", loc="left")
    axis.tick_params(axis="x", labelsize=7.5)
    for index, value in enumerate(values):
        axis.text(index, value, f"{value:.2f}", ha="center", va="bottom", fontsize=7.5)
    _save(figure, "weather.png")


def edge_chart(report: dict) -> None:
    entries = report["edge"]["summary"]["species"]["entries"]
    figure, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))
    names = [e["variant"] for e in entries]
    shades = {name: (GREEN if name == "trained model" else ACCENT) for name in names}
    colours = [shades[n] for n in names]

    for axis, key, label in (
        (axes[0], "megabytes", "megabytes on disk"),
        (axes[1], "milliseconds_per_frame", "milliseconds per frame, one thread"),
        (axes[2], "balanced_accuracy", "balanced accuracy"),
    ):
        values = [e[key] for e in entries]
        axis.barh(names, values, color=colours)
        axis.invert_yaxis()
        axis.set_xlabel(label)
        axis.set_xlim(0, max(values) * 1.3)
        for index, value in enumerate(values):
            axis.text(value, index, f" {value:.3f}" if value < 10 else f" {value:.1f}", va="center",
                      fontsize=8)
    axes[0].set_title("what each reduction costs", loc="left")
    _save(figure, "edge.png")


def fragility(report: dict) -> None:
    fragile = report["edge"]["summary"]["fragility"]
    names = list(fragile)
    clean = [fragile[n]["clean_balanced_accuracy"] for n in names]
    retained = [fragile[n]["mean_share_retained"] for n in names]
    worst = [fragile[n]["worst_share_retained"] for n in names]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.3))

    positions = np.arange(len(names))
    axes[0].bar(positions, clean, color=ACCENT, width=0.55)
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8)
    axes[0].set_ylabel("balanced accuracy")
    axes[0].set_title("on clean frames", loc="left")
    for position, value in zip(positions, clean):
        axes[0].text(position, value, f"{value:.2f}", ha="center", va="bottom", fontsize=8)

    axes[1].bar(positions - 0.2, retained, width=0.38, color=GREEN,
                label="mean across conditions")
    axes[1].bar(positions + 0.2, worst, width=0.38, color=ALERT, label="worst condition")
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8)
    axes[1].set_ylabel("share of clean performance kept")
    axes[1].set_ylim(0, 1.1)
    axes[1].set_title("what is left under the weather", loc="left")
    axes[1].legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    _save(figure, "fragility.png")


def bandwidth_chart(report: dict) -> None:
    sweep = report["bandwidth"]["sweep"]
    keys = [k for k in sweep[0] if k not in {"share_of_frames_with_fish", "saving_against_streaming"}]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.3))
    x = [row["share_of_frames_with_fish"] * 100 for row in sweep]
    for key, colour in zip(keys, (ALERT, WARM, GREEN)):
        axes[0].plot(x, [row[key] for row in sweep], marker="o", color=colour, label=key)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("share of frames holding fish (%)")
    axes[0].set_ylabel("megabytes sent per vessel per day")
    axes[0].set_title("what each design sends ashore", loc="left")
    axes[0].legend(frameon=False, fontsize=8)

    cost = report["bandwidth"]["cost"]
    prices = [row["pounds_per_megabyte"] for row in cost]
    for key, colour in zip(keys, (ALERT, WARM, GREEN)):
        axes[1].plot(prices, [row[key] for row in cost], marker="o", color=colour, label=key)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("airtime, £ per megabyte (the company's own figure)")
    axes[1].set_ylabel("£ per vessel per year")
    axes[1].set_title("what that costs", loc="left")
    axes[1].legend(frameon=False, fontsize=8)
    _save(figure, "bandwidth.png")


def main() -> None:
    report = load()
    domains(report)
    counting(report)
    species_chart(report)
    weather(report)
    edge_chart(report)
    fragility(report)
    bandwidth_chart(report)


if __name__ == "__main__":
    main()
