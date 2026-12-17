#!/usr/bin/env python3
"""Plot pooled medical fine-tuning gains and question-paired bootstrap intervals."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


ORDER = ("Overall", "Diagnosis", "Treatment", "Follow-up")


def read_results(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["task"]: row for row in csv.DictReader(stream)}
    if set(rows) != set(ORDER):
        raise ValueError(f"Expected exactly these tasks: {', '.join(ORDER)}")
    result = []
    for task in ORDER:
        row = rows[task]
        item = {
            "task": task,
            "questions": int(row["questions"]),
            "delta": float(row["delta_percentage_points"]),
            "low": float(row["ci_95_low_percentage_points"]),
            "high": float(row["ci_95_high_percentage_points"]),
        }
        if not item["low"] <= item["delta"] <= item["high"]:
            raise ValueError(f"Point estimate outside interval for {task}")
        result.append(item)
    if sum(item["questions"] for item in result[1:]) != result[0]["questions"]:
        raise ValueError("Task question counts do not sum to the overall count")
    return result


def draw(rows, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#BBC3C7",
        "pdf.fonttype": 42,
    })
    figure = plt.figure(figsize=(9.5, 4.25), facecolor="white")
    layout = figure.add_gridspec(
        1, 2, width_ratios=(3.8, 1.65), left=0.24, right=0.97,
        top=0.74, bottom=0.22, wspace=0.04,
    )
    axis = figure.add_subplot(layout[0, 0])
    values = figure.add_subplot(layout[0, 1], sharey=axis)

    figure.text(0.055, 0.93, "Medical fine-tuning gain", fontsize=16,
                weight="bold", color="#20292D", va="top")
    figure.text(0.055, 0.865,
                "Pooled across 3 model pairs and 3 prompting methods | question-paired bootstrap 95% CI",
                fontsize=9.2, color="#58666B", va="top")

    positions = list(range(len(rows) - 1, -1, -1))
    axis.set_ylim(-0.5, len(rows) - 0.5)
    axis.set_xlim(-1.35, 3.15)
    axis.set_yticks(positions, [
        f"{row['task']}  (n = {row['questions']:,})" for row in rows
    ])
    axis.tick_params(axis="y", length=0, pad=13, colors="#263238", labelsize=10)
    axis.tick_params(axis="x", length=0, pad=6, colors="#58666B", labelsize=9)
    axis.xaxis.set_major_locator(MultipleLocator(1))
    axis.grid(axis="x", color="#E8ECEE", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.axvline(0, color="#626E73", linewidth=1.1, linestyle=(0, (3, 3)), zorder=1)
    axis.set_xlabel("Accuracy difference (percentage points)",
                    color="#263238", labelpad=10)

    for index, (y, row) in enumerate(zip(positions, rows)):
        color = "#007D78" if index == 0 else "#466B83"
        axis.plot([row["low"], row["high"]], [y, y],
                  color=color, linewidth=2.2, solid_capstyle="round", zorder=3)
        axis.plot([row["low"], row["low"]], [y - 0.075, y + 0.075],
                  color=color, linewidth=1.5, zorder=3)
        axis.plot([row["high"], row["high"]], [y - 0.075, y + 0.075],
                  color=color, linewidth=1.5, zorder=3)
        axis.scatter(row["delta"], y, s=71 if index == 0 else 58,
                     color=color, edgecolors="white", linewidths=0.9, zorder=4)

    values.set_xlim(0, 1)
    values.set_xticks([])
    values.tick_params(axis="y", left=False, labelleft=False)
    for spine in values.spines.values():
        spine.set_visible(False)
    values.text(0.03, 1.07, "Difference (95% CI)", transform=values.transAxes,
                fontsize=9, weight="bold", color="#58666B", va="bottom")
    for index, (y, row) in enumerate(zip(positions, rows)):
        color = "#007D78" if index == 0 else "#263238"
        values.text(0.03, y,
                    f"{row['delta']:+.2f}  [{row['low']:+.2f}, {row['high']:+.2f}]",
                    fontsize=10, weight="bold" if index == 0 else "normal",
                    color=color, ha="left", va="center")

    figure.text(0.055, 0.07,
                "Positive values favor the medical models. Overall is the primary analysis; task rows are secondary.",
                fontsize=8.7, color="#58666B")

    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(output / f"pooled_fine_tuning_gain_95ci.{extension}",
                       dpi=300, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="pooled_fine_tuning_gain.csv")
    parser.add_argument("output", type=Path, help="Destination directory")
    args = parser.parse_args()
    draw(read_results(args.csv), args.output)
    print(args.output / "pooled_fine_tuning_gain_95ci.png")
    print(args.output / "pooled_fine_tuning_gain_95ci.pdf")


if __name__ == "__main__":
    main()
