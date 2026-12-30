"""Draw the summary figure for the robustness tests.

The robustness script runs in the torch environment, which does not have
matplotlib. This small plotting script uses the base Python environment, which
does have matplotlib. It only reads reports/robustness_metrics.json and saves
figures/06_robustness.png. Nothing is re-trained or re-evaluated here.

Run from the project root:
    /opt/anaconda3/bin/python src/plot_robustness.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ACCURACY_COLOR = "#4c78a8"
MACRO_F1_COLOR = "#f58518"
CHANCE_COLOR = "#8c8c8c"
TEXT_COLOR = "#222222"
MUTED_TEXT = "#555555"
GRID_COLOR = "#d9d9d9"

# One panel for each kind of corruption.
PANELS = [
    {
        "family": "gaussian_blur",
        "title": "Gaussian blur",
        "xlabel": "Blur radius (pixels)",
    },
    {
        "family": "gaussian_noise",
        "title": "Gaussian noise",
        "xlabel": "Noise standard deviation (0-1 pixel scale)",
    },
    {
        "family": "brightness",
        "title": "Brightness change",
        "xlabel": "Brightness multiplier (clean = 1.0)",
    },
    {
        "family": "contrast",
        "title": "Contrast change",
        "xlabel": "Contrast factor around the patch mean (clean = 1.0)",
    },
]


def tick_label(condition):
    """Short label for the x-axis: the parameter value, or 'clean'."""
    if condition["family"] == "clean":
        return "clean"
    if condition["family"] == "gaussian_blur":
        return f"{condition['parameters']['radius_px']:g}"
    if condition["family"] == "gaussian_noise":
        return f"{condition['parameters']['std']:g}"
    return f"{condition['parameters']['factor']:g}"


def panel_conditions(report, family):
    """Conditions shown in one panel, in order from mild to strong."""
    clean = next(condition for condition in report["conditions"] if condition["family"] == "clean")
    corrupted = [condition for condition in report["conditions"] if condition["family"] == family]
    if family in ("gaussian_blur", "gaussian_noise"):
        # The clean score is the anchor at zero blur / zero noise.
        return [clean] + corrupted
    # Brightness and contrast go in both directions around the clean value of 1.0.
    lower = [condition for condition in corrupted if condition["parameters"]["factor"] < 1]
    higher = [condition for condition in corrupted if condition["parameters"]["factor"] > 1]
    return lower + [clean] + higher


def draw_panel(ax, report, panel, show_legend=False):
    conditions = panel_conditions(report, panel["family"])
    positions = list(range(len(conditions)))
    accuracy = [condition["accuracy"] * 100 for condition in conditions]
    macro_f1 = [condition["macro_f1"] * 100 for condition in conditions]
    chance = report["chance_accuracy"] * 100
    labels = [tick_label(condition) for condition in conditions]

    # A light vertical band behind the clean score so it is easy to find.
    clean_position = labels.index("clean")
    ax.axvspan(clean_position - 0.32, clean_position + 0.32, color="#efefef", zorder=0)

    ax.axhline(chance, color=CHANCE_COLOR, linestyle=(0, (2, 2)), linewidth=1.3, zorder=1,
               label=f"Random guessing ({chance:.1f}%)")

    ax.plot(positions, accuracy, color=ACCURACY_COLOR, marker="o", markersize=7, linewidth=2.2,
            markeredgecolor="white", markeredgewidth=0.8, label="Accuracy", zorder=3)
    ax.plot(positions, macro_f1, color=MACRO_F1_COLOR, marker="s", markersize=6.5, linewidth=2.2,
            markeredgecolor="white", markeredgewidth=0.8, label="Macro F1", zorder=3)

    label_box = {"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.78}
    for position, value in zip(positions, accuracy):
        ax.annotate(f"{value:.1f}", (position, value), textcoords="offset points", xytext=(0, 8),
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=ACCURACY_COLOR,
                    bbox=label_box, zorder=4)
    for position, value in zip(positions, macro_f1):
        ax.annotate(f"{value:.1f}", (position, value), textcoords="offset points", xytext=(0, -9),
                    ha="center", va="top", fontsize=8.5, fontweight="bold", color=MACRO_F1_COLOR,
                    bbox=label_box, zorder=4)

    ax.set_title(panel["title"], fontsize=13, fontweight="bold", loc="left", color=TEXT_COLOR, pad=8)
    ax.set_xlabel(panel["xlabel"], fontsize=9.5, color=TEXT_COLOR)
    ax.set_xlim(-0.55, len(conditions) - 0.45)
    ax.set_ylim(-5, 90)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=9, color=TEXT_COLOR)
    for tick, label in zip(ax.get_xticklabels(), labels):
        if label == "clean":
            tick.set_fontweight("bold")
    ax.tick_params(axis="y", labelsize=9, colors=TEXT_COLOR)
    ax.tick_params(axis="both", length=0)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#999999")

    if show_legend:
        legend = ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.95,
                           edgecolor="#cccccc", borderpad=0.6, handlelength=1.8)
        legend.set_zorder(6)


def make_figure(report, output_path):
    figure, axes = plt.subplots(2, 2, figsize=(13.5, 10.0))
    figure.patch.set_facecolor("white")

    for index, (ax, panel) in enumerate(zip(axes.flat, PANELS)):
        draw_panel(ax, report, panel, show_legend=(index == 0))

    for row in range(2):
        axes[row, 0].set_ylabel("Score (%)", fontsize=10, color=TEXT_COLOR)

    clean = next(condition for condition in report["conditions"] if condition["family"] == "clean")
    figure.suptitle("Robustness of the stronger CNN on PathMNIST test images", fontsize=16,
                    fontweight="bold", color=TEXT_COLOR, y=0.975)
    subtitle = (
        "The model was trained on clean patches only. Each panel changes one thing about the same "
        f"{report['test_images']:,} test images. Clean test set: accuracy {clean['accuracy'] * 100:.1f}%, "
        f"macro F1 {clean['macro_f1']:.3f}. Higher is better."
    )
    figure.text(0.5, 0.938, subtitle, ha="center", va="top", fontsize=10.5, color=MUTED_TEXT)

    figure.tight_layout(rect=(0.01, 0.01, 0.99, 0.905), h_pad=2.4, w_pad=2.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, facecolor="white")
    plt.close(figure)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Draw figures/06_robustness.png from the robustness metrics JSON.")
    parser.add_argument("--report", type=Path, default=Path("reports/robustness_metrics.json"))
    parser.add_argument("--figure", type=Path, default=Path("figures/06_robustness.png"))
    args = parser.parse_args()

    with args.report.open() as handle:
        report = json.load(handle)

    output_path = make_figure(report, args.figure)
    print("Saved figure to", output_path)


if __name__ == "__main__":
    main()
