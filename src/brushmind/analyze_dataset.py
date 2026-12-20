"""Measure every image in the dataset and compare styles.

Usage (run from the project folder, venv active):
    python -m src.brushmind.analyze_dataset
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from tqdm import tqdm

from .analysis import analyze_image
from .preprocessing import DATA_DIR, SPLITS_PATH

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
METRICS = ["edge_density", "texture_variation", "orientation_coherence"]
SEED = 42


def eta_squared(values, groups):
    """Share of a metric's variance explained by group membership (0 to 1)."""
    overall = values.mean()
    ss_total = float(((values - overall) ** 2).sum())
    if ss_total == 0:
        return 0.0
    ss_between = sum(len(g) * (g.mean() - overall) ** 2
                     for _, g in values.groupby(groups))
    return float(ss_between / ss_total)


def plot_boxplots(metrics, styles, path):
    fig, axes = plt.subplots(1, len(METRICS), figsize=(15, 4))
    for ax, name in zip(axes, METRICS):
        sns.boxplot(data=metrics, x="style", y=name, order=styles, ax=ax)
        ax.set_title(name.replace("_", " ").capitalize())
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_examples(df, styles, path):
    keys = ["resized", "edges", "texture", "orientation"]
    titles = ["Painting", "Edges (Canny)", "Texture variation", "Stroke orientation"]
    fig, axes = plt.subplots(len(styles), 4, figsize=(13, 3.1 * len(styles)))
    for r, style in enumerate(styles):
        row = df[df["style"] == style].sample(1, random_state=SEED).iloc[0]
        images = analyze_image(DATA_DIR / row["filepath"])["images"]
        for c, key in enumerate(keys):
            ax = axes[r, c]
            ax.imshow(images[key])
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c])
            if c == 0:
                ax.set_ylabel(style, fontsize=11)
    fig.suptitle("Orientation map: hue = dominant stroke direction, "
                 "brightness = gradient strength", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    REPORTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SPLITS_PATH)
    styles = sorted(df["style"].unique())

    rows = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Analysing images"):
        result = analyze_image(DATA_DIR / row["filepath"])
        rows.append({"filepath": row["filepath"], "style": row["style"],
                     "artist": row["artist"], "split": row["split"],
                     **result["metrics"]})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(REPORTS_DIR / "image_metrics.csv", index=False)

    summary = metrics.groupby("style")[METRICS].agg(["mean", "std"]).round(3)
    print("\nPer-style mean and standard deviation:")
    print(summary.to_string())
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.to_csv(REPORTS_DIR / "image_analysis_summary.csv")

    eta = {name: round(eta_squared(metrics[name], metrics["style"]), 3)
           for name in METRICS}
    with open(REPORTS_DIR / "image_analysis_eta_squared.json", "w", encoding="utf-8") as f:
        json.dump(eta, f, indent=2)
    print("\nShare of variance explained by style (eta-squared):", eta)

    plot_boxplots(metrics, styles, FIG_DIR / "image_analysis_by_style.png")
    plot_examples(df, styles, FIG_DIR / "analysis_examples.png")
    print("\nSaved reports/image_metrics.csv, image_analysis_summary.csv, "
          "image_analysis_eta_squared.json and two figures in reports/figures/.")


if __name__ == "__main__":
    main()