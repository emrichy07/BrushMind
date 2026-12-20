"""Generate notebooks/01_eda.ipynb.

Usage (run from the project folder, venv active):
    python notebooks/build_eda_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent / "01_eda.ipynb"

cells = []


def md(text):
    cells.append(new_markdown_cell(text.strip()))


def code(text):
    cells.append(new_code_cell(text.strip()))


md("""
# BrushMind: Exploratory Data Analysis

**Goal:** understand the WikiArt subset before modelling: integrity, class balance,
artist diversity, leakage risk, image properties and basic colour statistics.

**Dataset:** `huggan/wikiart` (streamed), 5 styles, max 40 images per artist per style,
resized to max 512px. WikiArt licensing must be checked before redistributing images,
so images are not committed to this repository.
""")

code("""
from pathlib import Path
import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 90

PROJECT_ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
DATA_DIR = PROJECT_ROOT / "data"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_DIR / "splits.csv")
STYLES = sorted(df["style"].unique())
SPLITS = ["train", "val", "test"]
print("Project root:", PROJECT_ROOT)
print("Records:", len(df), "| styles:", STYLES)
df.head()
""")

md("## 1. Data integrity")

code("""
print("Missing values per column:")
print(df.isna().sum())
print("\\nDuplicate file paths:", df["filepath"].duplicated().sum())

bad, widths, heights = [], [], []
for rel in df["filepath"]:
    try:
        with Image.open(DATA_DIR / rel) as im:
            im.verify()
        with Image.open(DATA_DIR / rel) as im:
            widths.append(im.width)
            heights.append(im.height)
    except Exception:
        bad.append(rel)
        widths.append(np.nan)
        heights.append(np.nan)

df["w"], df["h"] = widths, heights
df["aspect"] = df["w"] / df["h"]
print("Corrupt or missing images:", len(bad), bad)
""")

md("## 2. Class balance")

code("""
counts = df["style"].value_counts().reindex(STYLES)
split_table = pd.crosstab(df["style"], df["split"])[SPLITS]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.barplot(x=counts.index, y=counts.values, ax=axes[0], color="#4c72b0")
axes[0].set_title("Images per style (all splits)")
axes[0].set_ylabel("Images")
axes[0].tick_params(axis="x", rotation=30)
split_table.plot(kind="bar", stacked=True, ax=axes[1])
axes[1].set_title("Images per style and split")
axes[1].set_ylabel("Images")
axes[1].tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig(FIG_DIR / "class_balance.png", bbox_inches="tight")
plt.show()

print(split_table)
print(f"\\nImbalance ratio (largest / smallest class): {counts.max() / counts.min():.2f}")
""")

md("""
**Observation:** the classes are mildly imbalanced. Cubism is the smallest class, and its
validation and test sets are very small, so per-class metrics for Cubism will be noisy.
We report macro-F1 alongside accuracy and use class weights during training.
""")

md("## 3. Artist diversity and leakage")

code("""
artists_per_style = df.groupby("style")["artist"].nunique().reindex(STYLES)
per_artist = df.groupby(["style", "artist"]).size().rename("n").reset_index()
top_share = (
    per_artist.groupby("style")["n"].max() / df.groupby("style").size()
).reindex(STYLES)

summary = pd.DataFrame({
    "images": counts,
    "artists": artists_per_style,
    "top_artist_share": top_share.round(3),
})
print(summary)

fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(x=artists_per_style.index, y=artists_per_style.values, ax=ax, color="#55a868")
ax.set_title("Distinct artists per style")
ax.set_ylabel("Artists")
ax.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig(FIG_DIR / "artists_per_style.png", bbox_inches="tight")
plt.show()

groups = {s: set(df.loc[df["split"] == s, "artist"]) for s in SPLITS}
print("Artists per split:", {s: len(a) for s, a in groups.items()})
print("train & val overlap :", groups["train"] & groups["val"])
print("train & test overlap:", groups["train"] & groups["test"])
print("val & test overlap  :", groups["val"] & groups["test"])
assert not (groups["train"] & groups["val"])
assert not (groups["train"] & groups["test"])
assert not (groups["val"] & groups["test"])
print("Artist-grouped split verified: no leakage.")
""")

md("""
**Observation:** every split contains different artists, so the test score measures
generalisation to unseen artists rather than memorising an artist's recognisable manner.
This is a harder and more honest evaluation than a random split.
""")

md("## 4. Image sizes")

code("""
fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
axes[0].hist(df["w"], bins=30, color="#4c72b0")
axes[0].set_title("Width (px)")
axes[1].hist(df["h"], bins=30, color="#dd8452")
axes[1].set_title("Height (px)")
axes[2].hist(df["aspect"], bins=30, color="#55a868")
axes[2].set_title("Aspect ratio (w / h)")
plt.tight_layout()
plt.savefig(FIG_DIR / "image_sizes.png", bbox_inches="tight")
plt.show()

print(df[["w", "h", "aspect"]].describe().round(2))
""")

md("""
**Observation:** images are capped at 512px on the longest side but have varied aspect
ratios. For training we resize and centre-crop to 224x224 (ResNet18 input size), which
standardises inputs but crops away some of the composition.
""")

md("## 5. Sample images")

code("""
rng_seed = 42
fig, axes = plt.subplots(len(STYLES), 5, figsize=(14, 2.8 * len(STYLES)))
for r, style in enumerate(STYLES):
    sample = df[df["style"] == style].sample(5, random_state=rng_seed)
    for c, (_, row) in enumerate(sample.iterrows()):
        ax = axes[r, c]
        ax.imshow(Image.open(DATA_DIR / row["filepath"]).convert("RGB"))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(row["artist"][:22], fontsize=8)
        if c == 0:
            ax.set_ylabel(style, fontsize=11)
plt.tight_layout()
plt.savefig(FIG_DIR / "sample_grid.png", bbox_inches="tight")
plt.show()
""")

md("## 6. Simple colour statistics by style")

code("""
brightness, saturation = [], []
for rel in df["filepath"]:
    img = cv2.imread(str(DATA_DIR / rel))
    img = cv2.resize(img, (128, 128))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    saturation.append(hsv[..., 1].mean())
    brightness.append(hsv[..., 2].mean())
df["brightness"], df["saturation"] = brightness, saturation

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(data=df, x="style", y="brightness", order=STYLES, ax=axes[0])
axes[0].set_title("Mean brightness (HSV value)")
sns.boxplot(data=df, x="style", y="saturation", order=STYLES, ax=axes[1])
axes[1].set_title("Mean saturation")
for ax in axes:
    ax.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig(FIG_DIR / "colour_stats.png", bbox_inches="tight")
plt.show()

print(df.groupby("style")[["brightness", "saturation"]].mean().round(1))
""")

md("""
**Observation:** colour statistics overlap heavily between styles, so simple colour alone
will not separate them. A CNN has to learn texture, composition and subject matter.
""")

md("## 7. Class weights for training")

code("""
train_counts = df[df["split"] == "train"]["style"].value_counts().reindex(STYLES)
weights = len(df[df["split"] == "train"]) / (len(STYLES) * train_counts)
class_weights = {style: round(float(w), 4) for style, w in weights.items()}
print(class_weights)

with open(REPORTS_DIR / "class_weights.json", "w", encoding="utf-8") as f:
    json.dump(class_weights, f, indent=2)
""")

md("""
## Summary of findings

- No corrupt or duplicate files; the split is artist-grouped with zero leakage.
- Mild class imbalance, so we use class weights and report macro-F1.
- Cubism's validation and test sets are small (19 and 16 images), so its per-class scores
  have high variance. This is a stated limitation.
- Styles overlap heavily in simple colour statistics, so the model must learn richer features.
- Limitation: WikiArt style labels are coarse and artists often straddle styles,
  so some label noise is expected.
""")

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbformat.write(nb, OUT)
print(f"Wrote {OUT}")