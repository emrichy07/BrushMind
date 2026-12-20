"""Verify images and create artist-grouped train/val/test splits.

Usage (run from the 01-brushmind folder):
    python -m src.brushmind.split_data
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
METADATA_PATH = DATA_DIR / "metadata.csv"
SPLITS_PATH = DATA_DIR / "splits.csv"
SEED = 42


def find_bad_images(df):
    """Return filepaths that are missing or cannot be opened/verified."""
    bad = []
    for rel_path in tqdm(df["filepath"], desc="Verifying images"):
        try:
            with Image.open(DATA_DIR / rel_path) as img:
                img.verify()
        except Exception:
            bad.append(rel_path)
    return bad


def make_splits(df, seed=SEED):
    """60/20/20 split, stratified by style, grouped by artist (no artist overlap)."""
    df = df.reset_index(drop=True)

    # Step 1: hold out ~20% of artists as the test set.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(
        outer.split(np.zeros(len(df)), df["style"], groups=df["artist"])
    )
    trainval = df.iloc[trainval_idx].reset_index(drop=True)
    test = df.iloc[test_idx].copy()

    # Step 2: from the remaining 80%, hold out 25% (= 20% overall) for validation.
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    train_idx, val_idx = next(
        inner.split(np.zeros(len(trainval)), trainval["style"],
                    groups=trainval["artist"])
    )
    train = trainval.iloc[train_idx].copy()
    val = trainval.iloc[val_idx].copy()

    train["split"], val["split"], test["split"] = "train", "val", "test"
    return pd.concat([train, val, test], ignore_index=True)


def check_no_leakage(df):
    """Fail loudly if any artist appears in more than one split."""
    groups = {s: set(df.loc[df["split"] == s, "artist"]) for s in ["train", "val", "test"]}
    assert not (groups["train"] & groups["val"]), "Artist leakage: train/val"
    assert not (groups["train"] & groups["test"]), "Artist leakage: train/test"
    assert not (groups["val"] & groups["test"]), "Artist leakage: val/test"

    all_styles = set(df["style"])
    for split, _ in groups.items():
        present = set(df.loc[df["split"] == split, "style"])
        assert present == all_styles, f"Split '{split}' is missing styles: {all_styles - present}"
    return {s: len(a) for s, a in groups.items()}


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(METADATA_PATH)
    print(f"Loaded {len(df)} records from metadata.csv")

    bad = find_bad_images(df)
    if bad:
        print(f"Removing {len(bad)} unreadable images: {bad}")
        df = df[~df["filepath"].isin(bad)].reset_index(drop=True)

    split_df = make_splits(df)
    artists_per_split = check_no_leakage(split_df)
    split_df.to_csv(SPLITS_PATH, index=False)

    table = pd.crosstab(split_df["style"], split_df["split"])[["train", "val", "test"]]
    table.to_csv(REPORTS_DIR / "split_summary.csv")

    quality = {
        "total_records": int(len(df) + len(bad)),
        "unreadable_removed": bad,
        "usable_images": int(len(split_df)),
        "images_per_split": split_df["split"].value_counts().to_dict(),
        "artists_per_split": artists_per_split,
        "artist_leakage": False,
        "seed": SEED,
    }
    with open(REPORTS_DIR / "data_quality.json", "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2)

    print("\nImages per style and split:")
    print(table)
    print(f"\nArtists per split: {artists_per_split}")
    print("No artist leakage detected. Saved data/splits.csv and reports/.")


if __name__ == "__main__":
    main()