"""Download a small, artist-diverse WikiArt subset into data/images.

Safe to interrupt (Ctrl+C) at any time: metadata is saved after every image.
Styles no longer in STYLES are pruned from existing data on startup.

Usage (run from the project folder):
    python -m src.brushmind.download_data --fresh                                  # wipe, start over
    python -m src.brushmind.download_data                                          # resume / top up
    python -m src.brushmind.download_data --only Realism,Romanticism --no-skip     # top up new styles only
"""
import argparse
import csv
import io
import json
import shutil
from collections import defaultdict
from pathlib import Path

from datasets import Image as HFImage
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
METADATA_PATH = DATA_DIR / "metadata.csv"
PROGRESS_PATH = DATA_DIR / "progress.json"

DATASET_NAME = "huggan/wikiart"
STYLES = [
    "Impressionism",
    "Baroque",
    "Cubism",
    "Realism",
    "Romanticism",
]
FIELDS = ["filepath", "style", "artist", "width", "height"]
MAX_SIDE = 512
SEED = 42


def label_name(feature, value):
    """Turn a ClassLabel integer into its text name (or str() if not a ClassLabel)."""
    names = getattr(feature, "names", None)
    return names[value] if names is not None else str(value)


def prune_unused_styles():
    """Remove rows and image files for styles that are no longer in STYLES."""
    with open(METADATA_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keep = [r for r in rows if r["style"] in STYLES]
    removed = [r for r in rows if r["style"] not in STYLES]
    for r in removed:
        path = DATA_DIR / r["filepath"]
        if path.exists():
            path.unlink()
    with open(METADATA_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(keep)
    if removed:
        print(f"Pruned {len(removed)} images from styles no longer in use.")


def load_existing():
    """Rebuild counters from metadata.csv so a resumed run continues correctly."""
    style_counts = defaultdict(int)
    artist_counts = defaultdict(int)
    n_rows = 0
    with open(METADATA_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            style_counts[row["style"]] += 1
            artist_counts[(row["style"], row["artist"])] += 1
            n_rows += 1
    scanned = 0
    if PROGRESS_PATH.exists():
        scanned = json.loads(PROGRESS_PATH.read_text())["scanned"]
    return style_counts, artist_counts, scanned, n_rows


def save_progress(scanned):
    PROGRESS_PATH.write_text(json.dumps({"scanned": scanned}))


def main():
    parser = argparse.ArgumentParser(description="Download a WikiArt subset.")
    parser.add_argument("--quota", type=int, default=200, help="images per style")
    parser.add_argument("--cap", type=int, default=40, help="max images per artist per style")
    parser.add_argument("--fresh", action="store_true", help="wipe existing data and start over")
    parser.add_argument("--only", type=str, default=None,
                        help="comma-separated styles to download (others left untouched)")
    parser.add_argument("--no-skip", action="store_true",
                        help="read the stream from the start instead of fast-forwarding")
    args = parser.parse_args()

    active = STYLES
    if args.only:
        active = [s.strip() for s in args.only.split(",")]
        unknown = [s for s in active if s not in STYLES]
        if unknown:
            raise SystemExit(f"--only styles must be in STYLES. Unknown: {unknown}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.fresh or not METADATA_PATH.exists():
        if IMAGE_DIR.exists():
            shutil.rmtree(IMAGE_DIR)
        IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        with open(METADATA_PATH, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
        save_progress(0)
        style_counts, artist_counts, scanned, n_rows = defaultdict(int), defaultdict(int), 0, 0
        print("Starting fresh.")
    else:
        prune_unused_styles()
        style_counts, artist_counts, scanned, n_rows = load_existing()
        print(f"Resuming: {n_rows} images already saved, {scanned} examples already scanned.")

    if args.no_skip:
        scanned = 0  # do not fast-forward; new styles cannot duplicate saved images

    ds = load_dataset(DATASET_NAME, split="train", streaming=True)
    style_feature = ds.features["style"]
    artist_feature = ds.features["artist"]

    available = getattr(style_feature, "names", None)
    if available is not None:
        missing = [s for s in STYLES if s not in available]
        if missing:
            raise SystemExit(f"Style names not found: {missing}\nAvailable: {available}")

    # decode=False: only decode the images we actually keep (much faster scanning).
    ds = ds.cast_column("image", HFImage(decode=False))
    ds = ds.shuffle(seed=SEED, buffer_size=1000)
    if scanned:
        ds = ds.skip(scanned)  # same seed, so this continues the same stream

    target_total = args.quota * len(active)
    initial = sum(style_counts[s] for s in active)
    progress = tqdm(total=target_total, initial=initial, desc="Saving images")
    skipped_corrupt = 0

    csv_file = open(METADATA_PATH, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=FIELDS)

    try:
        if all(style_counts[s] >= args.quota for s in active):
            print("Quotas already full.")
            return

        for example in ds:
            scanned += 1
            if scanned % 500 == 0:
                save_progress(scanned)

            style = label_name(style_feature, example["style"])
            if style not in active or style_counts[style] >= args.quota:
                continue

            artist = label_name(artist_feature, example["artist"])
            if not artist or artist.lower() == "unknown":
                continue  # an "unknown" group would break artist-grouped splitting
            if artist_counts[(style, artist)] >= args.cap:
                continue

            try:
                image = Image.open(io.BytesIO(example["image"]["bytes"])).convert("RGB")
                image.thumbnail((MAX_SIDE, MAX_SIDE))
                filename = f"{style}_{style_counts[style]:04d}.jpg"
                image.save(IMAGE_DIR / filename, "JPEG", quality=90)
            except Exception as error:  # corrupt or undecodable image
                skipped_corrupt += 1
                print(f"Skipped corrupt image ({style}, {artist}): {error}")
                continue

            writer.writerow({
                "filepath": f"images/{filename}",
                "style": style,
                "artist": artist,
                "width": image.width,
                "height": image.height,
            })
            csv_file.flush()
            style_counts[style] += 1
            artist_counts[(style, artist)] += 1
            progress.update(1)
            progress.set_postfix(scanned=scanned)

            if all(style_counts[s] >= args.quota for s in active):
                break
    finally:
        csv_file.close()
        save_progress(scanned)
        progress.close()

    print("\n--- Download summary ---")
    print(f"Examples scanned this run: {scanned}")
    print(f"Corrupt images skipped this run: {skipped_corrupt}")
    for style in STYLES:
        n_artists = len({a for (s, a) in artist_counts if s == style})
        print(f"{style:15s} images={style_counts[style]:4d}  artists={n_artists}")
    print(f"Metadata: {METADATA_PATH}")


if __name__ == "__main__":
    main()