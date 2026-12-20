"""Unit tests for src/brushmind/preprocessing.py (use tiny synthetic images)."""
import json

import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.brushmind.preprocessing import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    VALID_SPLITS,
    BrushDataset,
    get_class_names,
    get_transforms,
    load_class_weights,
    load_rgb_image,
)


@pytest.fixture
def toy_dataset(tmp_path):
    """Two styles x three splits, one 300x200 image each."""
    data_dir = tmp_path / "data"
    (data_dir / "images").mkdir(parents=True)
    colours = {"Beta": (30, 30, 200), "Alpha": (200, 30, 30)}
    rows = []
    for split in VALID_SPLITS:
        for style, colour in colours.items():
            name = f"{style}_{split}.jpg"
            Image.new("RGB", (300, 200), colour).save(data_dir / "images" / name)
            rows.append({
                "filepath": f"images/{name}",
                "style": style,
                "artist": f"{style}_{split}_artist",
                "width": 300,
                "height": 200,
                "split": split,
            })
    csv_path = data_dir / "splits.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path, data_dir


# ---------- load_rgb_image ----------

def test_load_rgb_image_converts_grayscale_to_rgb(tmp_path):
    path = tmp_path / "gray.png"
    Image.new("L", (40, 30), 128).save(path)
    assert load_rgb_image(path).mode == "RGB"


def test_load_rgb_image_converts_rgba_to_rgb(tmp_path):
    path = tmp_path / "rgba.png"
    Image.new("RGBA", (40, 30), (10, 20, 30, 128)).save(path)
    assert load_rgb_image(path).mode == "RGB"


def test_load_rgb_image_rejects_corrupt_file(tmp_path):
    path = tmp_path / "corrupt.jpg"
    path.write_bytes(b"this is not an image")
    with pytest.raises(ValueError):
        load_rgb_image(path)


def test_load_rgb_image_rejects_missing_file(tmp_path):
    with pytest.raises(ValueError):
        load_rgb_image(tmp_path / "does_not_exist.jpg")


# ---------- transforms ----------

@pytest.mark.parametrize("train", [True, False])
def test_transform_output_shape_and_dtype(train):
    image = Image.new("RGB", (300, 200), (120, 60, 30))
    tensor = get_transforms(train=train)(image)
    assert tensor.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert tensor.dtype == torch.float32


def test_eval_transform_normalises_with_imagenet_stats():
    white = Image.new("RGB", (300, 200), (255, 255, 255))
    tensor = get_transforms(train=False)(white)
    for channel in range(3):
        expected = (1.0 - IMAGENET_MEAN[channel]) / IMAGENET_STD[channel]
        assert tensor[channel].mean().item() == pytest.approx(expected, abs=1e-4)


def test_eval_transform_is_deterministic():
    image = Image.new("RGB", (300, 200), (90, 140, 60))
    transform = get_transforms(train=False)
    assert torch.equal(transform(image), transform(image))


# ---------- dataset ----------

def test_dataset_length_matches_split(toy_dataset):
    csv_path, data_dir = toy_dataset
    for split in VALID_SPLITS:
        ds = BrushDataset(split, splits_csv=csv_path, data_dir=data_dir)
        assert len(ds) == 2


def test_class_names_are_sorted_and_stable(toy_dataset):
    csv_path, _ = toy_dataset
    assert get_class_names(csv_path) == ["Alpha", "Beta"]


def test_dataset_returns_tensor_and_correct_label(toy_dataset):
    csv_path, data_dir = toy_dataset
    ds = BrushDataset("train", transform=get_transforms(train=False),
                      splits_csv=csv_path, data_dir=data_dir)
    for i in range(len(ds)):
        image, label = ds[i]
        style = ds.df.iloc[i]["style"]
        assert image.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
        assert label == ds.class_to_idx[style]
    assert ds.class_to_idx == {"Alpha": 0, "Beta": 1}


def test_dataset_rejects_invalid_split(toy_dataset):
    csv_path, data_dir = toy_dataset
    with pytest.raises(ValueError):
        BrushDataset("holdout", splits_csv=csv_path, data_dir=data_dir)


def test_dataloader_batches_correctly(toy_dataset):
    csv_path, data_dir = toy_dataset
    ds = BrushDataset("val", transform=get_transforms(train=False),
                      splits_csv=csv_path, data_dir=data_dir)
    images, labels = next(iter(DataLoader(ds, batch_size=2)))
    assert images.shape == (2, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert labels.shape == (2,)


def test_no_artist_overlap_in_toy_splits(toy_dataset):
    csv_path, _ = toy_dataset
    df = pd.read_csv(csv_path)
    groups = {s: set(df.loc[df["split"] == s, "artist"]) for s in VALID_SPLITS}
    assert not (groups["train"] & groups["val"])
    assert not (groups["train"] & groups["test"])
    assert not (groups["val"] & groups["test"])


# ---------- class weights ----------

def test_class_weights_follow_class_order(tmp_path):
    path = tmp_path / "weights.json"
    path.write_text(json.dumps({"Alpha": 1.5, "Beta": 0.5}))
    weights = load_class_weights(["Beta", "Alpha"], path=path)
    assert weights.tolist() == [0.5, 1.5]