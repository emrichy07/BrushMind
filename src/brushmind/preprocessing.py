"""Image loading, transforms and the PyTorch dataset for BrushMind."""
import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_PATH = DATA_DIR / "splits.csv"
CLASS_WEIGHTS_PATH = PROJECT_ROOT / "reports" / "class_weights.json"

IMAGE_SIZE = 224
RESIZE_SIZE = 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VALID_SPLITS = ("train", "val", "test")


def load_rgb_image(path):
    """Open an image and return it as a 3-channel RGB PIL image.

    Grayscale, palette and RGBA images are converted to RGB.
    Raises ValueError if the file is missing or cannot be decoded.
    """
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except OSError as error:  # covers missing files and unidentifiable images
        raise ValueError(f"Cannot read image: {path}") from error


def get_transforms(train):
    """Return the torchvision transform pipeline.

    Training: random crop + horizontal flip (no colour jitter, because colour
    palette is a genuine style cue). Evaluation: deterministic resize + centre crop.
    """
    normalise = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalise,
        ])
    return transforms.Compose([
        transforms.Resize(RESIZE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        normalise,
    ])


def get_class_names(splits_csv=SPLITS_PATH):
    """Sorted list of style names; the index in this list is the class label."""
    df = pd.read_csv(splits_csv)
    return sorted(df["style"].unique())


class BrushDataset(Dataset):
    """Paintings from one split (train / val / test) of splits.csv."""

    def __init__(self, split, transform=None, splits_csv=SPLITS_PATH,
                 data_dir=DATA_DIR, class_names=None):
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got '{split}'")

        df = pd.read_csv(splits_csv)
        self.class_names = list(class_names) if class_names else sorted(df["style"].unique())
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}

        self.df = df[df["split"] == split].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"No records found for split '{split}'")

        self.data_dir = Path(data_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image = load_rgb_image(self.data_dir / row["filepath"])
        if self.transform is not None:
            image = self.transform(image)
        return image, self.class_to_idx[row["style"]]


def load_class_weights(class_names, path=CLASS_WEIGHTS_PATH):
    """Class weights as a float tensor, ordered to match class_names."""
    with open(path, encoding="utf-8") as f:
        weights = json.load(f)
    return torch.tensor([weights[name] for name in class_names], dtype=torch.float32)


def make_dataloaders(batch_size=32, num_workers=0):
    """Build train/val/test DataLoaders. num_workers=0 is safest on Windows."""
    class_names = get_class_names()
    loaders = {}
    for split in VALID_SPLITS:
        dataset = BrushDataset(
            split,
            transform=get_transforms(train=(split == "train")),
            class_names=class_names,
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
        )
    return loaders, class_names