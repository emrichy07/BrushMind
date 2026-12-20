"""Train ResNet18 on the BrushMind subset (two-phase transfer learning).

Usage (run from the project folder, venv active):
    python -m src.brushmind.train --epochs 2 --freeze-epochs 1 --subset 64 --tag smoke
    python -m src.brushmind.train --epochs 12 --freeze-epochs 3 --tag baseline
    python -m src.brushmind.train --epochs 12 --freeze-epochs 3 --finetune-scope layer4 \
        --label-smoothing 0.1 --weight-decay 0.01 --lr-finetune 5e-5 --tag reg_layer4

The test split is never used here; the best epoch is chosen on validation macro-F1.
"""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset

from .model import build_model, set_backbone_trainable
from .preprocessing import (
    BrushDataset,
    get_class_names,
    get_transforms,
    load_class_weights,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(split, batch_size, subset, class_names):
    dataset = BrushDataset(
        split,
        transform=get_transforms(train=(split == "train")),
        class_names=class_names,
    )
    if subset:
        size = subset if split == "train" else max(subset // 2, 8)
        size = min(size, len(dataset))
        rng = np.random.default_rng(SEED)
        indices = rng.choice(len(dataset), size=size, replace=False).tolist()
        dataset = Subset(dataset, indices)
    return DataLoader(dataset, batch_size=batch_size,
                      shuffle=(split == "train"), num_workers=0)


def bn_layers_to_freeze(model, frozen, scope):
    """BatchNorm layers that must stay in eval mode so their statistics don't drift.

    Backbone frozen: all of them. Fine-tuning layer4 only: those outside layer4.
    """
    if frozen:
        return [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if scope == "layer4":
        return [m for name, m in model.named_modules()
                if isinstance(m, nn.BatchNorm2d) and not name.startswith("layer4")]
    return []


def run_epoch(model, loader, criterion, device, optimizer=None, bn_to_freeze=()):
    """One pass over the loader. Trains if an optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    for module in bn_to_freeze:
        module.eval()

    total_loss, predictions, targets = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            predictions.extend(outputs.argmax(dim=1).cpu().tolist())
            targets.extend(labels.cpu().tolist())

    n = len(targets)
    accuracy = float(np.mean(np.array(predictions) == np.array(targets)))
    macro_f1 = float(f1_score(targets, predictions, average="macro", zero_division=0))
    return total_loss / n, accuracy, macro_f1


def plot_history(history, freeze_epochs, path):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="o", label="val")
    axes[0].set_title("Loss")
    axes[1].plot(epochs, [h["train_f1"] for h in history], marker="o", label="train")
    axes[1].plot(epochs, [h["val_f1"] for h in history], marker="o", label="val")
    axes[1].set_title("Macro-F1")
    for ax in axes:
        ax.set_xlabel("Epoch")
        if 0 < freeze_epochs < max(epochs):
            ax.axvline(freeze_epochs + 0.5, color="grey", linestyle="--",
                       label="unfreeze backbone")
        ax.legend()
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train BrushMind ResNet18.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--freeze-epochs", type=int, default=3,
                        help="epochs with the backbone frozen (classifier only)")
    parser.add_argument("--finetune-scope", choices=["all", "layer4"], default="all",
                        help="which layers train after the freeze phase")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--subset", type=int, default=0,
                        help="use only N training images (smoke tests)")
    parser.add_argument("--tag", type=str, default="",
                        help="suffix for output files, e.g. 'smoke'")
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    class_names = get_class_names()
    loaders = {
        split: make_loader(split, args.batch_size, args.subset, class_names)
        for split in ("train", "val")
    }
    print(f"Classes: {class_names}")
    print(f"Train images: {len(loaders['train'].dataset)} | "
          f"Val images: {len(loaders['val'].dataset)}")

    model = build_model(len(class_names), pretrained=True).to(device)
    class_weights = load_class_weights(class_names).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights,
                                    label_smoothing=args.label_smoothing)

    suffix = f"_{args.tag}" if args.tag else ""
    MODELS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = MODELS_DIR / f"brushmind_resnet18{suffix}.pt"

    history, best_f1, best_epoch, stale = [], -1.0, 0, 0
    optimizer, scheduler, bn_to_freeze = None, None, []
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        frozen = epoch <= args.freeze_epochs

        # (Re)build the optimizer at the start of each phase.
        if epoch == 1 or epoch == args.freeze_epochs + 1:
            set_backbone_trainable(model, not frozen,
                                   last_block_only=(args.finetune_scope == "layer4"))
            trainable = [p for p in model.parameters() if p.requires_grad]
            lr = args.lr_head if frozen else args.lr_finetune
            optimizer = AdamW(trainable, lr=lr, weight_decay=args.weight_decay)
            scheduler = None
            if not frozen:
                scheduler = CosineAnnealingLR(
                    optimizer, T_max=max(args.epochs - args.freeze_epochs, 1)
                )
            bn_to_freeze = bn_layers_to_freeze(model, frozen, args.finetune_scope)
            phase = "classifier only" if frozen else f"fine-tune ({args.finetune_scope})"
            print(f"\n--- Phase: {phase} (lr={lr}) ---")

        train_loss, train_acc, train_f1 = run_epoch(
            model, loaders["train"], criterion, device,
            optimizer=optimizer, bn_to_freeze=bn_to_freeze)
        val_loss, val_acc, val_f1 = run_epoch(
            model, loaders["val"], criterion, device)
        if scheduler is not None:
            scheduler.step()

        history.append({
            "epoch": epoch, "phase": "frozen" if frozen else "finetune",
            "train_loss": train_loss, "train_acc": train_acc, "train_f1": train_f1,
            "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1,
        })
        print(f"Epoch {epoch:2d}/{args.epochs} | "
              f"train loss {train_loss:.3f} acc {train_acc:.3f} f1 {train_f1:.3f} | "
              f"val loss {val_loss:.3f} acc {val_acc:.3f} f1 {val_f1:.3f}")

        if val_f1 > best_f1:
            best_f1, best_epoch, stale = val_f1, epoch, 0
            torch.save({
                "model_state": model.state_dict(),
                "class_names": class_names,
                "epoch": epoch,
                "val_macro_f1": val_f1,
            }, checkpoint_path)
            print(f"  saved best model (val macro-F1 {val_f1:.3f})")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping: no val improvement for {args.patience} epochs.")
                break

    elapsed = time.time() - start
    plot_history(history, args.freeze_epochs, FIG_DIR / f"training_curves{suffix}.png")
    with open(REPORTS_DIR / f"training_history{suffix}.json", "w", encoding="utf-8") as f:
        json.dump({
            "config": vars(args),
            "seed": SEED,
            "device": str(device),
            "class_names": class_names,
            "class_weights": class_weights.cpu().tolist(),
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
            "train_seconds": round(elapsed, 1),
            "history": history,
        }, f, indent=2)

    print(f"\nBest epoch: {best_epoch} (val macro-F1 {best_f1:.3f})")
    print(f"Training time: {elapsed / 60:.1f} min")
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()