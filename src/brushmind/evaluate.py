"""Evaluate a trained BrushMind checkpoint on one split (default: test).

Usage (run from the project folder, venv active):
    python -m src.brushmind.evaluate --split val                      # sanity check
    python -m src.brushmind.evaluate --split test --save-final        # final, run ONCE

The test split must only be evaluated after the final model has been chosen on validation.
"""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader

from .model import load_checkpoint
from .preprocessing import BrushDataset, get_transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
DEFAULT_CHECKPOINT = MODELS_DIR / "brushmind_resnet18_reg_layer4.pt"
FINAL_WEIGHTS = MODELS_DIR / "brushmind_resnet18.pt"
SEED = 42


def compute_metrics(y_true, y_pred, class_names):
    """Accuracy, macro-F1, per-class report and confusion matrix."""
    labels = list(range(len(class_names)))
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names,
        output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels,
                                   average="macro", zero_division=0)),
        "per_class": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def majority_baseline(y_true):
    """Accuracy of always predicting the most common class in y_true."""
    counts = np.bincount(np.asarray(y_true))
    return float(counts.max() / counts.sum())


def bootstrap_macro_f1_ci(y_true, y_pred, n_boot=1000, seed=SEED):
    """95% bootstrap interval for macro-F1, resampling images (not artists)."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), size=len(y_true))
        scores.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


@torch.no_grad()
def predict(model, loader, device):
    """Return true labels, predicted labels and the confidence of each prediction."""
    y_true, y_pred, confidence = [], [], []
    for images, labels in loader:
        probs = torch.softmax(model(images.to(device)), dim=1).cpu()
        conf, pred = probs.max(dim=1)
        y_true.extend(labels.tolist())
        y_pred.extend(pred.tolist())
        confidence.extend(conf.tolist())
    return np.array(y_true), np.array(y_pred), np.array(confidence)


def plot_confusion(cm, class_names, path, title):
    cm = np.asarray(cm)
    normalised = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=class_names, yticklabels=class_names)
    axes[0].set_title(f"{title}: counts")
    sns.heatmap(normalised, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                ax=axes[1], xticklabels=class_names, yticklabels=class_names)
    axes[1].set_title(f"{title}: row-normalised (recall)")
    for ax in axes:
        ax.set_xlabel("Predicted style")
        ax.set_ylabel("True style")
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a BrushMind checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save-final", action="store_true",
                        help="copy the checkpoint to models/brushmind_resnet18.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_checkpoint(args.checkpoint, device=device)

    dataset = BrushDataset(args.split, transform=get_transforms(train=False),
                           class_names=class_names)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"Checkpoint: {args.checkpoint.name} | split: {args.split} | "
          f"images: {len(dataset)}")

    y_true, y_pred, confidence = predict(model, loader, device)
    metrics = compute_metrics(y_true, y_pred, class_names)
    ci_low, ci_high = bootstrap_macro_f1_ci(y_true, y_pred)

    results = {
        "checkpoint": args.checkpoint.name,
        "split": args.split,
        "n_images": int(len(y_true)),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "macro_f1_95ci": [ci_low, ci_high],
        "baseline_chance_accuracy": 1.0 / len(class_names),
        "baseline_majority_accuracy": majority_baseline(y_true),
        "per_class": metrics["per_class"],
        "confusion_matrix": metrics["confusion_matrix"],
        "class_names": class_names,
    }

    REPORTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / f"{args.split}_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    predictions = dataset.df[["filepath", "artist"]].copy()
    predictions["true_style"] = [class_names[i] for i in y_true]
    predictions["predicted_style"] = [class_names[i] for i in y_pred]
    predictions["confidence"] = confidence.round(4)
    predictions["correct"] = y_true == y_pred
    predictions.to_csv(REPORTS_DIR / f"{args.split}_predictions.csv", index=False)

    plot_confusion(metrics["confusion_matrix"], class_names,
                   FIG_DIR / f"confusion_matrix_{args.split}.png",
                   f"BrushMind ({args.split})")

    print(f"\nAccuracy : {results['accuracy']:.3f}  "
          f"(chance {results['baseline_chance_accuracy']:.3f}, "
          f"majority {results['baseline_majority_accuracy']:.3f})")
    print(f"Macro-F1 : {results['macro_f1']:.3f}  (95% CI {ci_low:.3f} to {ci_high:.3f})")
    print("\nPer-class:")
    print(f"{'style':15s} {'precision':>9s} {'recall':>7s} {'f1':>6s} {'support':>8s}")
    for name in class_names:
        r = metrics["per_class"][name]
        print(f"{name:15s} {r['precision']:9.3f} {r['recall']:7.3f} "
              f"{r['f1-score']:6.3f} {int(r['support']):8d}")
    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(metrics["confusion_matrix"], index=class_names, columns=class_names))

    if args.save_final:
        shutil.copy(args.checkpoint, FINAL_WEIGHTS)
        print(f"\nFinal weights saved to {FINAL_WEIGHTS}")
    print(f"Saved reports/{args.split}_results.json, {args.split}_predictions.csv "
          f"and the confusion matrix figure.")


if __name__ == "__main__":
    main()