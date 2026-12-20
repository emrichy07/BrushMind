"""ResNet18 transfer-learning model for BrushMind."""
import torch
from torch import nn
from torchvision import models


def build_model(num_classes, pretrained=True):
    """ResNet18 with a new classification layer.

    pretrained=True loads ImageNet weights (downloaded on first use).
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def set_backbone_trainable(model, trainable, last_block_only=False):
    """Freeze or unfreeze the backbone. The classifier (fc) is always trainable.

    trainable=False: only fc trains.
    trainable=True: every layer trains, or only layer4 + fc if last_block_only=True.
    """
    for name, param in model.named_parameters():
        if name.startswith("fc."):
            param.requires_grad = True
        elif not trainable:
            param.requires_grad = False
        elif last_block_only:
            param.requires_grad = name.startswith("layer4.")
        else:
            param.requires_grad = True


def load_checkpoint(path, device="cpu"):
    """Load a checkpoint saved by train.py. Returns (model in eval mode, class_names)."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    class_names = checkpoint["class_names"]
    model = build_model(len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, class_names