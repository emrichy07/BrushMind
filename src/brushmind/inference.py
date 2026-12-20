"""Inference helpers for the Streamlit app (kept separate so they can be unit tested)."""
import torch
from PIL import ImageOps

from .preprocessing import get_transforms

LOW_CONFIDENCE = 0.5


def prepare_image(image):
    """Apply the EXIF rotation (phone photos) and convert to 3-channel RGB."""
    return ImageOps.exif_transpose(image).convert("RGB")


@torch.no_grad()
def predict_probabilities(model, class_names, image, device="cpu"):
    """Style probabilities for one PIL image, ordered from most to least likely."""
    transform = get_transforms(train=False)
    tensor = transform(prepare_image(image)).unsqueeze(0).to(device)
    model.eval()
    probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
    ranked = sorted(zip(class_names, probabilities),
                    key=lambda item: item[1], reverse=True)
    return dict(ranked)


def describe_orientation(degrees):
    """Plain-language label for a stroke orientation (0 = horizontal, 90 = vertical).

    Angles are measured as displayed, clockwise from horizontal, so 45 degrees is a
    line running from top-left to bottom-right.
    """
    if degrees is None:
        return "none (flat image)"
    d = degrees % 180.0
    if d < 22.5 or d >= 157.5:
        return "mostly horizontal"
    if 67.5 <= d < 112.5:
        return "mostly vertical"
    if d < 67.5:
        return "diagonal (top-left to bottom-right)"
    return "diagonal (bottom-left to top-right)"


def coherence_label(coherence):
    """Descriptive label for the directional coherence score (0 to 1)."""
    if coherence < 0.10:
        return "low (no strong preferred direction)"
    if coherence < 0.25:
        return "moderate"
    return "high (strongly directional)"