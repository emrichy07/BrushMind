"""Unit tests for src/brushmind/inference.py."""
import numpy as np
import pytest
from PIL import Image

from src.brushmind.analysis import gradient_orientation
from src.brushmind.inference import (
    coherence_label,
    describe_orientation,
    predict_probabilities,
    prepare_image,
)
from src.brushmind.model import build_model


def test_prepare_image_returns_rgb_for_other_modes():
    assert prepare_image(Image.new("RGBA", (10, 10))).mode == "RGB"
    assert prepare_image(Image.new("L", (10, 10))).mode == "RGB"


def test_predict_probabilities_is_a_sorted_distribution():
    model = build_model(3, pretrained=False)
    image = Image.new("RGB", (300, 200), (120, 80, 40))
    probabilities = predict_probabilities(model, ["a", "b", "c"], image)
    values = list(probabilities.values())
    assert set(probabilities) == {"a", "b", "c"}
    assert sum(values) == pytest.approx(1.0, abs=1e-5)
    assert values == sorted(values, reverse=True)


def test_describe_orientation_labels():
    assert describe_orientation(0.0) == "mostly horizontal"
    assert describe_orientation(90.0) == "mostly vertical"
    assert describe_orientation(45.0) == "diagonal (top-left to bottom-right)"
    assert describe_orientation(135.0) == "diagonal (bottom-left to top-right)"


def test_describe_orientation_handles_none_and_wraparound():
    assert describe_orientation(None) == "none (flat image)"
    assert describe_orientation(179.9) == "mostly horizontal"
    assert describe_orientation(180.0) == "mostly horizontal"


def test_coherence_label_thresholds():
    assert coherence_label(0.05).startswith("low")
    assert coherence_label(0.15) == "moderate"
    assert coherence_label(0.5).startswith("high")


def test_backslash_stripes_measure_as_45_degrees():
    """Stripes running from top-left to bottom-right must read as ~45 degrees."""
    rows, cols = np.indices((128, 128))
    gray = ((((cols - rows) // 8) % 2) * 255).astype(np.uint8)
    stats, _, _ = gradient_orientation(gray)
    assert abs(stats["dominant_orientation_deg"] - 45.0) < 10.0