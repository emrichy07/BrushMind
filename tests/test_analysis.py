"""Unit tests for src/brushmind/analysis.py using synthetic images with known answers."""
import numpy as np
import pytest
from PIL import Image

from src.brushmind.analysis import (
    HIST_BINS,
    analyze_image,
    edge_density,
    gradient_orientation,
    resize_longest_side,
    texture_variation,
)


def stripes_gray(height, width, period=16):
    """Vertical black/white stripes."""
    gray = np.zeros((height, width), dtype=np.uint8)
    gray[:, (np.arange(width) % period) < period // 2] = 255
    return gray


def stripes_rgb(height, width, period=16):
    return np.dstack([stripes_gray(height, width, period)] * 3)


def circular_diff(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


# ---------- resizing ----------

def test_resize_downscales_and_keeps_aspect_ratio():
    out = resize_longest_side(np.zeros((300, 1000, 3), dtype=np.uint8), 500)
    assert out.shape == (150, 500, 3)


def test_resize_upscales_small_images():
    out = resize_longest_side(np.zeros((100, 50, 3), dtype=np.uint8), 200)
    assert out.shape == (200, 100, 3)


# ---------- edge density ----------

def test_flat_image_has_no_edges():
    density, edges = edge_density(np.full((64, 64), 128, dtype=np.uint8))
    assert density == 0.0
    assert edges.shape == (64, 64)


def test_stripes_have_a_moderate_edge_density():
    density, edges = edge_density(stripes_gray(128, 128))
    assert 0.05 < density < 0.35
    assert edges.dtype == np.uint8


# ---------- texture variation ----------

def test_texture_increases_from_flat_to_ramp_to_noise():
    flat = np.full((64, 256), 128, dtype=np.uint8)
    ramp = np.tile(np.linspace(0, 255, 256).astype(np.uint8), (64, 1))
    noise = np.random.default_rng(0).integers(0, 256, size=(64, 256), dtype=np.uint8)

    flat_value, _ = texture_variation(flat)
    ramp_value, _ = texture_variation(ramp)
    noise_value, noise_map = texture_variation(noise)

    assert flat_value < 1e-3
    assert ramp_value < 5
    assert noise_value > 50
    assert flat_value < ramp_value < noise_value
    assert noise_map.shape == noise.shape


# ---------- directional gradients ----------

def test_vertical_stripes_give_vertical_orientation():
    stats, _, _ = gradient_orientation(stripes_gray(128, 128))
    assert circular_diff(stats["dominant_orientation_deg"], 90.0) < 5.0
    assert stats["coherence"] > 0.95


def test_horizontal_stripes_give_horizontal_orientation():
    horizontal = np.ascontiguousarray(stripes_gray(128, 128).T)
    stats, _, _ = gradient_orientation(horizontal)
    assert circular_diff(stats["dominant_orientation_deg"], 0.0) < 5.0
    assert stats["coherence"] > 0.95


def test_noise_has_low_directional_coherence():
    noise = np.random.default_rng(1).integers(0, 256, size=(128, 128), dtype=np.uint8)
    stats, _, _ = gradient_orientation(noise)
    assert stats["coherence"] < 0.1


def test_flat_image_has_no_dominant_orientation():
    stats, _, _ = gradient_orientation(np.full((64, 64), 90, dtype=np.uint8))
    assert stats["dominant_orientation_deg"] is None
    assert stats["coherence"] == 0.0


def test_orientation_histogram_is_normalised():
    stats, _, _ = gradient_orientation(stripes_gray(128, 128))
    assert len(stats["histogram"]) == HIST_BINS
    assert sum(stats["histogram"]) == pytest.approx(1.0, abs=1e-6)


# ---------- full pipeline ----------

def test_analyze_image_outputs_metrics_and_maps():
    result = analyze_image(stripes_rgb(256, 1024))
    assert set(result["metrics"]) == {
        "edge_density", "texture_variation",
        "dominant_orientation_deg", "orientation_coherence",
    }
    assert circular_diff(result["metrics"]["dominant_orientation_deg"], 90.0) < 5.0
    assert len(result["histogram"]) == HIST_BINS
    for name in ("resized", "edges", "texture", "orientation"):
        image = result["images"][name]
        assert image.shape == (128, 512, 3)  # longest side resized to 512
        assert image.dtype == np.uint8


def test_analyze_image_accepts_paths_and_pil_images(tmp_path):
    path = tmp_path / "stripes.png"
    pil_image = Image.fromarray(stripes_rgb(100, 100))
    pil_image.save(path)
    from_path = analyze_image(path)
    from_pil = analyze_image(pil_image)
    assert from_path["metrics"]["edge_density"] == pytest.approx(
        from_pil["metrics"]["edge_density"])


def test_analyze_image_rejects_invalid_arrays():
    with pytest.raises(ValueError):
        analyze_image(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        analyze_image(np.zeros((10, 10, 3), dtype=np.float32))