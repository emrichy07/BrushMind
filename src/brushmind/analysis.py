"""Classical image-processing measurements for paintings (OpenCV).

IMPORTANT LIMITATION: these numbers are proxies for visual texture and structure
(fine detail, local contrast, dominant direction of edges). They are affected by
canvas texture, scan quality, JPEG compression and image resolution, and they do
NOT identify an artist's physical brush technique.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .preprocessing import load_rgb_image

ANALYSIS_SIZE = 512      # longest side (px) used for every measurement
CANNY_LOW = 100
CANNY_HIGH = 200
BLUR_KERNEL = (5, 5)
TEXTURE_WINDOW = 9
HIST_BINS = 18           # 10-degree bins over 0-180 degrees
EDGE_COLOUR = (255, 70, 70)


def to_rgb_array(image):
    """Accept a path, a PIL image or an RGB uint8 array; return an RGB uint8 array."""
    if isinstance(image, (str, Path)):
        return np.array(load_rgb_image(image))
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Expected an RGB image array of shape (H, W, 3) and dtype uint8")
    return np.ascontiguousarray(array)


def resize_longest_side(rgb, size=ANALYSIS_SIZE):
    """Resize so the longest side equals `size`, keeping the aspect ratio."""
    height, width = rgb.shape[:2]
    scale = size / max(height, width)
    if scale == 1.0:
        return rgb
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    new_size = (max(int(round(width * scale)), 1), max(int(round(height * scale)), 1))
    return cv2.resize(rgb, new_size, interpolation=interpolation)


def to_gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def edge_density(gray, low=CANNY_LOW, high=CANNY_HIGH):
    """Fraction of pixels marked as edges by Canny. Returns (density, edge_map)."""
    blurred = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)
    edges = cv2.Canny(blurred, low, high)
    return float(np.count_nonzero(edges)) / edges.size, edges


def texture_variation(gray, window=TEXTURE_WINDOW):
    """Mean local standard deviation of grey values. Returns (mean, per-pixel map)."""
    g = gray.astype(np.float64)
    mean = cv2.blur(g, (window, window))
    mean_sq = cv2.blur(g * g, (window, window))
    local_std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    return float(local_std.mean()), local_std


def gradient_orientation(gray, bins=HIST_BINS):
    """Sobel gradient orientation statistics. Returns (stats, gx, gy).

    Angles describe the direction of the structures themselves (perpendicular to
    the gradient), in degrees on [0, 180), as displayed: 0 = horizontal,
    90 = vertical. Coherence is 0 for no preferred direction, 1 for a single one.
    """
    g = gray.astype(np.float64)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    total = float(magnitude.sum())
    if total < 1e-9:  # flat image: no gradients at all
        stats = {"dominant_orientation_deg": None, "coherence": 0.0,
                 "histogram": [0.0] * bins}
        return stats, gx, gy

    theta = np.arctan2(gy, gx)
    # Doubled angles make a direction and its opposite count as the same orientation.
    c = float((magnitude * np.cos(2 * theta)).sum())
    s = float((magnitude * np.sin(2 * theta)).sum())
    coherence = float(np.hypot(c, s) / total)
    gradient_angle = (0.5 * np.degrees(np.arctan2(s, c))) % 180.0
    dominant = (gradient_angle + 90.0) % 180.0

    orientation = (np.degrees(theta) + 90.0) % 180.0
    hist, _ = np.histogram(orientation, bins=bins, range=(0.0, 180.0), weights=magnitude)
    stats = {"dominant_orientation_deg": float(dominant), "coherence": coherence,
             "histogram": (hist / total).tolist()}
    return stats, gx, gy


# ---------- visual maps (for the app and the report) ----------

def edge_overlay_rgb(rgb, edges):
    """Dimmed painting with detected edges drawn in red."""
    out = (rgb * 0.45).astype(np.uint8)
    out[edges > 0] = EDGE_COLOUR
    return out


def texture_map_rgb(local_std):
    """Heat map of local variation, scaled per image (not comparable across images)."""
    scale = max(float(np.percentile(local_std, 99)), 1.0)
    scaled = (np.clip(local_std / scale, 0.0, 1.0) * 255).astype(np.uint8)
    coloured = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(coloured, cv2.COLOR_BGR2RGB)


def orientation_map_rgb(gx, gy):
    """Hue = stroke orientation (0-180 degrees), brightness = gradient strength."""
    magnitude = np.hypot(gx, gy)
    orientation = (np.degrees(np.arctan2(gy, gx)) + 90.0) % 180.0
    hue = np.clip(orientation, 0, 179).astype(np.uint8)
    scale = max(float(np.percentile(magnitude, 99)), 1.0)
    value = (np.clip(magnitude / scale, 0.0, 1.0) * 255).astype(np.uint8)
    hsv = np.dstack([hue, np.full_like(hue, 255), value])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def analyze_image(image):
    """Run all three measurements on a painting.

    `image` may be a file path, a PIL image or an RGB uint8 array. Returns:
        {"metrics": {...}, "histogram": [...], "images": {name: RGB array}}
    """
    rgb = resize_longest_side(to_rgb_array(image))
    gray = to_gray(rgb)

    density, edges = edge_density(gray)
    texture, local_std = texture_variation(gray)
    orientation, gx, gy = gradient_orientation(gray)

    return {
        "metrics": {
            "edge_density": density,
            "texture_variation": texture,
            "dominant_orientation_deg": orientation["dominant_orientation_deg"],
            "orientation_coherence": orientation["coherence"],
        },
        "histogram": orientation["histogram"],
        "images": {
            "resized": rgb,
            "edges": edge_overlay_rgb(rgb, edges),
            "texture": texture_map_rgb(local_std),
            "orientation": orientation_map_rgb(gx, gy),
        },
    }