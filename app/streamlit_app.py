"""BrushMind: upload a painting, get a style prediction and an image-texture analysis.

Run from the project folder (venv active):
    streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

from src.brushmind.analysis import analyze_image  # noqa: E402
from src.brushmind.inference import (  # noqa: E402
    LOW_CONFIDENCE,
    coherence_label,
    describe_orientation,
    predict_probabilities,
    prepare_image,
)
from src.brushmind.model import load_checkpoint  # noqa: E402

WEIGHTS_PATH = PROJECT_ROOT / "models" / "brushmind_resnet18.pt"
REPORTS_DIR = PROJECT_ROOT / "reports"
METRIC_COLUMNS = ["edge_density", "texture_variation", "orientation_coherence"]


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    return load_checkpoint(WEIGHTS_PATH, device="cpu")


@st.cache_data
def load_test_results():
    path = REPORTS_DIR / "test_results.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_reference_means():
    path = REPORTS_DIR / "image_metrics.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)[METRIC_COLUMNS].mean().to_dict()


def render_sidebar(class_names):
    st.sidebar.header("About")
    st.sidebar.write(
        "A ResNet18 pretrained on ImageNet, fine-tuned (last block and classifier) "
        "to recognise five painting styles, plus classical OpenCV measurements of "
        "texture and structure."
    )
    st.sidebar.write("**Styles:** " + ", ".join(class_names))
    results = load_test_results()
    if results:
        st.sidebar.write(
            f"**Held-out test result** ({results['n_images']} paintings by artists "
            f"the model never saw): accuracy {results['accuracy']:.0%}, "
            f"macro-F1 {results['macro_f1']:.2f}. Chance accuracy is "
            f"{results['baseline_chance_accuracy']:.0%}."
        )
    st.sidebar.warning(
        "This model was trained on about 600 images. Expect plenty of mistakes, "
        "especially between Realism, Romanticism and Baroque."
    )


def render_prediction(model, class_names, image):
    probabilities = predict_probabilities(model, class_names, image)
    top_style, top_probability = next(iter(probabilities.items()))

    left, right = st.columns(2)
    with left:
        st.image(image, caption="Uploaded painting")
    with right:
        st.subheader("Style prediction")
        c1, c2 = st.columns(2)
        c1.metric("Predicted style", top_style)
        c2.metric("Confidence", f"{top_probability:.1%}")
        if top_probability < LOW_CONFIDENCE:
            st.warning("Low confidence: the model is unsure. Treat this prediction with caution.")
        st.bar_chart(pd.Series(probabilities, name="probability"))
        st.caption(
            "Confidence is the model's softmax probability, not a guarantee of "
            "correctness. Paintings that are not in one of the five styles will "
            "still be assigned one."
        )


def render_analysis(image):
    st.subheader("Image analysis")
    st.caption(
        "These measurements are proxies for visual texture and structure. "
        "They do not identify an artist's physical brush technique."
    )
    result = analyze_image(image)
    metrics = result["metrics"]

    panels = [
        ("resized", "Painting (resized to 512 px)"),
        ("edges", "Detected edges (red)"),
        ("texture", "Local texture variation (brighter = more variation)"),
        ("orientation", "Stroke orientation (colour = direction, brightness = strength)"),
    ]
    for column, (key, caption) in zip(st.columns(4), panels):
        column.image(result["images"][key], caption=caption)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Edge density", f"{metrics['edge_density']:.1%}")
    c2.metric("Texture variation", f"{metrics['texture_variation']:.1f}")
    orientation = metrics["dominant_orientation_deg"]
    c3.metric("Dominant stroke direction",
              "n/a" if orientation is None else f"{orientation:.0f}°")
    c3.caption(describe_orientation(orientation))
    c4.metric("Directional coherence", f"{metrics['orientation_coherence']:.2f}")
    c4.caption(coherence_label(metrics["orientation_coherence"]))

    reference = load_reference_means()
    if reference:
        st.caption(
            "Average over the dataset subset: edge density "
            f"{reference['edge_density']:.1%}, texture variation "
            f"{reference['texture_variation']:.1f}, directional coherence "
            f"{reference['orientation_coherence']:.2f}."
        )

    centres = [5 + 10 * i for i in range(len(result["histogram"]))]
    histogram = pd.DataFrame({"share of gradient strength": result["histogram"]},
                             index=centres)
    histogram.index.name = "stroke orientation in degrees (0 = horizontal, 90 = vertical)"
    st.bar_chart(histogram)


def render_limitations():
    with st.expander("How it works and its limitations"):
        st.markdown(
            """
**Classifier.** ResNet18 (ImageNet weights) with a new 5-class layer. Only the last
residual block and the classifier were fine-tuned, using class-weighted loss and label
smoothing. The split was grouped by artist, so test scores measure generalisation to
unseen artists.

**Image analysis.**
- *Edge density*: share of pixels marked as edges by Canny after a light blur.
- *Texture variation*: average local standard deviation of brightness in a 9x9 window.
- *Directional gradients*: Sobel gradients summarised as a dominant stroke direction and a
  coherence score (0 = no preferred direction, 1 = one direction).

**Limitations.**
- Small dataset (about 920 images); per-style results vary a lot between splits because
  each split holds only a few artists per style.
- Style labels are coarse and artists often straddle styles.
- The measurements are affected by canvas texture, photo or scan quality, JPEG
  compression and resolution. They are proxies, not measurements of brush technique.
            """
        )


def main():
    st.set_page_config(page_title="BrushMind", page_icon="🎨", layout="wide")
    st.title("🎨 BrushMind")
    st.caption("Painting style classification and image-texture analysis")

    if not WEIGHTS_PATH.exists():
        st.error(
            f"Model weights not found at {WEIGHTS_PATH}. Train the model first, "
            "or place the weights file there."
        )
        st.stop()

    model, class_names = get_model()
    render_sidebar(class_names)

    uploaded = st.file_uploader("Upload a painting", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is None:
        st.info("Upload a painting to see its predicted style and texture analysis.")
        render_limitations()
        st.stop()

    try:
        image = prepare_image(Image.open(uploaded))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        st.error("That file could not be read as an image. Please upload a JPG, PNG or WebP painting.")
        st.stop()

    render_prediction(model, class_names, image)
    render_analysis(image)
    render_limitations()


main()