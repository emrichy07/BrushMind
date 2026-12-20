# BrushMind: Painting Style Classification and Texture Analysis

BrushMind is a computer-vision application that does two things with a painting:

1. **Classifies its artistic style** (Baroque, Cubism, Impressionism, Realism, Romanticism) using a ResNet18 fine-tuned with transfer learning.
2. **Measures visual texture and structure** with classical OpenCV techniques: edge density, texture variation and dominant stroke direction.

Everything is served through an interactive Streamlit app.

> **Honest summary.** On 149 test paintings by artists the model never saw during training, it reaches **51.7% accuracy and 0.54 macro-F1** across five styles (chance is 20%). That is clearly above chance but far from perfect, and per-style scores vary a lot because the dataset is small and split by artist. See [Results](#results) and [Limitations](#limitations).

## Problem statement

Standard image classifiers recognise objects or broad categories. Paintings carry additional information about style and technique. This project builds a system that classifies paintings by style and extracts measurable visual characteristics associated with brushwork, while being explicit about what those measurements can and cannot show.


## Features

- Upload a painting (JPG, PNG, WebP) with friendly handling of unreadable files.
- Style prediction with confidence, a probability chart and a low-confidence warning.
- Four analysis views: the painting, Canny edges, local texture variation and stroke orientation.
- Numeric measurements shown next to the dataset averages, plus an orientation histogram.
- A limitations panel, and the real held-out test results in the sidebar.

## Technologies

Python, PyTorch, Torchvision (ResNet18), OpenCV, scikit-learn, pandas, NumPy, Matplotlib, Seaborn, Streamlit, Hugging Face `datasets`, pytest, Jupyter.

## Architecture

```mermaid
flowchart LR
    A["WikiArt (Hugging Face, streamed)"] --> B["download_data.py<br/>5 styles, max 40 per artist"]
    B --> C["split_data.py<br/>artist-grouped 60/20/20"]
    C --> D["preprocessing.py<br/>transforms + Dataset"]
    D --> E["train.py<br/>ResNet18 transfer learning"]
    E --> F["evaluate.py<br/>test metrics + confusion matrix"]
    E --> G[("models/brushmind_resnet18.pt")]
    G --> H["inference.py"]
    I["analysis.py<br/>OpenCV measurements"] --> J["Streamlit app"]
    H --> J
```

## Dataset

- **Source:** [`huggan/wikiart`](https://huggingface.co/datasets/huggan/wikiart) on Hugging Face (derived from [WikiArt](https://www.wikiart.org/)), streamed so the full dataset is never downloaded.
- **Subset:** 921 paintings in 5 styles, at most 40 per artist per style, resized to a 512 px longest side and re-saved as JPEG. Unreadable files are skipped and logged, and artists labelled "unknown" are excluded.
- **Style choice:** I originally planned Abstract Expressionism and Ukiyo-e, but the stream held only 3-4 artists for each. That is too few for an artist-grouped test set, so I replaced them with Realism and Romanticism.
- **Split:** 60/20/20, stratified by style and **grouped by artist** (`StratifiedGroupKFold`), so no artist appears in more than one split. A leakage assertion runs on every split.

| Style | Train | Val | Test | Total | Artists (train / val / test) |
|---|---|---|---|---|---|
| Baroque | 124 | 26 | 40 | 190 | 6 / 2 / 1 |
| Cubism | 96 | 19 | 16 | 131 | 9 / 1 / 3 |
| Impressionism | 136 | 32 | 32 | 200 | 17 / 6 / 8 |
| Realism | 137 | 31 | 32 | 200 | 23 / 6 / 6 |
| Romanticism | 130 | 41 | 29 | 200 | 12 / 2 / 4 |
| **Total** | **623** | **149** | **149** | **921** | |

The exploratory analysis is in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb): integrity checks (no corrupt or duplicate files), class balance, artist diversity, image sizes, sample grids and colour statistics. Colour statistics overlap heavily between styles, so simple colour features cannot separate them. The split manifest is in [`reports/dataset_manifest.csv`](reports/dataset_manifest.csv).

Images are **not** included in this repository. WikiArt image rights belong to their owners, so check the dataset's terms before redistributing any images.

## Method

### Preprocessing
Images are converted to RGB, then:
- **Training:** `RandomResizedCrop(224, scale 0.6-1.0)` and horizontal flip. I deliberately used no colour jitter, because colour palette is a genuine style cue.
- **Validation/test:** `Resize(256)` and `CenterCrop(224)`, which are deterministic.
- ImageNet mean/std normalisation to match the pretrained weights.

### Model and training
- ResNet18 with ImageNet weights and a new 5-class layer.
- **Phase 1** (3 epochs): only the new layer trains (AdamW, lr 1e-3), with BatchNorm statistics frozen.
- **Phase 2** (up to 9 epochs): the last residual block (`layer4`) and the classifier train (lr 5e-5, cosine decay).
- Class-weighted cross-entropy, label smoothing 0.1, weight decay 0.01, batch size 32, seed 42, early stopping (patience 4).
- The best epoch is chosen on **validation** macro-F1 only. The test set was evaluated **once**, after the final configuration was fixed.

### Image analysis (OpenCV)
Every image is resized to a 512 px longest side before measuring.

| Measurement | Method |
|---|---|
| **Edge density** | 5x5 Gaussian blur, Canny (thresholds 100/200); fraction of pixels marked as edges |
| **Texture variation** | Mean local standard deviation of brightness in a 9x9 window |
| **Directional gradients** | Sobel gradients; magnitude-weighted circular mean of orientation (doubled angles, so opposite directions count as the same orientation) gives a dominant stroke direction (0° = horizontal, 90° = vertical), a **coherence** score (0 = no preferred direction, 1 = a single direction) and an 18-bin histogram |

> **Important limitation.** These measurements are proxies for visual texture and structure. They are affected by canvas texture, scan or photo quality, JPEG compression and resolution. They do **not** identify an artist's physical brush technique.

## Results

### Model selection (validation set only)

| Run | What changed | Best val macro-F1 |
|---|---|---|
| Baseline | All layers fine-tuned, lr 1e-4 | 0.325 |
| **Final: `reg_layer4`** | Only `layer4` + classifier trained, label smoothing 0.1, weight decay 0.01, lr 5e-5 | **0.369** |
| `reg_all` | All layers, same regularisation, lr 3e-5 | 0.350 |

The baseline reached about 98% training accuracy against about 35% validation accuracy, which is heavy overfitting. Restricting fine-tuning to the last block and adding regularisation narrowed the gap but did not remove it. With 149 validation images, differences of about 0.03 are within noise.

### Final test results (149 images, 18 unseen artists)

| Metric | Value |
|---|---|
| Accuracy | **0.517** (chance 0.200, majority class 0.268) |
| Macro-F1 | **0.540** (95% bootstrap CI 0.461-0.608) |

| Style | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Baroque | 0.458 | 0.275 | 0.344 | 40 |
| Cubism | 0.727 | 1.000 | 0.842 | 16 |
| Impressionism | 0.605 | 0.719 | 0.657 | 32 |
| Realism | 0.290 | 0.281 | 0.286 | 32 |
| Romanticism | 0.529 | 0.621 | 0.571 | 29 |

![Confusion matrix on the test set](reports/figures/confusion_matrix_test.png)

**Reading the results.**
- Realism is the weakest class and is confused with Baroque and Impressionism. Baroque is split between Realism and Romanticism.
- **Test (0.540) is higher than validation (0.369), but this is not an improvement.** Nothing was tuned on the test set. The two splits contain different artists. For example, Baroque's whole test set is **one artist** and Cubism's whole validation set is **one artist**, so per-class scores swing widely between splits.
- The bootstrap interval resamples images, not artists, so it **understates** the true uncertainty.

### Image-analysis results (all 921 images)

| Style | Edge density | Texture variation | Directional coherence |
|---|---|---|---|
| Baroque | 0.034 | 12.9 | 0.094 |
| Cubism | **0.059** | **19.1** | 0.131 |
| Impressionism | 0.040 | 15.2 | 0.133 |
| Realism | 0.032 | 13.0 | 0.111 |
| Romanticism | 0.032 | 13.1 | 0.112 |

Style explains only a small share of the variance in these measures (eta-squared: edge density 0.09, texture variation 0.12, directional coherence 0.03). The clearest signal is Cubism's busier, sharper surfaces; Baroque, Realism and Romanticism are nearly indistinguishable. Because there are few artists per style, these differences may partly reflect individual artists rather than styles, so I do not report significance tests.

![Image analysis examples](reports/figures/analysis_examples.png)
![Image analysis by style](reports/figures/image_analysis_by_style.png)

## Limitations

- **Small dataset with few artists per style.** Some splits contain a single artist for a style, so per-class results are unstable and no cross-validation was done.
- **Remaining overfitting.** Training accuracy (about 94%) far exceeds validation accuracy (about 38%).
- **Style is confounded with artist.** The model may learn artist-specific cues as well as style, and WikiArt style labels are coarse and sometimes overlap.
- **The model always answers.** A photo or a painting outside the five styles still receives one of them. The confidence score is a softmax probability, not a guarantee.
- **Resolution.** Images are reduced to 512 px (analysis) or 224 px (classifier), which discards fine brushwork detail.
- **Image-analysis measures are proxies** (see above).
- **Limited tuning.** Three configurations were compared, on CPU only.

## Future improvements

- Repeated artist-grouped cross-validation for more reliable estimates.
- More artists per style and more styles, including those dropped here.
- Patch-based analysis at higher resolution.
- An "unknown" option or confidence calibration for out-of-distribution inputs.
- Explainability with Grad-CAM, to check whether the model looks at style-relevant regions.

## Project structure

```
01-brushmind/
├── app/streamlit_app.py            # Streamlit interface
├── src/brushmind/
│   ├── download_data.py            # stream a WikiArt subset
│   ├── split_data.py               # integrity check + artist-grouped split
│   ├── preprocessing.py            # transforms, Dataset, DataLoaders
│   ├── model.py                    # ResNet18 transfer learning
│   ├── train.py                    # two-phase training
│   ├── evaluate.py                 # metrics, confusion matrix, bootstrap CI
│   ├── analysis.py                 # OpenCV measurements and maps
│   ├── analyze_dataset.py          # measurements across the dataset
│   └── inference.py                # prediction helpers for the app
├── notebooks/01_eda.ipynb          # exploratory data analysis
├── tests/                          # 44 pytest tests
├── models/brushmind_resnet18.pt    # trained weights (about 43 MB)
├── reports/                        # results, figures, dataset manifest
└── docs/screenshots/
```

## Getting started

Developed and tested with Python 3.14 on Windows.

```bash
git clone https://github.com/<your-username>/brushmind.git
cd brushmind
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt     # exact versions used: requirements-lock.txt
streamlit run app/streamlit_app.py
```

The repository includes the trained weights, so the app runs without any dataset.

### Reproducing the pipeline

```bash
python -m src.brushmind.download_data --fresh
python -m src.brushmind.split_data
python notebooks/build_eda_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
python -m src.brushmind.train --epochs 12 --freeze-epochs 3 --finetune-scope layer4 --label-smoothing 0.1 --weight-decay 0.01 --lr-finetune 5e-5 --tag reg_layer4
python -m src.brushmind.evaluate --split val
python -m src.brushmind.evaluate --split test --save-final    # run once, after choosing the model
python -m src.brushmind.analyze_dataset
```

**Reproducibility note.** Splitting and training use seed 42, and the final weights are committed. However, my 921-image subset was assembled over several interrupted and resumed download runs, and some styles stopped below their 200-image quota. A fresh download follows the same rules but will not return exactly the same images, so expect slightly different numbers. [`reports/dataset_manifest.csv`](reports/dataset_manifest.csv) records the style, artist and split of every image I used.

### Tests

```bash
python -m pytest -q
```

44 tests cover preprocessing, the model, evaluation metrics, the OpenCV measurements (on synthetic images with known answers) and the inference helpers. A headless smoke test checks that the app starts.

## Key decisions

- **Artist-grouped split** to avoid leakage; a random split would flatter the model by letting it recognise individual artists.
- **No colour jitter**, because colour palette is part of style.
- **Fine-tuning only the last block**, because the small dataset overfits quickly.
- **Macro-F1 plus class weights** because classes are mildly imbalanced.
- **Model chosen on validation, test evaluated once**, and the result reported as it came out.
- **Doubled-angle orientation statistics**, because a stroke direction and its opposite are the same orientation.

## Attribution and licence

- Code: MIT licence (see [LICENSE](LICENSE)).
- Dataset: [`huggan/wikiart`](https://huggingface.co/datasets/huggan/wikiart), derived from WikiArt. Image rights remain with their owners and no images are redistributed here.
- He, K., Zhang, X., Ren, S. and Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- Canny, J. (1986). *A Computational Approach to Edge Detection.* IEEE TPAMI, 8(6).