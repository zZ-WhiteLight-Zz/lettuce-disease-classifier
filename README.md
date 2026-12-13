# Lettuce Leaf Disease Classifier — Research Screening Prototype (`step2_focal_sampler_v2`)

A lightweight, research-grade **Streamlit** web application for 4-class lettuce (*Lactuca sativa*) leaf disease screening powered by our promoted **Step 2 5-fold EfficientNet-B0 CPU logit ensemble** (Multi-Class Focal Loss $\gamma=2.0$, label smoothing $0.05$ + `WeightedRandomSampler`, temperature-calibrated at $T = 1.3916$).

---

## Project Structure

```text
lettuce-disease-classifier/
├── app.py                              # Two-tier Streamlit web UI (dynamic metadata, unified >=25% alert)
├── inference.py                        # Strict-parity preprocessing, 5-fold ensemble & startup parity guards
├── ensemble_5fold_efficientnet_b0.pt   # Promoted Step 2 5-fold EfficientNet-B0 checkpoint (~78 MiB)
├── deployment_meta.json                # Verified Step 2 calibration, OOF & external audit metadata
├── classes.json                        # Canonical 4-class index order
├── requirements.txt                    # CPU-only PyTorch + Streamlit dependencies
├── .streamlit/
│   └── config.toml                     # Theme & server configuration
├── .gitignore                          # Excludes .venv/, __pycache__/, and local parity_check/
└── README.md
```

---

## Model Promotion Summary (Step 2 vs. Cell 12 Baseline)

All metrics are loaded dynamically at runtime from `deployment_meta.json`:

- **Out-of-Fold Plant-Group Validation ($N = 151$ unique plants, 5-fold StratifiedGroupKFold):**
  - **Calibration (Nested OOF ECE):** `0.1395` → `0.0492` ($T = 1.3916$; improved from Baseline `0.0581`)
  - **Binary Screening (`argmax != healthy`):** ROC-AUC `0.977` · Sensitivity `95.4%` · Specificity `92.9%` · Accuracy `94.7%`
  - **Multi-Class Group Recall:** Top-1 Macro Recall `0.642` (Macro F1 `0.645`) · Top-2 Macro Recall `0.890`
  - **Unified Secondary Differential Alert (≥ 25% runner-up disease):** Flags `37/107 (34.6%)` diseased predictions (`56.8%` Top-1 error rate in flagged cases), rescues `17/21 (81%)` of those errors, and lifts **Guided 3-Disease Recall to `70.1%`** (Bacterial `58.6%`, Downy Mildew `83.3%`, Powdery Mildew `68.4%`).
- **External `ashishjstar` Generalization Check ($N = 1,120$ deduplicated unseen images):**
  - Binary ROC-AUC `0.952` (up from Baseline `0.935`)
  - Disease Sensitivity held at `94.1%`
  - Healthy Recall jumped `45.9% → 66.3%`
  - Glossy Healthy → Powdery Mildew glare false positives dropped `52.2% → 30.7%` (41% relative reduction)

---

## Strict Inference Parity Specification

All inference logic lives in `inference.py` (with zero Streamlit dependency) and enforces strict startup parity assertions between `ensemble_5fold_efficientnet_b0.pt`, `deployment_meta.json`, and `classes.json` (`classes`, `temperature` within `1e-6`, `crop_config`, `secondary_diff_threshold`, and `binary_decision_rule`):

1. **EXIF & Color Normalization:** `ImageOps.exif_transpose(img).convert("RGB")`
2. **Dark-Border Padding Crop (`crop_dark_padding`):** Uses the exact `crop_config` stored in the checkpoint:
   - 8×8 corner patches from all four corners (`CROP_PATCH_PX = 8`)
   - Triggered only if combined corner `std < 5.0`, achromaticity `mean_rgb.max() - mean_rgb.min() <= 12.0`, and `mean_rgb.max() <= 55.0`
   - Foreground mask tolerance `CROP_BG_TOL = 18`
   - Applied only if kept area fraction is in `[0.12, 0.95)` (skips if `< 12%` or `>= 95%`)
3. **Resize & Normalization:** Direct resize to `224×224` (`PIL.Image.Resampling.LANCZOS`) → `ToTensor()` → ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
4. **5-Fold CPU Logit Ensemble & Calibration:**
   - Instantiates 5 `torchvision.models.efficientnet_b0(weights=None)` models with `classifier[1] = nn.Linear(1280, 4)`
   - Loads `ckpt["fold_state_dicts"]` and caches once on CPU via `@st.cache_resource`
   - Averages raw logits across all 5 folds, divides by `ckpt["temperature"]` (`1.3915707674720972`), and applies `softmax`.
5. **Two-Tier Screening & Unified Secondary Differential Alert:**
   - **Tier 1 (Primary Screening, `argmax != healthy`):**
     - **Healthy** (green): `argmax == healthy` and `P(Diseased) < 0.50`
     - **Diseased — Inspection Recommended** (crimson): `argmax != healthy`
     - **Uncertain / Diffuse Signal — Manual Inspection Recommended** (slate): rare edge case where `argmax == healthy` yet `P(Diseased) >= 0.50`
   - **Unified Secondary Differential Alert (amber, ≥ 25%):** Ranks strictly the 3 disease classes (`Bacterial`, `Downy_mildew_on_lettuce`, `Powdery_mildew_on_lettuce`) and triggers whenever the leaf is flagged Diseased or Diffuse Signal and `P(secondary_disease) >= 0.25`. Clearly states single-label ambiguity (not a multi-label co-infection probability) with pathogen-pair inspection cues.

---

## Local Setup & Testing

`ensemble_5fold_efficientnet_b0.pt` is `77.9 MiB` (`< 100 MB`), so it is tracked directly in Git—teammates can clone and run with no Git LFS setup required. `requirements.txt` uses `--extra-index-url https://download.pytorch.org/whl/cpu` with platform-scoped `+cpu` pins on Linux x86_64 (Python 3.11–3.13, e.g. Streamlit Community Cloud / HF Spaces) so cloud builds never pull multi-GB CUDA wheels, while keeping flexible cross-platform fallbacks for Windows, macOS (where native wheels do not use `+cpu` suffixes), and other Python minors. Requires `streamlit>=1.49.0` (for `st.image(..., width="stretch")`).

```bash
git clone https://github.com/zZ-WhiteLight-Zz/lettuce-disease-classifier.git
cd lettuce-disease-classifier

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

> **Alternative manual CPU-only install (Linux / Windows):** If you are on a different Linux Python minor (e.g. Python 3.10 or 3.14) and want to guarantee CPU-only wheels explicitly, install PyTorch from the CPU index first: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` followed by `pip install "streamlit>=1.49.0" pillow numpy`. On macOS, standard `pip install -r requirements.txt` installs native CPU/MPS wheels directly.

The prototype runs locally at `http://localhost:8501`.

> **Custom artifact paths (optional):** Override defaults using `LETTUCE_CHECKPOINT_PATH`, `LETTUCE_META_PATH`, and `LETTUCE_CLASSES_PATH`.

---

## Free Cloud Hosting

### Option A — Streamlit Community Cloud

1. Push the project files (`app.py`, `inference.py`, `requirements.txt`, `deployment_meta.json`, `classes.json`, `ensemble_5fold_efficientnet_b0.pt`, `.streamlit/config.toml`, `.gitignore`, `README.md`) to GitHub. (`parity_check/` is excluded via `.gitignore`.)
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repository/branch, set **Main file path** to `app.py`, and click **Deploy**.

### Option B — Hugging Face Spaces (Streamlit SDK)

1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) with **SDK: Streamlit** and **CPU basic (free)** hardware.
2. Track `.pt` files with Git LFS and push:
   ```bash
   git lfs install
   git lfs track "*.pt"
   git add .gitattributes .gitignore app.py inference.py requirements.txt deployment_meta.json classes.json ensemble_5fold_efficientnet_b0.pt .streamlit/ README.md
   git commit -m "Deploy Step 2 5-fold lettuce disease screening prototype"
   git push
   ```
3. Prepend the Hugging Face Space YAML metadata block at the top of the Space's `README.md`:
   ```yaml
   ---
   title: Lettuce Leaf Disease Classifier
   emoji: 🥬
   colorFrom: green
   colorTo: emerald
   sdk: streamlit
   app_file: app.py
   pinned: false
   ---
   ```

---

## Scope & Photo Guidance

- **Scope:** Restricted to 4 lettuce conditions (**Bacterial**, **Downy Mildew**, **Powdery Mildew**, **Healthy**). Advisory screening aid only—not a definitive agronomic or laboratory diagnosis.
- **Glare Advisory:** Avoid harsh overhead flash, glossy specular glare, or water droplets on wet leaves. Although Step 2 reduced external `ashishjstar` healthy-to-Powdery glare false positives from `52.2% → 30.7%`, bright specular reflections on wet foliage can still induce false Powdery Mildew signals.
