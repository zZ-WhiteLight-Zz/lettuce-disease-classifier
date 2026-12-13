"""Strict-parity inference module for the 4-class Lettuce Leaf Disease Classifier.

Implements the exact preprocessing, 5-fold EfficientNet-B0 CPU logit ensemble,
temperature scaling calibration, Tier-1 screening states (``argmax != healthy``
plus diffuse-signal uncertainty handling), and generalized 3-disease secondary
differential alerting defined by ``ensemble_5fold_efficientnet_b0.pt`` and
``deployment_meta.json``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

# Default paths relative to the project root
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT_PATH = PROJECT_DIR / "ensemble_5fold_efficientnet_b0.pt"
DEFAULT_META_PATH = PROJECT_DIR / "deployment_meta.json"
DEFAULT_CLASSES_PATH = PROJECT_DIR / "classes.json"

# Canonical class identifiers (must match checkpoint & deployment_meta.json)
CLASS_BACTERIAL = "Bacterial"
CLASS_DOWNY = "Downy_mildew_on_lettuce"
CLASS_POWDERY = "Powdery_mildew_on_lettuce"
CLASS_HEALTHY = "healthy"
MILDEW_PAIR = frozenset({CLASS_DOWNY, CLASS_POWDERY})

# Tier-1 screening status constants
TIER1_HEALTHY = "healthy"
TIER1_DISEASED = "diseased"
TIER1_DIFFUSE = "diffuse"

DISPLAY_LABELS: dict[str, str] = {
    CLASS_BACTERIAL: "Bacterial",
    CLASS_DOWNY: "Downy Mildew",
    CLASS_POWDERY: "Powdery Mildew",
    CLASS_HEALTHY: "Healthy",
}

# Strict parity defaults for image tensorization
DEFAULT_IMG_SIZE = 224
CROP_MAX_KEEP_FRAC = 0.95  # Skip cropping if kept area >= 95%
DEFAULT_IMAGENET_MEAN = (0.485, 0.456, 0.406)
DEFAULT_IMAGENET_STD = (0.229, 0.224, 0.225)
TEMP_PARITY_ATOL = 1e-6


@dataclass(frozen=True)
class PreprocessResult:
    """Output of the strict-parity preprocessing pipeline."""

    tensor: torch.Tensor
    rgb_image: Image.Image
    cropped_image: Image.Image
    crop_triggered: bool
    original_size: tuple[int, int]
    cropped_size: tuple[int, int]
    crop_box: tuple[int, int, int, int] | None


@dataclass(frozen=True)
class EnsembleBundle:
    """Loaded 5-fold EfficientNet-B0 CPU ensemble and parity-verified metadata."""

    models: tuple[nn.Module, ...]
    classes: tuple[str, ...]
    img_size: int
    imagenet_mean: tuple[float, float, float]
    imagenet_std: tuple[float, float, float]
    crop_config: dict[str, float | int]
    temperature: float
    binary_decision_rule: str
    diffuse_uncertainty_threshold: float
    secondary_diff_threshold: float
    meta: dict[str, Any]
    device: torch.device


@dataclass(frozen=True)
class PredictionResult:
    """Structured two-tier prediction output with generalized differential alert."""

    probabilities: dict[str, float]
    mean_logits: tuple[float, ...]
    predicted_class: str
    predicted_confidence: float
    top2_classes: tuple[str, str]
    p_healthy: float
    p_diseased: float
    tier1_status: str  # TIER1_HEALTHY | TIER1_DISEASED | TIER1_DIFFUSE
    is_diseased: bool  # Strict notebook binary parity: argmax != healthy
    is_diffuse_signal: bool  # Rare edge case: argmax == healthy AND p_diseased >= 0.50
    primary_disease: str
    primary_disease_prob: float
    secondary_disease: str
    secondary_disease_prob: float
    secondary_diff_triggered: bool
    secondary_diff_cue: str | None
    crop_triggered: bool
    original_size: tuple[int, int]
    cropped_size: tuple[int, int]
    crop_box: tuple[int, int, int, int] | None
    cropped_image: Image.Image
    rgb_image: Image.Image
    preprocess_ms: float
    model_ms: float
    total_latency_ms: float


def get_differential_inspection_cue(primary_disease: str, secondary_disease: str) -> str:
    """Return pathogen-pair visual inspection guidance for the differential alert."""
    pair = frozenset({primary_disease, secondary_disease})
    if pair == MILDEW_PAIR:
        return (
            "Visual confirmation of leaf underside/sporulation is recommended "
            "(downy mildew sporulation & angular chlorosis vs. upper-surface powdery patches)."
        )
    if CLASS_BACTERIAL in pair and (CLASS_DOWNY in pair or CLASS_POWDERY in pair):
        return (
            "Inspect foliage for water-soaked or angular necrotic bacterial lesions "
            "alongside fungal sporulation or surface powdery growth."
        )
    return (
        "Inspect both upper and lower leaf surfaces closely for overlapping symptom "
        "patterns of both pathogens."
    )


def load_deployment_meta(meta_path: str | Path = DEFAULT_META_PATH) -> dict[str, Any]:
    """Load deployment_meta.json; raise FileNotFoundError if missing."""
    path = Path(meta_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Deployment metadata not found at '{path}'. "
            "Place deployment_meta.json in the project directory."
        )
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _validate_crop_config_parity(
    ckpt_crop: dict[str, Any],
    meta_crop: dict[str, Any],
) -> None:
    """Assert exact key and numeric value parity between checkpoint and meta crop_config."""
    if set(ckpt_crop.keys()) != set(meta_crop.keys()):
        raise ValueError(
            f"crop_config keys mismatch between checkpoint ({sorted(ckpt_crop.keys())}) "
            f"and deployment_meta.json ({sorted(meta_crop.keys())})."
        )
    for key in ckpt_crop:
        if abs(float(ckpt_crop[key]) - float(meta_crop[key])) > 1e-9:
            raise ValueError(
                f"crop_config['{key}'] mismatch: checkpoint={ckpt_crop[key]} "
                f"vs deployment_meta.json={meta_crop[key]}."
            )


def crop_dark_padding(
    img: Image.Image,
    crop_config: dict[str, float | int],
) -> tuple[Image.Image, bool, tuple[int, int, int, int] | None]:
    """Detect and crop uniform dark achromatic border padding.

    Strict parity rules:
      1. Sample 8x8 patches from all four corners.
      2. Trigger candidate border detection only when:
         - combined corner pixel std < CROP_CORNER_STD_MAX (5.0)
         - achromaticity (mean_rgb.max() - mean_rgb.min()) <= CROP_ACHROMATIC_MAX (12.0)
         - mean_rgb.max() <= CROP_DARK_MAX (55.0)
      3. Foreground mask: pixels deviating from corner mean_rgb by > CROP_BG_TOL (18)
         in any RGB channel.
      4. Compute tight foreground bounding box; keep only if
         CROP_MIN_KEEP_FRAC (0.12) <= kept_area_fraction < 0.95.

    Returns:
        (output_image, crop_triggered, crop_box_or_none)
    """
    patch_px = int(crop_config["CROP_PATCH_PX"])
    std_max = float(crop_config["CROP_CORNER_STD_MAX"])
    achromatic_max = float(crop_config["CROP_ACHROMATIC_MAX"])
    dark_max = float(crop_config["CROP_DARK_MAX"])
    bg_tol = float(crop_config["CROP_BG_TOL"])
    min_keep_frac = float(crop_config["CROP_MIN_KEEP_FRAC"])

    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected an RGB image with shape (H, W, 3), got {arr.shape}.")

    height, width, _ = arr.shape
    if height < 2 * patch_px or width < 2 * patch_px:
        return img, False, None

    corners = np.concatenate(
        [
            arr[:patch_px, :patch_px].reshape(-1, 3),
            arr[:patch_px, -patch_px:].reshape(-1, 3),
            arr[-patch_px:, :patch_px].reshape(-1, 3),
            arr[-patch_px:, -patch_px:].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)

    corner_std = float(corners.std())
    mean_rgb = corners.mean(axis=0)
    achromatic = float(mean_rgb.max() - mean_rgb.min())

    if not (
        corner_std < std_max
        and achromatic <= achromatic_max
        and float(mean_rgb.max()) <= dark_max
    ):
        return img, False, None

    fg_mask = np.abs(arr.astype(np.float32) - mean_rgb).max(axis=2) > bg_tol
    if not np.any(fg_mask):
        return img, False, None

    row_mask = fg_mask.any(axis=1)
    col_mask = fg_mask.any(axis=0)
    y0 = int(np.argmax(row_mask))
    y1 = int(height - np.argmax(row_mask[::-1]))
    x0 = int(np.argmax(col_mask))
    x1 = int(width - np.argmax(col_mask[::-1]))

    kept_area_frac = ((y1 - y0) * (x1 - x0)) / float(height * width)
    if kept_area_frac < min_keep_frac or kept_area_frac >= CROP_MAX_KEEP_FRAC:
        return img, False, None

    crop_box = (x0, y0, x1, y1)
    return img.crop(crop_box), True, crop_box


def preprocess_image(
    source: Image.Image | str | Path | BinaryIO,
    crop_config: dict[str, float | int],
    img_size: int = DEFAULT_IMG_SIZE,
    imagenet_mean: tuple[float, float, float] | list[float] = DEFAULT_IMAGENET_MEAN,
    imagenet_std: tuple[float, float, float] | list[float] = DEFAULT_IMAGENET_STD,
) -> PreprocessResult:
    """Strict-parity preprocessing pipeline.

    Steps (do not alter):
      1. Load image -> ImageOps.exif_transpose(img).convert("RGB")
      2. crop_dark_padding() using checkpoint crop_config
      3. Resize to (img_size, img_size) using Image.Resampling.LANCZOS
      4. ToTensor() -> ImageNet Normalize(mean, std) -> add batch dim (1, 3, H, W)
    """
    if isinstance(source, Image.Image):
        raw_img = source
    else:
        raw_img = Image.open(source)

    rgb_img = ImageOps.exif_transpose(raw_img).convert("RGB")
    original_size = rgb_img.size  # (W, H)

    cropped_img, crop_triggered, crop_box = crop_dark_padding(rgb_img, crop_config)
    cropped_size = cropped_img.size  # (W, H)

    resized_img = cropped_img.resize((img_size, img_size), Image.Resampling.LANCZOS)

    tensor_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=list(imagenet_mean), std=list(imagenet_std)),
        ]
    )
    tensor = tensor_transform(resized_img).unsqueeze(0)

    return PreprocessResult(
        tensor=tensor,
        rgb_image=rgb_img,
        cropped_image=cropped_img,
        crop_triggered=crop_triggered,
        original_size=original_size,
        cropped_size=cropped_size,
        crop_box=crop_box,
    )


def _build_efficientnet_b0(num_classes: int) -> nn.Module:
    """Instantiate torchvision EfficientNet-B0 with a 4-class linear head."""
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(1280, num_classes)
    return model


def load_ensemble(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    meta_path: str | Path = DEFAULT_META_PATH,
    classes_path: str | Path | None = DEFAULT_CLASSES_PATH,
) -> EnsembleBundle:
    """Load the 5-fold EfficientNet-B0 CPU ensemble and enforce strict artifact parity.

    Validates at startup that ``classes``, ``temperature`` (within 1e-6),
    ``crop_config``, ``secondary_diff_threshold``, and ``binary_decision_rule``
    agree between ``ensemble_5fold_efficientnet_b0.pt`` and ``deployment_meta.json``.
    """
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at '{ckpt_file}'. "
            "Place ensemble_5fold_efficientnet_b0.pt in the project directory."
        )

    meta = load_deployment_meta(meta_path)

    device = torch.device("cpu")
    try:
        ckpt = torch.load(ckpt_file, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(ckpt_file, map_location=device)

    # 1. Strict class-list parity guard
    classes = tuple(ckpt["classes"])
    meta_classes = tuple(meta["classes"])
    if len(classes) != 4:
        raise ValueError(f"Expected 4 classes in checkpoint, found {len(classes)}: {classes}")
    if classes != meta_classes:
        raise ValueError(
            f"Class order mismatch between checkpoint ({classes}) "
            f"and deployment_meta.json ({meta_classes})."
        )
    if classes_path is not None and Path(classes_path).is_file():
        with Path(classes_path).open("r", encoding="utf-8") as fh:
            file_classes = tuple(json.load(fh))
        if file_classes != classes:
            raise ValueError(
                f"Class order mismatch between checkpoint ({classes}) "
                f"and classes.json ({file_classes})."
            )

    # 2. Strict temperature parity guard (within 1e-6)
    ckpt_temp = float(ckpt["temperature"])
    meta_temp = float(meta["temperature"])
    if abs(ckpt_temp - meta_temp) > TEMP_PARITY_ATOL:
        raise ValueError(
            f"Temperature mismatch between checkpoint ({ckpt_temp:.10f}) "
            f"and deployment_meta.json ({meta_temp:.10f}); delta exceeds {TEMP_PARITY_ATOL}."
        )

    # 3. Strict crop_config parity guard
    ckpt_crop = dict(ckpt["crop_config"])
    meta_crop = dict(meta["crop_config"])
    _validate_crop_config_parity(ckpt_crop, meta_crop)

    # 4. Strict secondary differential threshold & binary rule parity guards
    meta_sec_thr = float(meta["secondary_diff_threshold"])
    if "secondary_diff_threshold" in ckpt:
        ckpt_sec_thr = float(ckpt["secondary_diff_threshold"])
        if abs(ckpt_sec_thr - meta_sec_thr) > TEMP_PARITY_ATOL:
            raise ValueError(
                f"secondary_diff_threshold mismatch: checkpoint={ckpt_sec_thr} "
                f"vs deployment_meta.json={meta_sec_thr}."
            )

    meta_binary_rule = str(meta["binary_decision_rule"])
    if "binary_decision_rule" in ckpt:
        ckpt_binary_rule = str(ckpt["binary_decision_rule"])
        if ckpt_binary_rule != meta_binary_rule:
            raise ValueError(
                f"binary_decision_rule mismatch: checkpoint='{ckpt_binary_rule}' "
                f"vs deployment_meta.json='{meta_binary_rule}'."
            )

    diffuse_threshold = float(meta["diffuse_uncertainty_p_diseased_threshold"])

    # 5. Load all 5 EfficientNet-B0 fold state dicts strictly on CPU
    fold_state_dicts = ckpt["fold_state_dicts"]
    if len(fold_state_dicts) != 5:
        raise ValueError(
            f"Expected 5 fold state dicts in checkpoint, found {len(fold_state_dicts)}."
        )

    loaded_models: list[nn.Module] = []
    for state_dict in fold_state_dicts:
        model = _build_efficientnet_b0(num_classes=len(classes))
        model.load_state_dict(state_dict, strict=True)
        model.to(device)
        model.eval()
        loaded_models.append(model)

    img_size = int(ckpt.get("img_size", DEFAULT_IMG_SIZE))
    imagenet_mean = tuple(float(x) for x in ckpt.get("imagenet_mean", DEFAULT_IMAGENET_MEAN))
    imagenet_std = tuple(float(x) for x in ckpt.get("imagenet_std", DEFAULT_IMAGENET_STD))

    return EnsembleBundle(
        models=tuple(loaded_models),
        classes=classes,
        img_size=img_size,
        imagenet_mean=imagenet_mean,  # type: ignore[arg-type]
        imagenet_std=imagenet_std,  # type: ignore[arg-type]
        crop_config=ckpt_crop,
        temperature=ckpt_temp,
        binary_decision_rule=meta_binary_rule,
        diffuse_uncertainty_threshold=diffuse_threshold,
        secondary_diff_threshold=meta_sec_thr,
        meta=meta,
        device=device,
    )


def classify_from_probabilities(
    probabilities: dict[str, float],
    classes: tuple[str, ...],
    secondary_diff_threshold: float,
    diffuse_uncertainty_threshold: float,
) -> dict[str, Any]:
    """Derive Tier-1 status and generalized 3-disease secondary differential state.

    Separated as a pure helper so both live inference and unit tests exercise the
    exact same decision logic.
    """
    ranked_all = sorted(
        ((cls_name, float(probabilities[cls_name])) for cls_name in classes),
        key=lambda kv: kv[1],
        reverse=True,
    )
    predicted_class, predicted_confidence = ranked_all[0]
    top2_classes = (ranked_all[0][0], ranked_all[1][0])

    p_healthy = float(probabilities[CLASS_HEALTHY])
    p_diseased = 1.0 - p_healthy

    # Strict notebook binary parity: argmax != healthy
    is_diseased = predicted_class != CLASS_HEALTHY
    is_diffuse_signal = (
        predicted_class == CLASS_HEALTHY and p_diseased >= diffuse_uncertainty_threshold
    )

    if is_diseased:
        tier1_status = TIER1_DISEASED
    elif is_diffuse_signal:
        tier1_status = TIER1_DIFFUSE
    else:
        tier1_status = TIER1_HEALTHY

    # Strictly rank ONLY the 3 disease classes so 'healthy' can never appear as a
    # primary or secondary disease differential.
    disease_ranked = sorted(
        ((cls_name, float(probabilities[cls_name])) for cls_name in classes if cls_name != CLASS_HEALTHY),
        key=lambda kv: kv[1],
        reverse=True,
    )
    primary_disease, primary_disease_prob = disease_ranked[0]
    secondary_disease, secondary_disease_prob = disease_ranked[1]

    secondary_diff_triggered = (
        tier1_status in (TIER1_DISEASED, TIER1_DIFFUSE)
        and secondary_disease_prob >= secondary_diff_threshold
    )
    secondary_diff_cue = (
        get_differential_inspection_cue(primary_disease, secondary_disease)
        if secondary_diff_triggered
        else None
    )

    return {
        "predicted_class": predicted_class,
        "predicted_confidence": predicted_confidence,
        "top2_classes": top2_classes,
        "p_healthy": p_healthy,
        "p_diseased": p_diseased,
        "tier1_status": tier1_status,
        "is_diseased": is_diseased,
        "is_diffuse_signal": is_diffuse_signal,
        "primary_disease": primary_disease,
        "primary_disease_prob": primary_disease_prob,
        "secondary_disease": secondary_disease,
        "secondary_disease_prob": secondary_disease_prob,
        "secondary_diff_triggered": secondary_diff_triggered,
        "secondary_diff_cue": secondary_diff_cue,
    }


def predict_image(
    source: Image.Image | str | Path | BinaryIO,
    bundle: EnsembleBundle,
) -> PredictionResult:
    """Run strict-parity preprocessing, 5-fold logit averaging, and temperature scaling."""
    t_start = time.perf_counter()

    prep = preprocess_image(
        source=source,
        crop_config=bundle.crop_config,
        img_size=bundle.img_size,
        imagenet_mean=bundle.imagenet_mean,
        imagenet_std=bundle.imagenet_std,
    )
    t_prep = time.perf_counter()

    input_tensor = prep.tensor.to(bundle.device)
    with torch.inference_mode():
        fold_logits = [model(input_tensor) for model in bundle.models]
        mean_logits_tensor = torch.stack(fold_logits, dim=0).mean(dim=0)
        calibrated_probs_tensor = torch.softmax(
            mean_logits_tensor / bundle.temperature, dim=-1
        )

    t_end = time.perf_counter()

    mean_logits = tuple(float(x) for x in mean_logits_tensor.squeeze(0).tolist())
    probs_list = [float(x) for x in calibrated_probs_tensor.squeeze(0).tolist()]
    probabilities = {cls_name: prob for cls_name, prob in zip(bundle.classes, probs_list)}

    decision = classify_from_probabilities(
        probabilities=probabilities,
        classes=bundle.classes,
        secondary_diff_threshold=bundle.secondary_diff_threshold,
        diffuse_uncertainty_threshold=bundle.diffuse_uncertainty_threshold,
    )

    return PredictionResult(
        probabilities=probabilities,
        mean_logits=mean_logits,
        predicted_class=decision["predicted_class"],
        predicted_confidence=decision["predicted_confidence"],
        top2_classes=decision["top2_classes"],
        p_healthy=decision["p_healthy"],
        p_diseased=decision["p_diseased"],
        tier1_status=decision["tier1_status"],
        is_diseased=decision["is_diseased"],
        is_diffuse_signal=decision["is_diffuse_signal"],
        primary_disease=decision["primary_disease"],
        primary_disease_prob=decision["primary_disease_prob"],
        secondary_disease=decision["secondary_disease"],
        secondary_disease_prob=decision["secondary_disease_prob"],
        secondary_diff_triggered=decision["secondary_diff_triggered"],
        secondary_diff_cue=decision["secondary_diff_cue"],
        crop_triggered=prep.crop_triggered,
        original_size=prep.original_size,
        cropped_size=prep.cropped_size,
        crop_box=prep.crop_box,
        cropped_image=prep.cropped_image,
        rgb_image=prep.rgb_image,
        preprocess_ms=(t_prep - t_start) * 1000.0,
        model_ms=(t_end - t_prep) * 1000.0,
        total_latency_ms=(t_end - t_start) * 1000.0,
    )
