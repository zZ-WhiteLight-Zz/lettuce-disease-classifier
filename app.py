"""Farmer-friendly Streamlit web app for the 4-class Lettuce Leaf Disease Classifier.

Strictly preserves all backend inference, preprocessing, temperature calibration,
and startup parity guards from ``inference.py`` while presenting a clean,
modern screening interface with progressive disclosure for technical specs.
"""

from __future__ import annotations

import html
import io
import os
from pathlib import Path

import streamlit as st

from inference import (
    CLASS_BACTERIAL,
    CLASS_DOWNY,
    CLASS_POWDERY,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_CLASSES_PATH,
    DEFAULT_META_PATH,
    MILDEW_PAIR,
    TIER1_DIFFUSE,
    TIER1_DISEASED,
    EnsembleBundle,
    PredictionResult,
    load_ensemble,
    predict_image,
)

# Plain-English grower labels (backend class keys remain strictly unchanged)
FRIENDLY_LABELS: dict[str, str] = {
    "Bacterial": "Bacterial Leaf Spot",
    "Downy_mildew_on_lettuce": "Downy Mildew",
    "Powdery_mildew_on_lettuce": "Powdery Mildew",
    "healthy": "Healthy",
}

# Visual accents per class for the 4-class confidence bars
CLASS_BAR_COLORS: dict[str, str] = {
    "Bacterial": "#C2410C",
    "Downy_mildew_on_lettuce": "#B45309",
    "Powdery_mildew_on_lettuce": "#9333EA",
    "healthy": "#15803D",
}

st.set_page_config(
    page_title="Lettuce Leaf Disease Classifier",
    page_icon="🥬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _render_html(markup: str) -> None:
    """Render HTML with zero leading indentation or blank lines so Markdown never treats it as a code block."""
    clean = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


def get_grower_scouting_cue(primary_disease: str, secondary_disease: str) -> str:
    """Return a concise 1-line physical scouting cue tailored to the flagged pathogen pair."""
    pair = frozenset({primary_disease, secondary_disease})
    if pair == MILDEW_PAIR:
        return (
            "Check leaf undersides for Downy Mildew sporulation and upper leaf surfaces "
            "for white Powdery Mildew dust."
        )
    if pair == frozenset({CLASS_BACTERIAL, CLASS_DOWNY}):
        return (
            "Check for water-soaked leaf margins (Bacterial Leaf Spot) and leaf undersides "
            "for Downy Mildew sporulation."
        )
    if pair == frozenset({CLASS_BACTERIAL, CLASS_POWDERY}):
        return (
            "Check for water-soaked leaf margins (Bacterial Leaf Spot) and upper-surface "
            "white dust (Powdery Mildew)."
        )
    return "Inspect both upper and lower leaf surfaces closely for signs of both conditions."


def inject_styles() -> None:
    """Apply clean, modern, unclipped styling with calm botanical contrast."""
    _render_html(
        """
        <style>
        .block-container {
            max-width: 1080px;
            padding-top: 3.25rem;
            padding-bottom: 2.75rem;
        }
        .app-header {
            padding-bottom: 1.1rem;
            margin-bottom: 1.5rem;
            border-bottom: 1px solid #E2EAE3;
        }
        .app-title {
            font-size: 2rem;
            font-weight: 700;
            color: #13261B;
            line-height: 1.2;
            letter-spacing: -0.015em;
            margin: 0 0 0.4rem 0;
        }
        .app-subtitle {
            font-size: 1rem;
            color: #495E52;
            line-height: 1.45;
            margin: 0;
        }
        .section-heading {
            font-size: 0.95rem;
            font-weight: 600;
            color: #21382B;
            margin: 0 0 0.6rem 0;
        }
        .photo-tip {
            font-size: 0.84rem;
            color: #4F6558;
            background: #F4F8F5;
            border: 1px solid #E0EAE2;
            border-radius: 8px;
            padding: 0.55rem 0.78rem;
            margin: 0.35rem 0 0.9rem 0;
            line-height: 1.4;
        }
        .crop-badge {
            display: inline-block;
            font-size: 0.76rem;
            font-weight: 500;
            color: #2B4C38;
            background: #ECF4EE;
            border: 1px solid #D3E4D7;
            border-radius: 999px;
            padding: 0.18rem 0.65rem;
            margin: 0.35rem 0 0.45rem 0;
        }

        /* Primary Verdict Card (Tier 1) */
        .verdict-card {
            border-radius: 14px;
            padding: 1.25rem 1.35rem;
            margin-bottom: 0.95rem;
            border: 1px solid transparent;
        }
        .verdict-healthy {
            background: #ECFDF3;
            border-color: #86EFAC;
            color: #14532D;
        }
        .verdict-diseased {
            background: #FEF2F2;
            border-color: #FCA5A5;
            color: #7F1D1D;
        }
        .verdict-diffuse {
            background: #F8FAFC;
            border-color: #CBD5E1;
            color: #1E293B;
        }
        .verdict-status {
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            opacity: 0.85;
            margin-bottom: 0.3rem;
        }
        .verdict-main {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .verdict-condition {
            font-size: 1.55rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .verdict-confidence {
            font-size: 1.05rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.82);
            border: 1px solid rgba(0, 0, 0, 0.08);
        }
        .verdict-sub {
            margin-top: 0.5rem;
            font-size: 0.87rem;
            opacity: 0.9;
            line-height: 1.4;
        }

        /* Amber >= 25% Secondary Alert Card */
        .secondary-alert {
            background: #FFFBEB;
            border: 1px solid #F59E0B;
            border-left: 5px solid #D97706;
            border-radius: 12px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.95rem;
            color: #78350F;
        }
        .secondary-alert-title {
            font-size: 0.98rem;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }
        .secondary-alert-body {
            font-size: 0.87rem;
            line-height: 1.48;
            margin-bottom: 0.35rem;
        }
        .secondary-alert-note {
            font-size: 0.79rem;
            opacity: 0.86;
            line-height: 1.4;
        }

        /* Clean 4-Class Breakdown Card */
        .breakdown-card {
            background: #FFFFFF;
            border: 1px solid #DFE8E0;
            border-radius: 14px;
            padding: 1.15rem 1.3rem 1rem 1.3rem;
            margin-bottom: 0.5rem;
        }
        .breakdown-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: #162B1E;
            margin-bottom: 0.9rem;
        }
        .prob-row {
            margin-bottom: 0.82rem;
        }
        .prob-row:last-of-type {
            margin-bottom: 0.3rem;
        }
        .prob-label-line {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.92rem;
            margin-bottom: 0.28rem;
        }
        .prob-name {
            color: #25382D;
            font-weight: 500;
        }
        .prob-name-top {
            color: #102117;
            font-weight: 700;
        }
        .prob-tag {
            font-size: 0.68rem;
            font-weight: 600;
            padding: 0.1rem 0.45rem;
            border-radius: 999px;
            margin-left: 0.45rem;
            vertical-align: middle;
        }
        .prob-top-tag {
            background: #EAF3EC;
            color: #1E5132;
        }
        .prob-diff-tag {
            background: #FEF3C7;
            color: #92400E;
            border: 1px solid #F59E0B;
        }
        .prob-pct {
            font-variant-numeric: tabular-nums;
            font-weight: 600;
            color: #1E2E24;
        }
        .prob-track {
            width: 100%;
            height: 10px;
            background: #EEF3EF;
            border-radius: 999px;
            overflow: hidden;
        }
        .prob-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.25s ease;
        }
        .result-disclaimer {
            margin-top: 0.95rem;
            padding-top: 0.75rem;
            border-top: 1px solid #E9F0EA;
            font-size: 0.8rem;
            color: #5D7064;
            line-height: 1.45;
        }

        /* Minimal Empty State */
        .empty-state {
            background: #F8FBF9;
            border: 1px dashed #BED2C4;
            border-radius: 14px;
            padding: 3rem 1.5rem;
            text-align: center;
            color: #495E52;
            font-size: 0.98rem;
            line-height: 1.5;
        }
        .empty-state-icon {
            font-size: 2rem;
            margin-bottom: 0.55rem;
        }

        /* Progressive Disclosure Spacing */
        .details-divider {
            margin-top: 1.4rem;
            margin-bottom: 0.9rem;
            border-top: 1px solid #E2EAE3;
        }
        </style>
        """
    )


@st.cache_resource(show_spinner="Loading disease screening model...")
def get_cached_ensemble() -> EnsembleBundle:
    """Load, parity-check, and cache the 5-fold CPU ensemble once per server process."""
    ckpt_path = Path(os.environ.get("LETTUCE_CHECKPOINT_PATH", str(DEFAULT_CHECKPOINT_PATH)))
    meta_path = Path(os.environ.get("LETTUCE_META_PATH", str(DEFAULT_META_PATH)))
    classes_path = Path(os.environ.get("LETTUCE_CLASSES_PATH", str(DEFAULT_CLASSES_PATH)))
    return load_ensemble(
        checkpoint_path=ckpt_path,
        meta_path=meta_path,
        classes_path=classes_path,
    )


def render_header() -> None:
    """Render clean, unclipped title and plain-English subtitle."""
    _render_html(
        """
        <div class="app-header">
            <h1 class="app-title">Lettuce Leaf Disease Classifier</h1>
            <p class="app-subtitle">Upload or snap a photo of a lettuce leaf for instant foliar disease screening.</p>
        </div>
        """
    )


def render_primary_verdict(result: PredictionResult) -> None:
    """Render Tier 1 — Large, scannable Primary Verdict Card for growers."""
    top_label = FRIENDLY_LABELS.get(result.predicted_class, result.predicted_class)
    top_pct = result.predicted_confidence * 100.0

    if result.tier1_status == TIER1_DISEASED:
        css_cls = "verdict-diseased"
        status_text = "⚠️ Disease Detected"
        condition_text = top_label
        confidence_text = f"{top_pct:.1f}% confidence"
        sub_text = (
            f"Overall chance of disease: {result.p_diseased * 100:.1f}% "
            f"· Inspection recommended before treatment."
        )
    elif result.tier1_status == TIER1_DIFFUSE:
        css_cls = "verdict-diffuse"
        status_text = "🔎 Uncertain — Inspection Recommended"
        condition_text = "Mixed / Unclear Leaf Signal"
        confidence_text = f"{result.p_diseased * 100:.1f}% disease likelihood"
        sub_text = (
            f"No single condition dominates (Healthy {result.p_healthy * 100:.1f}%, "
            f"combined disease signals {result.p_diseased * 100:.1f}%). Inspect the leaf visually."
        )
    else:
        css_cls = "verdict-healthy"
        status_text = "✅ Healthy"
        condition_text = "Healthy"
        confidence_text = f"{top_pct:.1f}% confidence"
        sub_text = "No clear signs of bacterial leaf spot, downy mildew, or powdery mildew detected."

    _render_html(
        f"""
        <div class="verdict-card {css_cls}">
            <div class="verdict-status">{status_text}</div>
            <div class="verdict-main">
                <div class="verdict-condition">{html.escape(condition_text)}</div>
                <div class="verdict-confidence">{html.escape(confidence_text)}</div>
            </div>
            <div class="verdict-sub">{html.escape(sub_text)}</div>
        </div>
        """
    )


def render_secondary_alert(result: PredictionResult) -> None:
    """Render conditional amber >= 25% Secondary Alert Card in plain grower language."""
    if not result.secondary_diff_triggered:
        return

    primary_label = FRIENDLY_LABELS.get(result.primary_disease, result.primary_disease)
    secondary_label = FRIENDLY_LABELS.get(result.secondary_disease, result.secondary_disease)
    secondary_pct = result.secondary_disease_prob * 100.0
    scouting_cue = get_grower_scouting_cue(result.primary_disease, result.secondary_disease)

    _render_html(
        f"""
        <div class="secondary-alert">
            <div class="secondary-alert-title">⚠️ Also inspect for {html.escape(secondary_label)} ({secondary_pct:.0f}%)</div>
            <div class="secondary-alert-body">{html.escape(scouting_cue)}</div>
            <div class="secondary-alert-note">Symptoms overlap visually between {html.escape(primary_label)} and {html.escape(secondary_label)}; this signals visual uncertainty rather than a confirmed co-infection.</div>
        </div>
        """
    )


def render_class_breakdown(result: PredictionResult, bundle: EnsembleBundle) -> None:
    """Render clean, sorted 4-class confidence bars and quiet advisory disclaimer."""
    sorted_classes = sorted(
        bundle.classes,
        key=lambda cls_key: result.probabilities[cls_key],
        reverse=True,
    )

    bars_html: list[str] = []
    for cls_key in sorted_classes:
        pct = result.probabilities[cls_key] * 100.0
        label = FRIENDLY_LABELS.get(cls_key, cls_key)
        color = CLASS_BAR_COLORS.get(cls_key, "#2E6F40")
        is_top = cls_key == result.predicted_class
        is_sec_diff = (
            result.secondary_diff_triggered and cls_key == result.secondary_disease
        )
        name_cls = "prob-name-top" if is_top else "prob-name"

        tags_html = ""
        if is_top:
            tags_html += '<span class="prob-tag prob-top-tag">Top match</span>'
        if is_sec_diff:
            tags_html += '<span class="prob-tag prob-diff-tag">Also check</span>'

        bars_html.append(
            f'<div class="prob-row">'
            f'<div class="prob-label-line">'
            f'<span class="{name_cls}">{html.escape(label)}{tags_html}</span>'
            f'<span class="prob-pct">{pct:.1f}%</span>'
            f'</div>'
            f'<div class="prob-track">'
            f'<div class="prob-fill" style="width: {min(max(pct, 0.0), 100.0):.2f}%; background: {color};"></div>'
            f'</div>'
            f'</div>'
        )

    _render_html(
        f"""
        <div class="breakdown-card">
            <div class="breakdown-title">Condition Breakdown</div>
            {"".join(bars_html)}
            <div class="result-disclaimer">Advisory screening tool only — confirm visually or with an agronomist before applying treatment.</div>
        </div>
        """
    )


def render_progressive_details(
    bundle: EnsembleBundle,
    result: PredictionResult | None,
) -> None:
    """Render collapsed-by-default Photo Tips & Scope and Technical & Model Audit expanders."""
    meta = bundle.meta
    ext = meta["external_ashishjstar_audit"]
    sec = meta["secondary_diff_audit"]
    alt20 = sec["alt_20pct_reference"]

    _render_html('<div class="details-divider"></div>')

    with st.expander("Photo Tips & Scope", expanded=False):
        st.markdown(
            """
- **Supported conditions (4 classes):** Bacterial Leaf Spot, Downy Mildew, Powdery Mildew, and Healthy lettuce (*Lactuca sativa*) foliage.
- **Out-of-scope issues:** Nutrient deficiencies, tipburn, insect damage, viral diseases, and non-lettuce plants are not trained classes and will still be mapped to one of the four categories above.
- **Avoid wet glare and harsh flash:** Bright specular highlights or water droplets on wet leaves can mimic white Powdery Mildew patches. Photograph dry foliage in soft, diffused daylight whenever possible.
- **Advisory use only:** Always verify suspicious leaves physically (checking both upper and lower leaf surfaces) or consult an agronomist before applying bactericides or fungicides.
            """.strip()
        )

    with st.expander("Technical & Model Audit Details", expanded=False):
        n_groups = int(meta["n_unique_plant_groups"])
        ece_before = float(meta["ece_before_oof"])
        ece_after = float(meta["ece_after_nested_oof"])
        roc_auc = float(meta["binary_roc_auc"])
        sens_pct = float(meta["binary_sensitivity_pct"])
        spec_pct = float(meta["binary_specificity_pct"])
        top1_rec = float(meta["top1_group_macro_recall"]) * 100.0
        top2_rec = float(meta["top2_group_macro_recall"]) * 100.0
        active_thr_pct = int(round(float(sec["active_threshold"]) * 100))
        alt_thr_pct = int(round(float(alt20["threshold"]) * 100))

        n_ext = int(ext["n_unseen_deduplicated"])
        ext_auc = float(ext["binary_roc_auc"])
        ext_sens = float(ext["disease_sensitivity_pct"])
        ext_healthy = float(ext["healthy_recall_pct"])
        ext_glare_fp = float(ext["healthy_to_powdery_glare_fp_pct"])
        base_glare_fp = float(ext["baseline_glare_fp_pct"])

        if result is not None:
            crop_detail = (
                f"Triggered ({result.original_size[0]}×{result.original_size[1]} → "
                f"{result.cropped_size[0]}×{result.cropped_size[1]})"
                if result.crop_triggered
                else "Not triggered"
            )
            st.markdown(
                f"**Live Inference Telemetry (CPU):** `{result.total_latency_ms:.1f} ms` total "
                f"(preprocessing `{result.preprocess_ms:.1f} ms`, 5-fold forward pass `{result.model_ms:.1f} ms`) · "
                f"**Dark-Border Auto-Crop:** {crop_detail}"
            )
        else:
            st.markdown(
                "**Live Inference Telemetry (CPU):** Upload or capture a photo to measure live CPU latency and dark-border crop status."
            )

        st.markdown(
            f"""
- **Model & Preprocessing:** `{meta['model_arch']}` (`{meta['model_version']}`), `{bundle.img_size}×{bundle.img_size}` Lanczos resampling, 4-corner dark-padding guard, 5-fold CPU logit averaging.
- **Calibration & Binary Screening (OOF, N={n_groups} unique plants):** Temperature `T = {bundle.temperature:.4f}`, Nested OOF ECE `{ece_after:.4f}` (pre-calibration `{ece_before:.4f}`), Binary ROC-AUC `{roc_auc:.3f}`, Sensitivity `{sens_pct:.1f}%`, Specificity `{spec_pct:.1f}%` (rule: `{bundle.binary_decision_rule}`).
- **Multi-Class & Differential Alert Audit:** Top-1 Macro Recall `{top1_rec:.1f}%`, Top-2 Macro Recall `{top2_rec:.1f}%`. Active `≥ {active_thr_pct}%` Secondary Differential Alert flags `{sec['flagged_of_diseased_preds']}` diseased predictions (`{float(sec['top1_error_rate_in_flagged_pct']):.1f}%` Top-1 error rate in flagged cases), rescues `{sec['errors_rescued']}` errors, and lifts Guided 3-Disease Recall to `{float(sec['guided_3disease_recall_pct']):.1f}%` (vs. `≥ {alt_thr_pct}%` reference: `{alt20['flagged_of_diseased_preds']}` flagged, `{alt20['errors_rescued']}` rescued, `{float(alt20['guided_3disease_recall_pct']):.1f}%` guided recall).
- **External `ashishjstar` Glare Audit (N={n_ext:,} deduplicated unseen images):** Binary ROC-AUC `{ext_auc:.3f}`, Disease Sensitivity `{ext_sens:.1f}%`, Healthy Recall `{ext_healthy:.1f}%`, Healthy → Powdery Mildew glare false positives reduced from `{base_glare_fp:.1f}%` → `{ext_glare_fp:.1f}%`.
            """.strip()
        )

        st.json(
            {
                "model_version": meta["model_version"],
                "architecture": meta["model_arch"],
                "training_recipe": meta["training_recipe"],
                "classes": list(bundle.classes),
                "device": str(bundle.device),
                "preprocessing": {
                    "img_size": bundle.img_size,
                    "resize_resampling": "PIL.Image.Resampling.LANCZOS",
                    "normalization": {
                        "mean": list(bundle.imagenet_mean),
                        "std": list(bundle.imagenet_std),
                    },
                    "crop_config": {
                        **bundle.crop_config,
                        "skip_if_kept_area_gte": 0.95,
                    },
                },
                "calibration_and_oof_plant_group_metrics": {
                    "n_unique_plant_groups": n_groups,
                    "temperature": bundle.temperature,
                    "ece_before_oof": ece_before,
                    "ece_after_nested_oof": ece_after,
                    "binary_decision_rule": bundle.binary_decision_rule,
                    "diffuse_uncertainty_p_diseased_threshold": bundle.diffuse_uncertainty_threshold,
                    "binary_roc_auc": roc_auc,
                    "binary_sensitivity_pct": sens_pct,
                    "binary_specificity_pct": spec_pct,
                    "binary_accuracy_pct": meta["binary_accuracy_pct"],
                    "top1_group_macro_recall": meta["top1_group_macro_recall"],
                    "top1_group_macro_f1": meta["top1_group_macro_f1"],
                    "top1_group_accuracy_pct": meta["top1_group_accuracy_pct"],
                    "top2_group_macro_recall": meta["top2_group_macro_recall"],
                },
                "secondary_diff_audit": sec,
                "external_ashishjstar_audit": ext,
            }
        )


def main() -> None:
    inject_styles()

    try:
        bundle = get_cached_ensemble()
    except Exception as exc:
        st.error(f"Failed to load or verify the screening model: {exc}")
        st.stop()

    render_header()

    col_input, col_output = st.columns([1.0, 1.18], gap="large")
    result: PredictionResult | None = None

    with col_input:
        _render_html('<div class="section-heading">Leaf Photo</div>')
        input_mode = st.radio(
            "Input source",
            options=["Upload Photo", "Camera"],
            horizontal=True,
            label_visibility="collapsed",
        )

        uploaded_bytes: bytes | None = None
        input_label: str = ""

        if input_mode == "Upload Photo":
            uploaded_file = st.file_uploader(
                "Choose a lettuce leaf photo",
                type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"],
                label_visibility="collapsed",
            )
            if uploaded_file is not None:
                uploaded_bytes = uploaded_file.getvalue()
                input_label = uploaded_file.name
        else:
            camera_photo = st.camera_input(
                "Snap a lettuce leaf photo",
                label_visibility="collapsed",
            )
            if camera_photo is not None:
                uploaded_bytes = camera_photo.getvalue()
                input_label = "Camera photo"

        _render_html(
            '<div class="photo-tip">Tip: Shoot in soft natural daylight and avoid wet glare for best accuracy.</div>'
        )

        if uploaded_bytes is not None:
            try:
                result = predict_image(io.BytesIO(uploaded_bytes), bundle)
            except Exception as exc:
                st.error(f"Could not read or analyze this image: {exc}")

        if result is not None:
            if result.crop_triggered:
                _render_html('<div class="crop-badge">✂️ Auto-cropped dark border</div>')
                st.image(result.cropped_image, caption=input_label, width="stretch")
            else:
                st.image(result.rgb_image, caption=input_label, width="stretch")

    with col_output:
        _render_html('<div class="section-heading">Health Assessment</div>')
        if result is None:
            _render_html(
                """
                <div class="empty-state">
                    <div class="empty-state-icon">🥬</div>
                    <div>Upload or take a photo of a lettuce leaf to see its health assessment.</div>
                </div>
                """
            )
        else:
            render_primary_verdict(result)
            render_secondary_alert(result)
            render_class_breakdown(result, bundle)

    render_progressive_details(bundle, result)


if __name__ == "__main__":
    main()
