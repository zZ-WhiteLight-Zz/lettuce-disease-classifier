"""Research-grade Streamlit web prototype for the 4-class Lettuce Leaf Disease Classifier.

Uses the promoted Step 2 5-fold EfficientNet-B0 CPU logit ensemble
(Multi-Class Focal Loss + WeightedRandomSampler, temperature-calibrated) with
strict preprocessing parity, dynamic metadata loading, and a unified >= 25%
3-disease Secondary Differential Alert.
"""

from __future__ import annotations

import html
import io
import os
from pathlib import Path

import streamlit as st

from inference import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_CLASSES_PATH,
    DEFAULT_META_PATH,
    DISPLAY_LABELS,
    TIER1_DIFFUSE,
    TIER1_DISEASED,
    TIER1_HEALTHY,
    EnsembleBundle,
    PredictionResult,
    load_ensemble,
    predict_image,
)

# Visual accents per class for Tier-2 probability bars
CLASS_BAR_COLORS: dict[str, str] = {
    "Bacterial": "#C2410C",
    "Downy_mildew_on_lettuce": "#B45309",
    "Powdery_mildew_on_lettuce": "#9333EA",
    "healthy": "#15803D",
}

st.set_page_config(
    page_title="Lettuce Leaf Disease Screening Prototype",
    page_icon="🥬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _render_html(markup: str) -> None:
    """Render HTML with zero leading indentation or blank lines so Markdown never treats it as a code block."""
    clean = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


def inject_styles() -> None:
    """Apply clean, restrained research-grade styling with clear color hierarchy."""
    _render_html(
        """
        <style>
        .block-container {
            max-width: 1120px;
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }
        .app-header {
            border-bottom: 1px solid #DCE5DD;
            padding-bottom: 1rem;
            margin-bottom: 1.5rem;
        }
        .app-kicker {
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #2E6F40;
            margin-bottom: 0.25rem;
        }
        .app-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #14261C;
            line-height: 1.2;
            margin: 0 0 0.35rem 0;
        }
        .app-subtitle {
            font-size: 0.95rem;
            color: #4A5D52;
            margin: 0;
        }
        .spec-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.75rem;
        }
        .spec-pill {
            display: inline-block;
            font-size: 0.76rem;
            font-weight: 500;
            color: #23422E;
            background: #EDF4EE;
            border: 1px solid #D1E2D5;
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
        }

        /* Tier 1 Banner — Green (Healthy), Crimson (Diseased), Slate (Diffuse Signal) */
        .tier1-banner {
            border-radius: 12px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
            border: 1px solid transparent;
        }
        .tier1-healthy {
            background: #ECFDF3;
            border-color: #86EFAC;
            color: #14532D;
        }
        .tier1-diseased {
            background: #FEF2F2;
            border-color: #FCA5A5;
            color: #7F1D1D;
        }
        .tier1-diffuse {
            background: #F1F5F9;
            border-color: #94A3B8;
            color: #1E293B;
        }
        .tier1-kicker {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            opacity: 0.82;
            margin-bottom: 0.25rem;
        }
        .tier1-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .tier1-verdict {
            font-size: 1.38rem;
            font-weight: 700;
            line-height: 1.25;
        }
        .tier1-score {
            font-size: 1.02rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            padding: 0.22rem 0.65rem;
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.75);
            border: 1px solid rgba(0, 0, 0, 0.08);
        }
        .tier1-meta {
            margin-top: 0.6rem;
            padding-top: 0.55rem;
            border-top: 1px solid rgba(0, 0, 0, 0.09);
            font-size: 0.82rem;
            line-height: 1.5;
            opacity: 0.93;
        }

        /* Unified Secondary Differential Alert — Amber reserved exclusively for this alert */
        .diff-alert {
            background: #FFFBEB;
            border: 1px solid #F59E0B;
            border-left: 5px solid #D97706;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 1rem;
            color: #78350F;
            font-size: 0.89rem;
            line-height: 1.5;
        }
        .diff-alert-title {
            font-weight: 700;
            font-size: 0.94rem;
            margin-bottom: 0.3rem;
        }
        .diff-alert-cue {
            margin-top: 0.45rem;
            padding-top: 0.4rem;
            border-top: 1px solid rgba(180, 83, 9, 0.18);
            font-size: 0.84rem;
        }

        /* Tier 2 Card */
        .tier2-card {
            background: #FFFFFF;
            border: 1px solid #DCE5DD;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
        }
        .tier2-header {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.9rem;
        }
        .tier2-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #14261C;
        }
        .tier2-cal-label {
            font-size: 0.8rem;
            font-weight: 500;
            color: #4A5D52;
        }
        .prob-row {
            margin-bottom: 0.78rem;
        }
        .prob-row:last-child {
            margin-bottom: 0.25rem;
        }
        .prob-label-line {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.9rem;
            margin-bottom: 0.26rem;
        }
        .prob-name {
            color: #1E2E24;
            font-weight: 500;
        }
        .prob-name-top {
            color: #102016;
            font-weight: 700;
        }
        .prob-tag {
            font-size: 0.67rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            padding: 0.1rem 0.42rem;
            border-radius: 4px;
            margin-left: 0.42rem;
            vertical-align: middle;
        }
        .prob-top-tag {
            background: #E8F2EB;
            color: #1F5132;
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
            height: 11px;
            background: #EEF2EF;
            border-radius: 999px;
            overflow: hidden;
        }
        .prob-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.25s ease;
        }

        /* Telemetry Strip */
        .telemetry-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.65rem;
            margin-top: 0.95rem;
            padding-top: 0.85rem;
            border-top: 1px solid #E6EDE7;
        }
        .telemetry-box {
            background: #F7FAF8;
            border: 1px solid #E2EBE4;
            border-radius: 8px;
            padding: 0.55rem 0.75rem;
        }
        .telemetry-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #566B5E;
            margin-bottom: 0.15rem;
        }
        .telemetry-val {
            font-size: 0.9rem;
            font-weight: 600;
            color: #182C20;
            font-variant-numeric: tabular-nums;
        }

        /* Placeholder Panel */
        .empty-state {
            background: #F8FBF9;
            border: 1px dashed #B9CEC0;
            border-radius: 12px;
            padding: 2.2rem 1.5rem;
            text-align: center;
            color: #4A5D52;
        }
        .empty-state h4 {
            color: #1B3325;
            margin: 0 0 0.4rem 0;
            font-size: 1.05rem;
        }

        /* Footer Advisory Card */
        .advisory-card {
            background: #F7FAF8;
            border: 1px solid #D7E3DA;
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            font-size: 0.86rem;
            color: #304538;
            line-height: 1.55;
            margin-top: 0.4rem;
        }
        .advisory-card strong {
            color: #162B1E;
        }
        </style>
        """
    )


@st.cache_resource(show_spinner="Loading 5-fold EfficientNet-B0 ensemble on CPU...")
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


def render_header(bundle: EnsembleBundle) -> None:
    """Render concise research prototype header driven purely by deployment_meta.json."""
    meta = bundle.meta
    arch = str(meta["model_arch"])
    model_version = str(meta["model_version"])
    ece_after = float(meta["ece_after_nested_oof"])
    roc_auc = float(meta["binary_roc_auc"])
    sec_thr_pct = int(round(bundle.secondary_diff_threshold * 100))

    _render_html(
        f"""
        <div class="app-header">
            <div class="app-kicker">Research Screening Prototype · {html.escape(model_version)} · CPU Ensemble</div>
            <h1 class="app-title">Lettuce Leaf Disease Classifier</h1>
            <p class="app-subtitle">
                Two-tier binary disease screening, calibrated 4-class probability estimation, and
                ≥{sec_thr_pct}% secondary differential alerting for <em>Lactuca sativa</em> foliage.
            </p>
            <div class="spec-pills">
                <span class="spec-pill">{html.escape(arch)}</span>
                <span class="spec-pill">Input: {bundle.img_size}×{bundle.img_size} LANCZOS</span>
                <span class="spec-pill">T = {bundle.temperature:.4f}</span>
                <span class="spec-pill">OOF ECE = {ece_after:.4f}</span>
                <span class="spec-pill">Binary ROC-AUC = {roc_auc:.3f}</span>
            </div>
        </div>
        """
    )


def render_tier1_banner(result: PredictionResult, bundle: EnsembleBundle) -> None:
    """Render Tier 1 — Primary Screening Banner (Healthy / Diseased / Diffuse Signal)."""
    meta = bundle.meta
    roc_auc = float(meta["binary_roc_auc"])
    sens_pct = float(meta["binary_sensitivity_pct"])
    spec_pct = float(meta["binary_specificity_pct"])
    n_groups = int(meta["n_unique_plant_groups"])
    diffuse_pct = int(round(bundle.diffuse_uncertainty_threshold * 100))

    if result.tier1_status == TIER1_DISEASED:
        css_cls = "tier1-diseased"
        verdict = "Diseased — Inspection Recommended"
        status_icon = "⚠️"
        detail_line = (
            f"<strong>Binary rule ({html.escape(bundle.binary_decision_rule)}):</strong> "
            f"Top-1 class is {html.escape(DISPLAY_LABELS[result.predicted_class])} "
            f"({result.predicted_confidence * 100:.1f}%) &nbsp;·&nbsp; "
            f"P(Diseased) = {result.p_diseased * 100:.1f}% &nbsp;·&nbsp; "
            f"P(Healthy) = {result.p_healthy * 100:.1f}%"
        )
    elif result.tier1_status == TIER1_DIFFUSE:
        css_cls = "tier1-diffuse"
        verdict = "Uncertain / Diffuse Signal — Manual Inspection Recommended"
        status_icon = "🔎"
        detail_line = (
            f"<strong>Diffuse-signal edge case:</strong> Top-1 class is Healthy "
            f"({result.p_healthy * 100:.1f}%), but combined disease probability "
            f"P(Diseased) = {result.p_diseased * 100:.1f}% ≥ {diffuse_pct}%."
        )
    else:
        css_cls = "tier1-healthy"
        verdict = "Healthy"
        status_icon = "✅"
        detail_line = (
            f"<strong>Binary rule ({html.escape(bundle.binary_decision_rule)}):</strong> "
            f"P(Healthy) = {result.p_healthy * 100:.1f}% &nbsp;·&nbsp; "
            f"P(Diseased) = {result.p_diseased * 100:.1f}%"
        )

    _render_html(
        f"""
        <div class="tier1-banner {css_cls}">
            <div class="tier1-kicker">Tier 1 · Primary Screening</div>
            <div class="tier1-row">
                <div class="tier1-verdict">{status_icon} {verdict}</div>
                <div class="tier1-score">P(Diseased) = {result.p_diseased * 100:.1f}%</div>
            </div>
            <div class="tier1-meta">
                {detail_line}<br/>
                <strong>Validated plant-group binary screening (N={n_groups} unique plants):</strong>
                ROC-AUC {roc_auc:.3f} &nbsp;·&nbsp; {sens_pct:.1f}% Sensitivity
                &nbsp;·&nbsp; {spec_pct:.1f}% Specificity
            </div>
        </div>
        """
    )


def render_secondary_differential_alert(
    result: PredictionResult,
    bundle: EnsembleBundle,
) -> None:
    """Render the unified >= 25% Generalized Secondary Differential Alert (amber)."""
    if not result.secondary_diff_triggered:
        return

    thr_pct = int(round(bundle.secondary_diff_threshold * 100))
    primary_label = DISPLAY_LABELS.get(result.primary_disease, result.primary_disease)
    secondary_label = DISPLAY_LABELS.get(result.secondary_disease, result.secondary_disease)
    primary_pct = result.primary_disease_prob * 100.0
    secondary_pct = result.secondary_disease_prob * 100.0
    cue = result.secondary_diff_cue or ""

    _render_html(
        f"""
        <div class="diff-alert">
            <div class="diff-alert-title">
                ⚠️ Secondary Differential Alert (Runner-Up Disease ≥ {thr_pct}%)
            </div>
            <div>
                Primary match: <strong>{html.escape(primary_label)}</strong> ({primary_pct:.1f}%),
                with a strong secondary visual signal for
                <strong>{html.escape(secondary_label)}</strong> ({secondary_pct:.1f}%).
                Single-label ambiguity—not a co-infection probability; inspect foliage for
                symptoms of both {html.escape(primary_label)} and {html.escape(secondary_label)}.
            </div>
            <div class="diff-alert-cue">
                <strong>Inspection cue:</strong> {html.escape(cue)}
            </div>
        </div>
        """
    )


def render_tier2_probabilities(result: PredictionResult, bundle: EnsembleBundle) -> None:
    """Render Tier 2 — Calibrated 4-Class Horizontal Probability Bars & Telemetry."""
    ece_after = float(bundle.meta["ece_after_nested_oof"])
    cal_label = (
        f"Temperature-Calibrated Confidence, T={bundle.temperature:.2f}, "
        f"OOF ECE={ece_after:.3f}"
    )
    thr_pct = int(round(bundle.secondary_diff_threshold * 100))

    bars_html: list[str] = []
    for cls_key in bundle.classes:
        prob = result.probabilities[cls_key]
        pct = prob * 100.0
        label = DISPLAY_LABELS.get(cls_key, cls_key)
        color = CLASS_BAR_COLORS.get(cls_key, "#2E6F40")
        is_top = cls_key == result.predicted_class
        is_sec_diff = (
            result.secondary_diff_triggered and cls_key == result.secondary_disease
        )
        name_cls = "prob-name-top" if is_top else "prob-name"

        tags_html = ""
        if is_top:
            tags_html += '<span class="prob-tag prob-top-tag">Top-1</span>'
        if is_sec_diff:
            tags_html += (
                f'<span class="prob-tag prob-diff-tag">Secondary ≥{thr_pct}%</span>'
            )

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

    if result.crop_triggered:
        orig_w, orig_h = result.original_size
        crop_w, crop_h = result.cropped_size
        crop_status = f"Triggered ({orig_w}×{orig_h} → {crop_w}×{crop_h})"
    else:
        crop_status = "Not triggered"

    latency_text = (
        f"{result.total_latency_ms:.1f} ms "
        f"(prep {result.preprocess_ms:.1f} ms · 5-fold {result.model_ms:.1f} ms)"
    )

    _render_html(
        f"""
        <div class="tier2-card">
            <div class="tier2-header">
                <div class="tier2-title">Tier 2 · 4-Class Probabilities</div>
                <div class="tier2-cal-label">{html.escape(cal_label)}</div>
            </div>
            {"".join(bars_html)}
            <div class="telemetry-grid">
                <div class="telemetry-box">
                    <div class="telemetry-label">Inference Latency (CPU)</div>
                    <div class="telemetry-val">{html.escape(latency_text)}</div>
                </div>
                <div class="telemetry-box">
                    <div class="telemetry-label">Dark-Border Cropping</div>
                    <div class="telemetry-val">{html.escape(crop_status)}</div>
                </div>
            </div>
        </div>
        """
    )


def render_scope_and_glare_advisory(bundle: EnsembleBundle) -> None:
    """Render Scope & Glare Advisory Card plus full dynamic Model & Audit specs."""
    meta = bundle.meta
    ext = meta["external_ashishjstar_audit"]
    sec = meta["secondary_diff_audit"]
    alt20 = sec["alt_20pct_reference"]

    n_ext = int(ext["n_unseen_deduplicated"])
    ext_auc = float(ext["binary_roc_auc"])
    ext_sens = float(ext["disease_sensitivity_pct"])
    ext_healthy = float(ext["healthy_recall_pct"])
    ext_glare_fp = float(ext["healthy_to_powdery_glare_fp_pct"])
    base_glare_fp = float(ext["baseline_glare_fp_pct"])

    st.markdown("---")
    with st.expander("Scope, Limitations & Photo Guidance (Glare Advisory)", expanded=True):
        _render_html(
            f"""
            <div class="advisory-card">
                <strong>(a) Scope &amp; Advisory Use Only:</strong>
                This prototype is restricted to <strong>4 lettuce leaf conditions</strong>
                (Bacterial, Downy Mildew, Powdery Mildew, and Healthy) and is intended as an
                <strong>advisory screening aid only</strong>—not a definitive agronomic or
                laboratory diagnosis. Unseen conditions (e.g., viral pathogens, nutrient
                deficiencies, tipburn, pest injury, or non-lettuce foliage) will still be
                mapped onto these four classes.<br/><br/>
                <strong>(b) Photo Guidance (Specular Glare Advisory):</strong>
                Avoid <strong>harsh overhead flash, glossy specular glare, or water droplets
                on wet leaves</strong>. On external validation (<code>ashishjstar</code>,
                N={n_ext:,} deduplicated unseen images; Binary ROC-AUC {ext_auc:.3f},
                Disease Sensitivity {ext_sens:.1f}%, Healthy Recall {ext_healthy:.1f}%),
                Step 2 reduced healthy-to-Powdery Mildew glare false positives from
                <strong>{base_glare_fp:.1f}% → {ext_glare_fp:.1f}%</strong>, yet strong
                specular reflections on wet foliage can still trigger false Powdery Mildew
                predictions. Capture leaves under diffused natural daylight on a dry, matte
                surface whenever possible.
            </div>
            """
        )

    with st.expander("Model, Calibration & Secondary Alert Audit Details", expanded=False):
        active_thr_pct = int(round(float(sec["active_threshold"]) * 100))
        alt_thr_pct = int(round(float(alt20["threshold"]) * 100))
        st.markdown(
            f"**Operating-Point Rationale ({active_thr_pct}% active vs. {alt_thr_pct}% reference):** "
            f"On OOF plant-group evaluation (N={int(meta['n_unique_plant_groups'])} unique plants), "
            f"the active **≥{active_thr_pct}%** Secondary Differential Alert flags "
            f"`{sec['flagged_of_diseased_preds']}` diseased predictions "
            f"({float(sec['top1_error_rate_in_flagged_pct']):.1f}% Top-1 error rate in flagged cases), "
            f"rescues `{sec['errors_rescued']}` of those errors, and lifts Guided 3-Disease Recall "
            f"to **{float(sec['guided_3disease_recall_pct']):.1f}%** "
            f"(Top-2 Macro Recall **{float(meta['top2_group_macro_recall']) * 100:.1f}%**). "
            f"Lowering the threshold to ≥{alt_thr_pct}% would flag `{alt20['flagged_of_diseased_preds']}` "
            f"diseased predictions to rescue `{alt20['errors_rescued']}` errors "
            f"(Guided 3-Disease Recall {float(alt20['guided_3disease_recall_pct']):.1f}%), "
            f"increasing alert fatigue for a lower marginal rescue yield."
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
                    "n_unique_plant_groups": meta["n_unique_plant_groups"],
                    "temperature": bundle.temperature,
                    "ece_before_oof": meta["ece_before_oof"],
                    "ece_after_nested_oof": meta["ece_after_nested_oof"],
                    "binary_decision_rule": bundle.binary_decision_rule,
                    "diffuse_uncertainty_p_diseased_threshold": bundle.diffuse_uncertainty_threshold,
                    "binary_roc_auc": meta["binary_roc_auc"],
                    "binary_sensitivity_pct": meta["binary_sensitivity_pct"],
                    "binary_specificity_pct": meta["binary_specificity_pct"],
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
        st.error(f"Failed to load or parity-check model ensemble: {exc}")
        st.stop()

    render_header(bundle)

    col_input, col_output = st.columns([1.0, 1.2], gap="large")

    with col_input:
        st.markdown("#### 1. Leaf Image Input")
        input_mode = st.radio(
            "Input source",
            options=["Upload Image", "Camera Capture"],
            horizontal=True,
            label_visibility="collapsed",
        )

        uploaded_bytes: bytes | None = None
        input_label: str = ""

        if input_mode == "Upload Image":
            uploaded_file = st.file_uploader(
                "Upload a lettuce leaf photograph",
                type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"],
                help="EXIF orientation is corrected automatically. Supported: JPG, PNG, WebP, BMP, TIFF.",
            )
            if uploaded_file is not None:
                uploaded_bytes = uploaded_file.getvalue()
                input_label = uploaded_file.name
        else:
            camera_photo = st.camera_input(
                "Take a photo under diffused lighting (avoid flash/glare)"
            )
            if camera_photo is not None:
                uploaded_bytes = camera_photo.getvalue()
                input_label = "Camera capture"

        result: PredictionResult | None = None
        if uploaded_bytes is not None:
            try:
                result = predict_image(io.BytesIO(uploaded_bytes), bundle)
            except Exception as exc:
                st.error(f"Could not decode or classify the provided image: {exc}")

        if result is not None:
            orig_w, orig_h = result.original_size
            if result.crop_triggered:
                show_cropped = st.toggle(
                    "Show dark-border cropped view",
                    value=True,
                    help="Toggle between the EXIF-corrected original and the auto-cropped region sent to 224×224 LANCZOS resize.",
                )
                if show_cropped:
                    crop_w, crop_h = result.cropped_size
                    st.image(
                        result.cropped_image,
                        caption=f"{input_label} · Cropped ({crop_w}×{crop_h} from {orig_w}×{orig_h})",
                        width="stretch",
                    )
                else:
                    st.image(
                        result.rgb_image,
                        caption=f"{input_label} · Original EXIF-corrected ({orig_w}×{orig_h})",
                        width="stretch",
                    )
            else:
                st.image(
                    result.rgb_image,
                    caption=f"{input_label} · {orig_w}×{orig_h} px",
                    width="stretch",
                )

    with col_output:
        st.markdown("#### 2. Screening & Calibrated Assessment")
        if result is None:
            _render_html(
                f"""
                <div class="empty-state">
                    <h4>Upload or capture a lettuce leaf image to run screening</h4>
                    <p>
                        The 5-fold EfficientNet-B0 ensemble executes on CPU with exact
                        dark-padding detection, {bundle.img_size}×{bundle.img_size} LANCZOS
                        resizing, logit averaging, and temperature calibration
                        (T = {bundle.temperature:.2f}).
                    </p>
                </div>
                """
            )
        else:
            render_tier1_banner(result, bundle)
            render_secondary_differential_alert(result, bundle)
            render_tier2_probabilities(result, bundle)

    render_scope_and_glare_advisory(bundle)


if __name__ == "__main__":
    main()
