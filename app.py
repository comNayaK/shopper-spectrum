"""Shopper Spectrum: Customer Segmentation & Product Recommendations Streamlit App.

Loads pre-trained RFM clustering and item-based collaborative filtering artifacts
from models/ via src/rfm_utils.py and src/recommender.py (no retraining at runtime).
"""

from __future__ import annotations

import html
import math
import sys
from pathlib import Path
from typing import Any

import streamlit as st

# Ensure project root is on sys.path regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommender import load_recommender_artifacts, recommend_products
from src.rfm_utils import DEFAULT_MODELS_DIR, load_rfm_artifacts, predict_segment


# -----------------------------------------------------------------------------
# Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.rec-card {
    background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
    border: 1px solid #e2e8f0;
    border-left: 4px solid #2563eb;
    border-radius: 10px;
    padding: 1rem 1.1rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    min-height: 128px;
}
.rec-rank {
    font-size: 0.75rem;
    font-weight: 700;
    color: #2563eb;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.35rem;
}
.rec-title {
    font-size: 0.96rem;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.3;
    margin-bottom: 0.6rem;
}
.rec-score {
    font-size: 0.82rem;
    color: #475569;
    font-weight: 600;
}
.rec-match-note {
    font-size: 0.74rem;
    color: #64748b;
    margin-top: 0.35rem;
    font-style: italic;
}
.seg-banner {
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin: 0.75rem 0 1rem 0;
    border: 1px solid rgba(15, 23, 42, 0.08);
}
.seg-badge {
    display: inline-block;
    padding: 0.35rem 0.9rem;
    border-radius: 999px;
    font-size: 1.05rem;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 0.6rem;
}
.seg-desc {
    font-size: 0.98rem;
    color: #1e293b;
    margin: 0.25rem 0 0.5rem 0;
}
.seg-action {
    font-size: 0.92rem;
    color: #334155;
    margin: 0;
}
.app-footer {
    text-align: center;
    color: #64748b;
    font-size: 0.82rem;
    padding: 1.5rem 0 0.5rem 0;
    border-top: 1px solid #e2e8f0;
    margin-top: 2rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Segment Business Metadata (Grounded in Actual Cluster Profiles)
# -----------------------------------------------------------------------------
SEGMENT_METADATA: dict[str, dict[str, str]] = {
    "High-Value": {
        "color": "#16a34a",
        "bg": "#f0fdf4",
        "description": "Recent, frequent, high-spend customers who drive a disproportionate share of total revenue.",
        "action": "Reward with VIP loyalty perks, early access to seasonal launches, and dedicated account support rather than broad discounts.",
    },
    "Regular": {
        "color": "#2563eb",
        "bg": "#eff6ff",
        "description": "Steady repeat buyers with consistent order cadence and moderate-to-strong total spend.",
        "action": "Cross-sell complementary products via collaborative filtering, send replenishment reminders around day 45–60, and incentivize larger baskets.",
    },
    "Occasional": {
        "color": "#d97706",
        "bg": "#fffbeb",
        "description": "Recent but low-frequency, low-spend buyers (newly acquired or light shoppers).",
        "action": "Nurture and cross-sell with post-purchase onboarding, personalized product picks, and second-order incentives to build repeat habits.",
    },
    "At-Risk": {
        "color": "#dc2626",
        "bg": "#fef2f2",
        "description": "Long-inactive customers (mostly one-time buyers) who have not purchased in ~6+ months.",
        "action": "Launch a targeted win-back campaign with a time-limited reactivation offer and top-selling seasonal highlights.",
    },
}

# Training-data bounds from data/rfm.csv for soft extrapolation warnings
TRAINING_BOUNDS = {
    "Recency": (1, 374),
    "Frequency": (1, 203),
    "Monetary": (2.90, 278_742.02),
}

REQUIRED_ARTIFACT_FILES = [
    "scaler.joblib",
    "kmeans_model.joblib",
    "cluster_labels.json",
    "rfm_config.json",
    "item_similarity.joblib",
    "product_list.json",
]

DROPDOWN_PLACEHOLDER = "-- Select a popular product --"


# -----------------------------------------------------------------------------
# Cached Artifact Loading (Loaded Once, Never Retrained)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading pre-trained models...")
def load_all_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load RFM clustering and collaborative filtering artifacts from models/."""
    missing = [f for f in REQUIRED_ARTIFACT_FILES if not (DEFAULT_MODELS_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required artifact(s) in models/: {', '.join(missing)}"
        )
    rfm_arts = load_rfm_artifacts(DEFAULT_MODELS_DIR)
    rec_arts = load_recommender_artifacts(DEFAULT_MODELS_DIR)
    return rfm_arts, rec_arts


def validate_rfm_inputs(
    recency: float | int | None,
    frequency: float | int | None,
    monetary: float | None,
) -> tuple[list[str], list[str]]:
    """Validate raw RFM inputs and return (hard_errors, soft_warnings)."""
    errors: list[str] = []
    warnings_list: list[str] = []

    for label, val in [("Recency", recency), ("Frequency", frequency), ("Monetary", monetary)]:
        if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
            errors.append(f"{label} must be a valid finite number.")

    if errors:
        return errors, warnings_list

    if recency < 0:
        errors.append("Recency cannot be negative (enter 0 or more days).")
    elif not float(recency).is_integer():
        errors.append("Recency must be a whole number of days.")
    if frequency < 1:
        errors.append("Frequency must be at least 1 purchase to classify a customer.")
    elif not float(frequency).is_integer():
        errors.append("Frequency must be a whole number of purchases.")
    if monetary <= 0:
        errors.append("Monetary total spend must be greater than £0.00.")

    if errors:
        return errors, warnings_list

    # Soft extrapolation warnings for extreme values outside training bounds
    r_max = TRAINING_BOUNDS["Recency"][1]
    f_max = TRAINING_BOUNDS["Frequency"][1]
    m_max = TRAINING_BOUNDS["Monetary"][1]

    out_of_range = []
    if recency > r_max:
        out_of_range.append(f"Recency ({int(recency):,} days > max {r_max:,})")
    if frequency > f_max:
        out_of_range.append(f"Frequency ({int(frequency):,} > max {f_max:,})")
    if monetary > m_max:
        out_of_range.append(f"Monetary (£{monetary:,.2f} > max £{m_max:,.2f})")

    if out_of_range:
        warnings_list.append(
            "Extreme value(s) detected outside the training range: "
            + "; ".join(out_of_range)
            + ". Predictions for values far outside the training range are less reliable."
        )

    return errors, warnings_list


def run_product_recommendation(
    typed_query: str,
    selected_dropdown: str,
    rec_artifacts: dict[str, Any],
) -> dict[str, Any] | None:
    """Resolve effective query (text box wins if both filled) and call src.recommender."""
    typed_clean = (typed_query or "").strip()
    if typed_clean:
        effective_query = typed_clean
    elif selected_dropdown and selected_dropdown != DROPDOWN_PLACEHOLDER:
        effective_query = selected_dropdown
    else:
        return None

    return recommend_products(effective_query, n=5, artifacts=rec_artifacts)


# -----------------------------------------------------------------------------
# Main App Layout
# -----------------------------------------------------------------------------
try:
    rfm_artifacts, rec_artifacts = load_all_artifacts()
except FileNotFoundError as exc:
    st.error(
        f"**Model artifacts could not be loaded.** {exc}\n\n"
        "Please run `notebooks/shopper_spectrum.ipynb` to generate all required files in `models/`."
    )
    st.stop()

# Sidebar
with st.sidebar:
    st.title("🛒 Shopper Spectrum")
    st.caption("E-Commerce Customer Segmentation & Product Recommendations")
    st.divider()

    rfm_cfg = rfm_artifacts["rfm_config"]
    st.markdown("**Model Snapshot**")
    st.markdown(
        f"- **Segments (K-Means):** `k = {rfm_cfg['final_k']}`\n"
        f"- **Catalog Products:** `{len(rec_artifacts['product_names']):,}`\n"
        f"- **Snapshot Date:** `{rfm_cfg['snapshot_date'][:10]}`\n"
        f"- **Log1p Features:** `{', '.join(rfm_cfg['log_features'])}`"
    )

    st.divider()
    with st.expander("About Shopper Spectrum", expanded=False):
        st.markdown(
            "Shopper Spectrum combines **RFM K-Means Clustering** (4 segments on "
            "`log1p`-transformed, standardized Recency, Frequency, and Monetary metrics) "
            "with **Item-Based Collaborative Filtering** (binary customer-product cosine "
            "similarity across 2,767 products). All models are pre-trained offline in "
            "`notebooks/shopper_spectrum.ipynb` and loaded from `models/` for instant inference."
        )

# Header
st.title("🛒 Shopper Spectrum")
st.markdown(
    "Real-time **Product Recommendations** and **RFM Customer Segmentation** powered by pre-trained retail analytics models."
)

tab_rec, tab_seg = st.tabs(["Product Recommendations", "Customer Segmentation"])


# =============================================================================
# TAB 1: Product Recommendations
# =============================================================================
with tab_rec:
    st.subheader("Item-Based Collaborative Filtering Recommender")
    st.markdown(
        "Type a product name (exact, partial, or approximate) **or** pick a popular item from the dropdown. "
        "If both are filled, the text input takes priority."
    )

    product_names = rec_artifacts["product_names"]

    with st.form("recommendation_form", clear_on_submit=False):
        col_txt, col_sel = st.columns([1.2, 1.0])
        with col_txt:
            product_text = st.text_input(
                "Enter Product Name",
                placeholder="e.g., REGENCY CAKESTAND 3 TIER or party bunting",
                key="rec_text_input",
            )
        with col_sel:
            product_choice = st.selectbox(
                "Or Select a Popular Product (sorted by buyer count)",
                options=[DROPDOWN_PLACEHOLDER] + product_names,
                index=0,
                key="rec_dropdown",
            )
        rec_submitted = st.form_submit_button("Get Recommendations", type="primary")

    if rec_submitted:
        result = run_product_recommendation(product_text, product_choice, rec_artifacts)
        if result is None:
            st.session_state["rec_state"] = {"status": "empty"}
        else:
            st.session_state["rec_state"] = {"status": "ok", "result": result}

    rec_state = st.session_state.get("rec_state")
    if rec_state is not None:
        if rec_state["status"] == "empty":
            st.warning("Please enter a product name or select one from the dropdown before requesting recommendations.")
        else:
            res = rec_state["result"]
            match_type = res["match_type"]
            matched_name = res["matched_name"]
            recs = res["recommendations"]
            suggestions = res["suggestions"]

            if match_type == "none":
                st.warning(
                    f"No matching product was found for **\"{res['query']}\"** in the catalog."
                )
                if suggestions:
                    st.markdown("**Did you mean one of these products?**")
                    for s in suggestions[:5]:
                        st.markdown(f"- `{s}`")
            else:
                if match_type == "exact":
                    st.success(f"Showing top {len(recs)} recommendations for **{matched_name}**.")
                elif match_type == "substring":
                    st.info(
                        f"Matched **\"{res['query']}\"** as **{matched_name}** (most popular substring match)."
                    )
                elif match_type == "fuzzy":
                    st.info(
                        f"Closest fuzzy match for **\"{res['query']}\"** → **{matched_name}**."
                    )

                match_note_html = (
                    f"<div class='rec-match-note'>matched as: {html.escape(matched_name)} ({html.escape(match_type)})</div>"
                    if match_type in {"substring", "fuzzy"}
                    else ""
                )

                cards_cols = st.columns(len(recs)) if recs else []
                for idx, ((rec_name, score), col) in enumerate(zip(recs, cards_cols), start=1):
                    pct = max(0.0, min(100.0, score * 100.0))
                    with col:
                        st.markdown(
                            f"""
                            <div class="rec-card">
                                <div class="rec-rank">Rank #{idx}</div>
                                <div class="rec-title">{html.escape(rec_name)}</div>
                                <div class="rec-score">Similarity: {score:.4f} ({pct:.1f}%)</div>
                                {match_note_html}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.progress(min(max(float(score), 0.0), 1.0))

                if suggestions and match_type in {"substring", "fuzzy"}:
                    with st.expander("Other close catalog matches"):
                        for s in suggestions[:5]:
                            st.markdown(f"- `{s}`")


# =============================================================================
# TAB 2: Customer Segmentation
# =============================================================================
with tab_seg:
    st.subheader("RFM Customer Segment Predictor")
    st.markdown(
        "Enter raw customer **Recency**, **Frequency**, and **Monetary** values. "
        "Inputs are transformed using the exact saved `log1p` + `StandardScaler` pipeline and classified by the pre-trained K-Means model."
    )

    with st.form("segmentation_form", clear_on_submit=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            recency_input = st.number_input(
                "Recency (days since last purchase)",
                min_value=0,
                value=51,
                step=1,
                key="seg_recency",
            )
        with c2:
            frequency_input = st.number_input(
                "Frequency (number of purchases)",
                min_value=0,
                value=2,
                step=1,
                key="seg_frequency",
            )
        with c3:
            monetary_input = st.number_input(
                "Monetary (total spend in £)",
                min_value=0.0,
                value=656.25,
                step=10.0,
                format="%.2f",
                key="seg_monetary",
            )
        seg_submitted = st.form_submit_button("Predict Cluster", type="primary")

    if seg_submitted:
        hard_errors, soft_warnings = validate_rfm_inputs(
            recency_input, frequency_input, monetary_input
        )
        if hard_errors:
            st.session_state["seg_state"] = {
                "status": "invalid",
                "errors": hard_errors,
            }
        else:
            prediction = predict_segment(
                recency=float(recency_input),
                frequency=float(frequency_input),
                monetary=float(monetary_input),
                artifacts=rfm_artifacts,
            )
            st.session_state["seg_state"] = {
                "status": "ok",
                "prediction": prediction,
                "warnings": soft_warnings,
                "inputs": (int(recency_input), int(frequency_input), float(monetary_input)),
            }

    seg_state = st.session_state.get("seg_state")
    if seg_state is not None:
        if seg_state["status"] == "invalid":
            for err_msg in seg_state["errors"]:
                st.error(err_msg)
        else:
            for warn_msg in seg_state["warnings"]:
                st.warning(warn_msg)

            pred = seg_state["prediction"]
            seg_label = pred["segment"]
            cluster_id = pred["cluster_id"]
            profile = pred.get("profile", {})
            meta = SEGMENT_METADATA.get(
                seg_label,
                {
                    "color": "#334155",
                    "bg": "#f8fafc",
                    "description": "Customer behavioral segment.",
                    "action": "Tailor retention and merchandising campaigns to this segment.",
                },
            )

            st.markdown(
                f"""
                <div class="seg-banner" style="background-color: {meta['bg']}; border-left: 5px solid {meta['color']};">
                    <div class="seg-badge" style="background-color: {meta['color']};">
                        {html.escape(seg_label)} &nbsp;·&nbsp; Cluster {cluster_id}
                    </div>
                    <p class="seg-desc"><strong>Profile:</strong> {html.escape(meta['description'])}</p>
                    <p class="seg-action"><strong>Suggested Action:</strong> {html.escape(meta['action'])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if profile:
                st.markdown(f"**Typical `{seg_label}` Segment Benchmarks (from training data)**")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Mean Recency", f"{profile['recency_mean']:.1f} days")
                m2.metric("Mean Frequency", f"{profile['frequency_mean']:.2f} orders")
                m3.metric("Mean Monetary", f"£{profile['monetary_mean']:,.2f}")
                m4.metric("Customer Share", f"{profile['share_pct']:.1f}% ({profile['customers']:,})")


# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="app-footer">
        Shopper Spectrum · Built with Streamlit, scikit-learn &amp; Item-Based Collaborative Filtering
    </div>
    """,
    unsafe_allow_html=True,
)
