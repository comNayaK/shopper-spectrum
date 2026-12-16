"""Shared RFM artifact loading and customer segment prediction utilities.

Used by both the Phase 5 notebook sanity checks and the Streamlit app (app.py)
so that raw (Recency, Frequency, Monetary) inputs always pass through the exact
same log1p + StandardScaler + KMeans pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def load_rfm_artifacts(models_dir: str | Path | None = None) -> dict[str, Any]:
    """Load scaler, KMeans model, cluster labels/profiles, and RFM config from models/."""
    mdir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR

    scaler = joblib.load(mdir / "scaler.joblib")
    kmeans_model = joblib.load(mdir / "kmeans_model.joblib")

    with open(mdir / "cluster_labels.json", "r", encoding="utf-8") as f:
        cluster_meta = json.load(f)

    with open(mdir / "rfm_config.json", "r", encoding="utf-8") as f:
        rfm_config = json.load(f)

    return {
        "scaler": scaler,
        "kmeans_model": kmeans_model,
        "cluster_labels": cluster_meta["cluster_labels"],
        "segment_profiles": cluster_meta.get("segment_profiles", {}),
        "rfm_config": rfm_config,
    }


def transform_raw_rfm(
    recency: float | np.ndarray,
    frequency: float | np.ndarray,
    monetary: float | np.ndarray,
    scaler: Any,
    rfm_config: dict[str, Any],
) -> np.ndarray:
    """Apply saved log1p config and StandardScaler to raw R, F, M inputs."""
    feature_order = rfm_config["feature_order"]
    log_features = set(rfm_config["log_features"])

    raw_map = {
        "Recency": np.atleast_1d(np.asarray(recency, dtype=float)),
        "Frequency": np.atleast_1d(np.asarray(frequency, dtype=float)),
        "Monetary": np.atleast_1d(np.asarray(monetary, dtype=float)),
    }

    cols = []
    for feat in feature_order:
        vals = raw_map[feat].copy()
        if feat in log_features:
            vals = np.log1p(vals)
        cols.append(vals)

    X_df = pd.DataFrame(np.column_stack(cols), columns=feature_order)
    return scaler.transform(X_df)


def predict_segment(
    recency: float,
    frequency: float,
    monetary: float,
    models_dir: str | Path | None = None,
    artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict the customer segment label for a single raw (Recency, Frequency, Monetary) input.

    Returns a dictionary containing:
      - cluster_id (int)
      - segment (str): one of High-Value, Regular, Occasional, At-Risk
      - profile (dict): segment-level summary statistics (mean R/F/M, size, share_pct)
    """
    if artifacts is None:
        artifacts = load_rfm_artifacts(models_dir)

    X_scaled = transform_raw_rfm(
        recency=recency,
        frequency=frequency,
        monetary=monetary,
        scaler=artifacts["scaler"],
        rfm_config=artifacts["rfm_config"],
    )
    cluster_id = int(artifacts["kmeans_model"].predict(X_scaled)[0])
    segment = artifacts["cluster_labels"][str(cluster_id)]
    profile = artifacts.get("segment_profiles", {}).get(segment, {})

    return {
        "cluster_id": cluster_id,
        "segment": segment,
        "profile": profile,
    }
