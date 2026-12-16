"""Shared item-based collaborative filtering artifact loader and product recommender.

Used by both the Phase 6 notebook verification and the Streamlit app (app.py)
so product lookup, fallback matching (exact -> substring -> fuzzy), and top-N
recommendations run through a single code path.
"""

from __future__ import annotations

import difflib
import json
from pathlib import Path
from typing import Any

import joblib


DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

VARIANT_TOKENS = {
    "RED", "BLUE", "GREEN", "PINK", "WHITE", "BLACK", "YELLOW", "PURPLE",
    "ORANGE", "SILVER", "GOLD", "GREY", "GRAY", "CREAM", "IVORY", "BROWN",
    "TURQUOISE", "LILAC", "NAVY", "PASTEL", "CLEAR", "MULTI", "ASSORTED",
    "SMALL", "MEDIUM", "LARGE", "MINI", "JUMBO", "GIANT", "XL", "SML", "LRG",
}


def load_recommender_artifacts(models_dir: str | Path | None = None) -> dict[str, Any]:
    """Load precomputed top-K item similarity lookup and product popularity list."""
    mdir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR

    item_similarity: dict[str, list[tuple[str, float]]] = joblib.load(
        mdir / "item_similarity.joblib"
    )
    with open(mdir / "product_list.json", "r", encoding="utf-8") as f:
        product_records: list[dict[str, Any]] = json.load(f)

    popularity_map = {rec["name"]: int(rec["popularity"]) for rec in product_records}
    product_names = [rec["name"] for rec in product_records]

    return {
        "item_similarity": item_similarity,
        "product_records": product_records,
        "product_names": product_names,
        "popularity_map": popularity_map,
    }


def is_colour_or_size_variant(query_name: str, candidate_name: str) -> bool:
    """Heuristically flag whether candidate_name is a colour/size variant of query_name."""
    q_tokens = set(query_name.upper().split())
    c_tokens = set(candidate_name.upper().split())

    q_core = q_tokens - VARIANT_TOKENS
    c_core = c_tokens - VARIANT_TOKENS
    if not q_core or not c_core:
        return False

    # Same core tokens after removing colour/size adjectives, or very high Jaccard overlap
    # on core tokens with at least one differing colour/size modifier.
    jaccard = len(q_core & c_core) / len(q_core | c_core)
    diff_tokens = (q_tokens ^ c_tokens)
    has_variant_diff = bool(diff_tokens & VARIANT_TOKENS)
    return (q_core == c_core and q_tokens != c_tokens) or (jaccard >= 0.75 and has_variant_diff)


def recommend_products(
    product_name: str,
    n: int = 5,
    models_dir: str | Path | None = None,
    artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return top-n similar products for product_name using exact -> substring -> fuzzy matching.

    Returns a structured dict:
      {
        "query": str,
        "matched_name": str | None,
        "match_type": "exact" | "substring" | "fuzzy" | "none",
        "recommendations": list[tuple[str, float]],
        "suggestions": list[str],
      }
    """
    if artifacts is None:
        artifacts = load_recommender_artifacts(models_dir)

    item_similarity = artifacts["item_similarity"]
    product_names = artifacts["product_names"]
    popularity_map = artifacts["popularity_map"]

    query_clean = (product_name or "").strip().upper()
    if not query_clean:
        return {
            "query": product_name,
            "matched_name": None,
            "match_type": "none",
            "recommendations": [],
            "suggestions": product_names[:5],
        }

    matched_name: str | None = None
    match_type = "none"
    suggestions: list[str] = []

    # 1. Case-insensitive, whitespace-trimmed exact match
    if query_clean in item_similarity:
        matched_name = query_clean
        match_type = "exact"
    else:
        # 2. Substring match (pick the most popular product if multiple match)
        substring_hits = [p for p in product_names if query_clean in p]
        if substring_hits:
            substring_hits.sort(key=lambda p: (-popularity_map.get(p, 0), p))
            matched_name = substring_hits[0]
            match_type = "substring"
            suggestions = substring_hits[1:6]
        else:
            # 3. Fuzzy match via difflib
            fuzzy_hits = difflib.get_close_matches(query_clean, product_names, n=5, cutoff=0.6)
            if fuzzy_hits:
                matched_name = fuzzy_hits[0]
                match_type = "fuzzy"
                suggestions = fuzzy_hits[1:5]
            else:
                # 4. Not found -> provide relaxed fuzzy suggestions (or top popular items)
                loose_hits = difflib.get_close_matches(query_clean, product_names, n=5, cutoff=0.35)
                suggestions = loose_hits if loose_hits else product_names[:5]
                return {
                    "query": product_name,
                    "matched_name": None,
                    "match_type": "none",
                    "recommendations": [],
                    "suggestions": suggestions,
                }

    # Retrieve top-n neighbors excluding self
    neighbors = [
        (nbr, round(float(score), 4))
        for nbr, score in item_similarity.get(matched_name, [])
        if nbr != matched_name
    ][:n]

    return {
        "query": product_name,
        "matched_name": matched_name,
        "match_type": match_type,
        "recommendations": neighbors,
        "suggestions": suggestions,
    }
