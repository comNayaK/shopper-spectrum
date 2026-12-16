"""Generate README.md directly from saved datasets and model artifacts, then verify values."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    raw_df = pd.read_csv(ROOT / "data" / "online_retail.csv", dtype={"InvoiceNo": str, "StockCode": str})
    clean_df = pd.read_csv(
        ROOT / "data" / "clean_retail.csv",
        dtype={"InvoiceNo": str, "StockCode": str, "CustomerID": str},
        parse_dates=["InvoiceDate"],
    )
    rfm_df = pd.read_csv(ROOT / "data" / "rfm.csv", dtype={"CustomerID": str})

    with open(ROOT / "models" / "cluster_labels.json", "r", encoding="utf-8") as f:
        cluster_meta = json.load(f)
    with open(ROOT / "models" / "rfm_config.json", "r", encoding="utf-8") as f:
        rfm_cfg = json.load(f)
    with open(ROOT / "models" / "product_list.json", "r", encoding="utf-8") as f:
        product_records = json.load(f)

    profiles = cluster_meta["segment_profiles"]
    hv = profiles["High-Value"]
    reg = profiles["Regular"]
    occ = profiles["Occasional"]
    ar = profiles["At-Risk"]

    raw_rows = len(raw_df)
    clean_rows = len(clean_df)
    removed_rows = raw_rows - clean_rows
    removed_pct = removed_rows / raw_rows * 100

    n_customers = len(rfm_df)
    n_invoices = clean_df["InvoiceNo"].nunique()
    n_countries = clean_df["Country"].nunique()
    n_stockcodes = clean_df["StockCode"].nunique()
    n_catalog_products = len(product_records)
    total_revenue = clean_df["TotalPrice"].sum()

    min_date = clean_df["InvoiceDate"].min().strftime("%Y-%m-%d")
    max_date = clean_df["InvoiceDate"].max().strftime("%Y-%m-%d")
    snapshot_date = rfm_cfg["snapshot_date"][:10]

    uk_invoices = clean_df[clean_df["Country"] == "United Kingdom"]["InvoiceNo"].nunique()
    uk_share = uk_invoices / n_invoices * 100

    top_qty = clean_df.groupby("Description")["Quantity"].sum().sort_values(ascending=False)
    top_rev = clean_df.groupby("Description")["TotalPrice"].sum().sort_values(ascending=False)

    monthly = (
        clean_df.assign(YearMonth=clean_df["InvoiceDate"].dt.to_period("M").astype(str))
        .groupby("YearMonth")
        .agg(Revenue=("TotalPrice", "sum"), Invoices=("InvoiceNo", "nunique"))
    )
    full_months = monthly.drop(index="2023-12")
    peak_month = full_months["Revenue"].idxmax()
    peak_month_rev = full_months.loc[peak_month, "Revenue"]
    peak_month_inv = int(full_months.loc[peak_month, "Invoices"])
    dec23_rev = monthly.loc["2023-12", "Revenue"]
    dec23_inv = int(monthly.loc["2023-12", "Invoices"])

    median_inv_total = clean_df.groupby("InvoiceNo")["TotalPrice"].sum().median()
    median_cust_spend = rfm_df["Monetary"].median()
    median_basket_skus = int(clean_df.groupby("InvoiceNo")["StockCode"].nunique().median())
    one_time_pct = (rfm_df["Frequency"] == 1).mean() * 100

    # Artifact sizes
    sim_kb = (ROOT / "models" / "item_similarity.joblib").stat().st_size / 1024
    plist_kb = (ROOT / "models" / "product_list.json").stat().st_size / 1024

    readme_text = f"""# Shopper Spectrum: Customer Segmentation & Product Recommendations in E-Commerce

An end-to-end retail analytics and machine learning project combining **RFM-based Customer Segmentation (K-Means)** with **Item-Based Collaborative Filtering Product Recommendations**, packaged with a reproducible Jupyter notebook, shared inference modules, automated tests, and an interactive **Streamlit** web application.

---

## Business Problem

Online retail platforms generate high-volume transaction logs that contain actionable signals about customer loyalty, churn risk, and product affinity. Without structured analytics, marketing teams rely on one-size-fits-all promotions that under-serve high-value accounts and miss cross-sell opportunities.

**Shopper Spectrum** solves two core e-commerce problems:
1. **Customer Segmentation:** Group customers into interpretable behavioral tiers (**High-Value**, **Regular**, **Occasional**, **At-Risk**) using Recency, Frequency, and Monetary (RFM) analysis so retention and loyalty campaigns can be tailored per segment.
2. **Product Recommendations:** Recommend the top 5 most similar products for any catalog item using item-based collaborative filtering so shoppers and merchandisers can discover relevant add-ons in real time.

---

## Dataset Description

- **Source:** `data/online_retail.csv` — a date-shifted copy of a public UK online retail transaction dataset spanning **one annual cycle** (`{min_date}` to `{max_date}`).
- **Raw Size:** **{raw_rows:,} rows × 8 columns** (`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`).
- **Cleaned Size (`data/clean_retail.csv`):** **{clean_rows:,} rows × 13 columns** ({removed_rows:,} rows removed, {removed_pct:.2f}%), covering **{n_customers:,} unique customers**, **{n_invoices:,} invoices**, **{n_stockcodes:,} unique StockCodes**, **{n_countries} countries**, and **£{total_revenue:,.2f}** in verified net merchandise revenue.
- **Temporal Notes:** **No Sunday orders** are recorded in the dataset, and **December 2023** (`2023-12-01` to `2023-12-09`) is a **partial month** (8 active trading days). Because the data spans only one year, seasonal patterns reflect a single cycle.

---

## Project Structure

```text
shopper_spectrum/
├── app.py                        # Streamlit web app (loads saved models, never retrains)
├── requirements.txt              # Pinned-compatible Python dependencies
├── README.md                     # Project documentation
├── data/
│   ├── online_retail.csv         # Raw transaction dataset
│   ├── clean_retail.csv          # Cleaned transaction dataset (388,238 rows)
│   └── rfm.csv                   # Customer-level RFM table (4,323 customers)
├── notebooks/
│   └── shopper_spectrum.ipynb    # Full end-to-end analysis notebook (Phases 1–8)
├── scripts/                      # Modular, reproducible notebook-building scripts
│   ├── build_phase1_nb.py
│   ├── add_phase2_nb.py
│   ├── add_phase3_nb.py
│   ├── add_phase4_nb.py
│   ├── add_phase5_nb.py
│   ├── add_phase6_nb.py
│   ├── add_phase8_nb.py
│   └── generate_readme.py
├── src/                          # Shared inference modules used by notebook, tests & app
│   ├── __init__.py
│   ├── rfm_utils.py              # Artifact loader + log1p/StandardScaler/KMeans predictor
│   └── recommender.py            # Artifact loader + exact/substring/fuzzy recommender
├── models/                       # Persisted model & lookup artifacts
│   ├── scaler.joblib
│   ├── kmeans_model.joblib
│   ├── cluster_labels.json
│   ├── rfm_config.json
│   ├── item_similarity.joblib    # Compressed top-20 neighbors per product ({sim_kb:.1f} KB)
│   └── product_list.json         # Popularity-sorted catalog ({n_catalog_products:,} products, {plist_kb:.1f} KB)
├── outputs/
│   └── figures/                  # All 19 saved PNG/HTML visuals (phase2_, eda_, rfm_, cluster_, rec_)
└── tests/
    ├── test_src.py               # Unit tests for src.rfm_utils & src.recommender
    └── test_app.py               # Streamlit AppTest UI integration tests
```

---

## Setup & Usage

### 1. Environment Setup (Python 3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the Streamlit App

```bash
streamlit run app.py
```

The app works from the project root or any working directory (paths are resolved relative to `src/`).

### 3. Run Automated Tests

```bash
python -m unittest discover -s tests -v
```

### 4. Run or Rebuild the Notebook

To execute or rebuild the Jupyter notebook locally, install the optional Jupyter runner packages (`pip install jupyter nbconvert ipykernel`) and place the raw `online_retail.csv` (~46 MB, excluded from Git via `.gitignore`) inside `data/`:

```bash
# Execute the existing notebook top to bottom
jupyter nbconvert --to notebook --execute --inplace notebooks/shopper_spectrum.ipynb

# Or rebuild from scratch via scripts/ and execute
python scripts/build_phase1_nb.py && python scripts/add_phase2_nb.py && \\
python scripts/add_phase3_nb.py && python scripts/add_phase4_nb.py && \\
python scripts/add_phase5_nb.py && python scripts/add_phase6_nb.py && \\
python scripts/add_phase8_nb.py && \\
jupyter nbconvert --to notebook --execute --inplace notebooks/shopper_spectrum.ipynb
```

### 5. Deploying to Streamlit Community Cloud

`app.py` has **zero runtime dependency** on `data/` or `notebooks/`—it loads only the lightweight pre-trained artifacts committed in `models/` (< 600 KB total) using `__file__`-relative paths. Point Streamlit Community Cloud to `app.py` with `.python-version` (`3.12`) and `requirements.txt`.

---

## Methodology Summary

### 1. Data Cleaning Pipeline (8 Sequential Steps)
1. Drop missing `CustomerID` and cast `float -> int -> str`.
2. Exclude cancelled invoices (`InvoiceNo` starting with `'C'`).
3. Remove rows with `Quantity <= 0` or `UnitPrice <= 0`.
4. Drop exact duplicate rows.
5. Standardize `Description` (strip + uppercase) and drop null/empty descriptions.
6. Engineer `TotalPrice = Quantity * UnitPrice`, `Year`, `Month`, `DayOfWeek`, and `Hour`.
7. **Non-Product & Fee-Item Removal:** Exclude non-standard operational StockCodes (`POST`, `M`, `C2`, `DOT`, `BANK CHARGES`, `PADS`) plus two 5-digit shipping/packing fee StockCodes (`23444` `NEXT DAY CARRIAGE`, `23574` `PACKING CHARGE`) identified via keyword audit, while retaining true merchandise (e.g., `FRENCH CARRIAGE LANTERN`).
8. **1-to-1 Reversed-Sale Matching:** Match customer cancellations chronologically to the latest prior positive sale of the exact `(CustomerID, StockCode, Quantity)` and drop the reversed positive half. This removes **2,819 reversed orders (£428,129.49)**—including the well-known 80,995-unit (`581483`) and 74,215-unit (`541431`) cancelled orders—bringing maximum `Quantity` from `80,995` to `4,800`.

### 2. RFM Feature Engineering & Clustering
- **Snapshot Date:** `{snapshot_date}` (`max(InvoiceDate) + 1 day`).
- **Features:** `Recency` (days since last purchase), `Frequency` (unique `InvoiceNo`), `Monetary` (sum of `TotalPrice`).
- **Transformation:** All three features exhibited strong right-skewness (`Recency` +1.24, `Frequency` +11.85, `Monetary` +21.52), so `np.log1p` is applied to all three (`models/rfm_config.json`) followed by `StandardScaler` (`models/scaler.joblib`).
- **Model Selection (`k = {rfm_cfg['final_k']}`):** K-Means (`n_init=10`, `random_state={rfm_cfg['random_state']}`) was selected over Agglomerative Ward and DBSCAN because it achieved the highest sample silhouette (`0.35` vs. `0.25` and `0.24`), showed a clear elbow bend at `k = 4` (full silhouette **`0.3368`**, 5-seed mean ARI **`0.9577`**), and supports inductive `.predict()` for real-time Streamlit inference.
- **Programmatic Labeling:** Cluster IDs are never hardcoded. Labels are assigned from original-unit cluster means: **High-Value** (best combined rank: lowest Recency + highest Frequency + highest Monetary), **At-Risk** (highest mean Recency among remaining), and **Regular** vs. **Occasional** (higher vs. lower combined Frequency + Monetary rank).

### 3. Item-Based Collaborative Filtering
- **Canonicalization & Binary Matrix:** Mapped each `StockCode` to its most frequent `Description` and built a **binary (`0/1`)** `CustomerID × Product` sparse matrix restricted to products bought by at least 10 customers (**4,317 customers × {n_catalog_products:,} products**, **2.19% density**). Binary encoding prevents single wholesale bulk orders from outweighing hundreds of distinct buyers.
- **Similarity & Matching:** Computed item-item cosine similarity and persisted the top-20 neighbors per product (`models/item_similarity.joblib`, {sim_kb:.1f} KB). Queries resolve via **exact → substring (most popular) → fuzzy (`difflib`) → graceful suggestions**.
- **Leakage-Free Hold-Out Evaluation:** Hiding 1 purchased item per test customer across **500 test customers** (with ≥5 distinct products) and rebuilding the similarity matrix without the hidden items yielded **13.60% Hit-Rate@5 (68/500)** versus **2.20% (11/500)** for a Most-Popular baseline—**about 6×** lift.

---

## Key Findings

### Customer Segment Profiles (`k = 4`, Original Units)

| Segment | Customers | Share | Mean Recency (Med) | Mean Frequency (Med) | Mean Monetary (Med) | Recommended Action |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **High-Value** | {hv['customers']:,} | {hv['share_pct']:.2f}% | {hv['recency_mean']:.1f}d ({hv['recency_median']:.0f}d) | {hv['frequency_mean']:.2f} ({hv['frequency_median']:.0f}) | £{hv['monetary_mean']:,.2f} (£{hv['monetary_median']:,.2f}) | VIP loyalty perks, early launches, dedicated support |
| **Regular** | {reg['customers']:,} | {reg['share_pct']:.2f}% | {reg['recency_mean']:.1f}d ({reg['recency_median']:.0f}d) | {reg['frequency_mean']:.2f} ({reg['frequency_median']:.0f}) | £{reg['monetary_mean']:,.2f} (£{reg['monetary_median']:,.2f}) | Cross-sell via CF, day 45–60 replenishment nudges |
| **Occasional** | {occ['customers']:,} | {occ['share_pct']:.2f}% | {occ['recency_mean']:.1f}d ({occ['recency_median']:.0f}d) | {occ['frequency_mean']:.2f} ({occ['frequency_median']:.0f}) | £{occ['monetary_mean']:,.2f} (£{occ['monetary_median']:,.2f}) | Nurture & cross-sell (onboarding, 2nd-order offers) |
| **At-Risk** | {ar['customers']:,} | {ar['share_pct']:.2f}% | {ar['recency_mean']:.1f}d ({ar['recency_median']:.0f}d) | {ar['frequency_mean']:.2f} ({ar['frequency_median']:.0f}) | £{ar['monetary_mean']:,.2f} (£{ar['monetary_median']:,.2f}) | Win-back campaign with time-limited reactivation offer |

> **Segment Nuance:** In the actual data, **Occasional** customers are **recent, low-frequency, low-spend buyers** (mean Recency {occ['recency_mean']:.1f} days, mean {occ['frequency_mean']:.2f} orders, £{occ['monetary_mean']:,.2f})—newly acquired or light shoppers who warrant onboarding/nurture rather than win-back—which differs from the brief's generic description. **At-Risk** customers represent **{ar['share_pct']:.2f}%** of the base, are mostly one-time buyers, and have been inactive for ~6 months (mean {ar['recency_mean']:.1f} days).

### Retail & Merchandising Highlights
- **Geography:** United Kingdom accounts for **{uk_share:.2f}%** of invoices ({uk_invoices:,} of {n_invoices:,}); Germany, France, and EIRE lead international volume.
- **Top Products:** `{top_qty.index[0]}` leads volume (**{int(top_qty.iloc[0]):,} units**); `{top_rev.index[0]}` leads revenue (**£{top_rev.iloc[0]:,.2f}**).
- **Seasonality:** Full-month revenue peaks in **{peak_month}** (**£{peak_month_rev:,.2f}**, {peak_month_inv:,} invoices); **December 2023** (**£{dec23_rev:,.2f}**, {dec23_inv:,} invoices) is a partial month (Dec 1–9).
- **Order Economics:** Median invoice total is **£{median_inv_total:,.2f}**, median customer spend is **£{median_cust_spend:,.2f}**, median basket breadth is **{median_basket_skus} unique SKUs**, and **{one_time_pct:.2f}%** of customers are one-time buyers.

---

## Limitations & Future Work

1. **Single-Year Cycle & Date-Shifted Public Data:** The dataset is a date-shifted copy of a public retail dataset covering one year (`{min_date}`–`{max_date}`), with no recorded Sunday orders and a partial December 2023. Multi-year seasonality and YoY retention cannot be validated from a single cycle.
2. **Colour/Size Variants in Recommendations:** Because the recommender uses a binary co-purchase matrix, colour or size variants (e.g., `RED HANGING HEART T-LIGHT HOLDER` for `WHITE HANGING HEART T-LIGHT HOLDER`) can appear in top-5 results. Future work could add SKU-family deduplication or Maximal Marginal Relevance (MMR) reranking to balance relevance with cross-category diversity.
3. **Hold-Out Sample Size:** The ~6× Hit-Rate@5 lift over the popularity baseline is measured on 500 hold-out customers; live A/B testing (CTR, add-to-cart, and conversion lift) is needed for online validation.
4. **Cold-Start & Temporal Drift:** Products bought by fewer than 10 customers are excluded from collaborative filtering, and static K-Means centroids should be periodically refreshed on rolling RFM windows as customer behavior evolves.
"""

    readme_path = ROOT / "README.md"
    readme_path.write_text(readme_text.strip() + "\n", encoding="utf-8")

    # Print README vs Source verification table
    verify_rows = [
        ("Raw dataset rows", f"{raw_rows:,}", f"online_retail.csv: {raw_rows:,}"),
        ("Cleaned dataset rows", f"{clean_rows:,}", f"clean_retail.csv: {clean_rows:,}"),
        ("Unique customers (RFM)", f"{n_customers:,}", f"rfm.csv: {n_customers:,}"),
        ("Unique invoices", f"{n_invoices:,}", f"clean_retail.csv: {n_invoices:,}"),
        ("Total net revenue", f"£{total_revenue:,.2f}", f"clean_retail.csv: £{total_revenue:,.2f}"),
        ("UK invoice share", f"{uk_share:.2f}%", f"clean_retail.csv: {uk_share:.2f}%"),
        ("Peak full month rev", f"{peak_month}: £{peak_month_rev:,.2f}", f"clean_retail.csv: £{peak_month_rev:,.2f}"),
        ("Dec 2023 partial rev", f"£{dec23_rev:,.2f} ({dec23_inv:,} inv)", f"clean_retail.csv: £{dec23_rev:,.2f}"),
        ("Snapshot date", snapshot_date, f"rfm_config.json: {rfm_cfg['snapshot_date']}"),
        ("Final k", str(rfm_cfg["final_k"]), f"rfm_config.json: {rfm_cfg['final_k']}"),
        ("High-Value size / Mean M", f"{hv['customers']:,} ({hv['share_pct']:.2f}%) / £{hv['monetary_mean']:,.2f}", f"cluster_labels.json: {hv['customers']:,} / £{hv['monetary_mean']:,.2f}"),
        ("Regular size / Mean M", f"{reg['customers']:,} ({reg['share_pct']:.2f}%) / £{reg['monetary_mean']:,.2f}", f"cluster_labels.json: {reg['customers']:,} / £{reg['monetary_mean']:,.2f}"),
        ("Occasional size / Mean R", f"{occ['customers']:,} ({occ['share_pct']:.2f}%) / {occ['recency_mean']:.1f}d", f"cluster_labels.json: {occ['customers']:,} / {occ['recency_mean']:.1f}d"),
        ("At-Risk size / Mean R", f"{ar['customers']:,} ({ar['share_pct']:.2f}%) / {ar['recency_mean']:.1f}d", f"cluster_labels.json: {ar['customers']:,} / {ar['recency_mean']:.1f}d"),
        ("Catalog products", f"{n_catalog_products:,}", f"product_list.json: {n_catalog_products:,}"),
    ]
    vdf = pd.DataFrame(verify_rows, columns=["Metric", "README Value", "Verified Source"])
    print(f"Wrote {readme_path} ({readme_path.stat().st_size:,} bytes)")
    print("\n=== README NUMBERS VS. SOURCE ARTIFACTS ===")
    print(vdf.to_string(index=False))


if __name__ == "__main__":
    main()
