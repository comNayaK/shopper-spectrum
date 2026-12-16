# Shopper Spectrum: Customer Segmentation & Product Recommendations in E-Commerce

An end-to-end retail analytics and machine learning project combining **RFM-based Customer Segmentation (K-Means)** with **Item-Based Collaborative Filtering Product Recommendations**, packaged with a reproducible Jupyter notebook, shared inference modules, automated tests, and an interactive **Streamlit** web application.

---

## Business Problem

Online retail platforms generate high-volume transaction logs that contain actionable signals about customer loyalty, churn risk, and product affinity. Without structured analytics, marketing teams rely on one-size-fits-all promotions that under-serve high-value accounts and miss cross-sell opportunities.

**Shopper Spectrum** solves two core e-commerce problems:
1. **Customer Segmentation:** Group customers into interpretable behavioral tiers (**High-Value**, **Regular**, **Occasional**, **At-Risk**) using Recency, Frequency, and Monetary (RFM) analysis so retention and loyalty campaigns can be tailored per segment.
2. **Product Recommendations:** Recommend the top 5 most similar products for any catalog item using item-based collaborative filtering so shoppers and merchandisers can discover relevant add-ons in real time.

---

## Dataset Description

- **Source:** `data/online_retail.csv` — a date-shifted copy of a public UK online retail transaction dataset spanning **one annual cycle** (`2022-12-01` to `2023-12-09`).
- **Raw Size:** **541,909 rows × 8 columns** (`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`).
- **Cleaned Size (`data/clean_retail.csv`):** **388,238 rows × 13 columns** (153,671 rows removed, 28.36%), covering **4,323 unique customers**, **18,274 invoices**, **3,643 unique StockCodes**, **37 countries**, and **£8,307,793.15** in verified net merchandise revenue.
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
│   ├── item_similarity.joblib    # Compressed top-20 neighbors per product (350.0 KB)
│   └── product_list.json         # Popularity-sorted catalog (2,767 products, 197.1 KB)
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
python scripts/build_phase1_nb.py && python scripts/add_phase2_nb.py && \
python scripts/add_phase3_nb.py && python scripts/add_phase4_nb.py && \
python scripts/add_phase5_nb.py && python scripts/add_phase6_nb.py && \
python scripts/add_phase8_nb.py && \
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
- **Snapshot Date:** `2023-12-10` (`max(InvoiceDate) + 1 day`).
- **Features:** `Recency` (days since last purchase), `Frequency` (unique `InvoiceNo`), `Monetary` (sum of `TotalPrice`).
- **Transformation:** All three features exhibited strong right-skewness (`Recency` +1.24, `Frequency` +11.85, `Monetary` +21.52), so `np.log1p` is applied to all three (`models/rfm_config.json`) followed by `StandardScaler` (`models/scaler.joblib`).
- **Model Selection (`k = 4`):** K-Means (`n_init=10`, `random_state=42`) was selected over Agglomerative Ward and DBSCAN because it achieved the highest sample silhouette (`0.35` vs. `0.25` and `0.24`), showed a clear elbow bend at `k = 4` (full silhouette **`0.3368`**, 5-seed mean ARI **`0.9577`**), and supports inductive `.predict()` for real-time Streamlit inference.
- **Programmatic Labeling:** Cluster IDs are never hardcoded. Labels are assigned from original-unit cluster means: **High-Value** (best combined rank: lowest Recency + highest Frequency + highest Monetary), **At-Risk** (highest mean Recency among remaining), and **Regular** vs. **Occasional** (higher vs. lower combined Frequency + Monetary rank).

### 3. Item-Based Collaborative Filtering
- **Canonicalization & Binary Matrix:** Mapped each `StockCode` to its most frequent `Description` and built a **binary (`0/1`)** `CustomerID × Product` sparse matrix restricted to products bought by at least 10 customers (**4,317 customers × 2,767 products**, **2.19% density**). Binary encoding prevents single wholesale bulk orders from outweighing hundreds of distinct buyers.
- **Similarity & Matching:** Computed item-item cosine similarity and persisted the top-20 neighbors per product (`models/item_similarity.joblib`, 350.0 KB). Queries resolve via **exact → substring (most popular) → fuzzy (`difflib`) → graceful suggestions**.
- **Leakage-Free Hold-Out Evaluation:** Hiding 1 purchased item per test customer across **500 test customers** (with ≥5 distinct products) and rebuilding the similarity matrix without the hidden items yielded **13.60% Hit-Rate@5 (68/500)** versus **2.20% (11/500)** for a Most-Popular baseline—**about 6×** lift.

---

## Key Findings

### Customer Segment Profiles (`k = 4`, Original Units)

| Segment | Customers | Share | Mean Recency (Med) | Mean Frequency (Med) | Mean Monetary (Med) | Recommended Action |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **High-Value** | 712 | 16.47% | 12.0d (8d) | 13.56 (10) | £7,598.73 (£3,594.66) | VIP loyalty perks, early launches, dedicated support |
| **Regular** | 1,193 | 27.60% | 69.6d (55d) | 4.04 (4) | £1,623.15 (£1,312.14) | Cross-sell via CF, day 45–60 replenishment nudges |
| **Occasional** | 848 | 19.62% | 19.3d (18d) | 2.05 (2) | £516.65 (£439.83) | Nurture & cross-sell (onboarding, 2nd-order offers) |
| **At-Risk** | 1,570 | 36.32% | 186.8d (183d) | 1.31 (1) | £333.10 (£287.45) | Win-back campaign with time-limited reactivation offer |

> **Segment Nuance:** In the actual data, **Occasional** customers are **recent, low-frequency, low-spend buyers** (mean Recency 19.3 days, mean 2.05 orders, £516.65)—newly acquired or light shoppers who warrant onboarding/nurture rather than win-back—which differs from the brief's generic description. **At-Risk** customers represent **36.32%** of the base, are mostly one-time buyers, and have been inactive for ~6 months (mean 186.8 days).

### Retail & Merchandising Highlights
- **Geography:** United Kingdom accounts for **90.11%** of invoices (16,467 of 18,274); Germany, France, and EIRE lead international volume.
- **Top Products:** `WORLD WAR 2 GLIDERS ASSTD DESIGNS` leads volume (**54,079 units**); `REGENCY CAKESTAND 3 TIER` leads revenue (**£138,324.85**).
- **Seasonality:** Full-month revenue peaks in **2023-11** (**£1,123,157.70**, 2,631 invoices); **December 2023** (**£342,713.26**, 771 invoices) is a partial month (Dec 1–9).
- **Order Economics:** Median invoice total is **£300.63**, median customer spend is **£656.25**, median basket breadth is **15 unique SKUs**, and **34.72%** of customers are one-time buyers.

---

## Limitations & Future Work

1. **Single-Year Cycle & Date-Shifted Public Data:** The dataset is a date-shifted copy of a public retail dataset covering one year (`2022-12-01`–`2023-12-09`), with no recorded Sunday orders and a partial December 2023. Multi-year seasonality and YoY retention cannot be validated from a single cycle.
2. **Colour/Size Variants in Recommendations:** Because the recommender uses a binary co-purchase matrix, colour or size variants (e.g., `RED HANGING HEART T-LIGHT HOLDER` for `WHITE HANGING HEART T-LIGHT HOLDER`) can appear in top-5 results. Future work could add SKU-family deduplication or Maximal Marginal Relevance (MMR) reranking to balance relevance with cross-category diversity.
3. **Hold-Out Sample Size:** The ~6× Hit-Rate@5 lift over the popularity baseline is measured on 500 hold-out customers; live A/B testing (CTR, add-to-cart, and conversion lift) is needed for online validation.
4. **Cold-Start & Temporal Drift:** Products bought by fewer than 10 customers are excluded from collaborative filtering, and static K-Means centroids should be periodically refreshed on rolling RFM windows as customer behavior evolves.
