import json
from pathlib import Path
import nbformat as nbf
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
nb_path = ROOT / "notebooks" / "shopper_spectrum.ipynb"
nb = nbf.read(nb_path, as_version=4)

# Idempotency: strip from Phase 8 header onward if already present
phase8_idx = None
for i, cell in enumerate(nb.cells):
    if cell.cell_type == "markdown" and "## Phase 8:" in cell.source:
        phase8_idx = i
        break
if phase8_idx is not None:
    nb.cells = nb.cells[:phase8_idx]

# Load verified numbers directly from saved data & model artifacts (never from memory)
clean_df = pd.read_csv(
    ROOT / "data" / "clean_retail.csv",
    dtype={"InvoiceNo": str, "StockCode": str, "CustomerID": str},
    parse_dates=["InvoiceDate"],
)
with open(ROOT / "models" / "cluster_labels.json", "r", encoding="utf-8") as f:
    cluster_meta = json.load(f)
with open(ROOT / "models" / "rfm_config.json", "r", encoding="utf-8") as f:
    rfm_cfg = json.load(f)
with open(ROOT / "models" / "product_list.json", "r", encoding="utf-8") as f:
    product_records = json.load(f)

profiles = cluster_meta["segment_profiles"]
n_rows = len(clean_df)
n_customers = clean_df["CustomerID"].nunique()
n_invoices = clean_df["InvoiceNo"].nunique()
total_rev = clean_df["TotalPrice"].sum()
uk_share = clean_df[clean_df["Country"] == "United Kingdom"]["InvoiceNo"].nunique() / n_invoices * 100

top_qty_prod = clean_df.groupby("Description")["Quantity"].sum().sort_values(ascending=False)
top_rev_prod = clean_df.groupby("Description")["TotalPrice"].sum().sort_values(ascending=False)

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

hv = profiles["High-Value"]
reg = profiles["Regular"]
occ = profiles["Occasional"]
ar = profiles["At-Risk"]

new_cells = []

def md(text: str):
    new_cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text: str):
    new_cells.append(nbf.v4.new_code_cell(text.strip()))

md(f"""
---

## Phase 8: Business Insights & Executive Summary

### 8.1 Customer Segments & Action Playbook

Across **{n_customers:,} customers**, **{n_invoices:,} invoices**, and **£{total_rev:,.2f}** in verified net merchandise revenue ({n_rows:,} clean line items), K-Means (`k = {rfm_cfg['final_k']}`) on `log1p`-transformed, standardized RFM features separates the customer base into four distinct, stable segments:

| Segment | Customers | Share | Mean Recency | Mean Frequency | Mean Monetary | Core Strategy |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **High-Value** | {hv['customers']:,} | {hv['share_pct']:.2f}% | {hv['recency_mean']:.1f} days | {hv['frequency_mean']:.2f} | £{hv['monetary_mean']:,.2f} | **Retain & Reward:** VIP loyalty tier, early seasonal access, dedicated account perks (avoid broad discounting). |
| **Regular** | {reg['customers']:,} | {reg['share_pct']:.2f}% | {reg['recency_mean']:.1f} days | {reg['frequency_mean']:.2f} | £{reg['monetary_mean']:,.2f} | **Grow & Upsell:** Cross-sell via collaborative filtering, replenishment nudges at day 45–60, basket-size incentives. |
| **Occasional** | {occ['customers']:,} | {occ['share_pct']:.2f}% | {occ['recency_mean']:.1f} days | {occ['frequency_mean']:.2f} | £{occ['monetary_mean']:,.2f} | **Nurture & Convert:** Recent, low-frequency, low-spend buyers (new/light shoppers)—use onboarding & second-order offers rather than win-back messaging. |
| **At-Risk** | {ar['customers']:,} | {ar['share_pct']:.2f}% | {ar['recency_mean']:.1f} days | {ar['frequency_mean']:.2f} | £{ar['monetary_mean']:,.2f} | **Win Back:** Lapsed ~6+ months (mostly one-time buyers)—trigger time-limited reactivation offers featuring top-selling items. |

### 8.2 Merchandising, Geography & Seasonal Takeaways

1. **Top Products (Volume vs. Revenue):** `{top_qty_prod.index[0]}` leads unit volume (**{int(top_qty_prod.iloc[0]):,} units**), while `{top_rev_prod.index[0]}` is the #1 revenue driver (**£{top_rev_prod.iloc[0]:,.2f}**). Cross-selling coordinated collections (e.g., Regency tableware, Pantry tins) via the {len(product_records):,}-product collaborative filtering engine delivers roughly a **6× lift** in Hit-Rate@5 over a popularity baseline on a 500-customer hold-out sample.
2. **Geographic Concentration:** The United Kingdom generates **{uk_share:.2f}%** of invoices; Germany, France, and EIRE lead international markets and represent the strongest targets for localized shipping and marketing campaigns.
3. **Seasonal & Intra-Week Cadence:** Over this single observed annual cycle, revenue ramps sharply into Q4 and peaks in **{peak_month}** (**£{peak_month_rev:,.2f}** across **{peak_month_inv:,} invoices**). **December 2023** (**£{dec23_rev:,.2f}**, {dec23_inv:,} invoices) is a **partial month** (Dec 1–9 only) maintaining peak daily velocity. Ordering concentrates on weekdays (peaking Friday at midday) with **no recorded orders on Sunday**.
4. **Operational Caveats:** Because this dataset is a date-shifted copy of a public retail dataset covering a single year, multi-year seasonal trends cannot be inferred. In addition, item-based cosine similarity can surface colour/size variants for certain SKUs; production deployments should layer SKU-family deduplication or diversity reranking where cross-category discovery is preferred.
""")

# Final verification code cell confirming all end-to-end deliverables exist
md("""
### 8.3 End-to-End Artifact & Deliverable Verification

This final cell verifies that all model artifacts and figure outputs required by `app.py` and the project brief are present on disk.
""")

code("""
required_models = [
    "scaler.joblib",
    "kmeans_model.joblib",
    "cluster_labels.json",
    "rfm_config.json",
    "item_similarity.joblib",
    "product_list.json",
]
for fname in required_models:
    fpath = MODELS_DIR / fname
    assert fpath.exists(), f"Missing model artifact: {fpath}"

fig_files = sorted(FIGURES_DIR.iterdir())
assert len(fig_files) >= 19, f"Expected >= 19 figures, found {len(fig_files)}"

print("=== PHASE 8 FINAL VERIFICATION PASSED ===")
print(f"Model Artifacts Verified : {len(required_models)} / {len(required_models)}")
print(f"Figures Verified         : {len(fig_files)} files in outputs/figures/")
print(f"Catalog Products Ready   : {len(product_records):,}")
""")

nb.cells.extend(new_cells)
nbf.write(nb, nb_path)
print(f"Appended {len(new_cells)} Phase 8 cells. Total cells: {len(nb.cells)}")
