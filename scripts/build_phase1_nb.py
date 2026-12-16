import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
nb.metadata["language_info"] = {
    "name": "python",
    "version": "3.12",
}

cells = []

def md(text: str):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text: str):
    cells.append(nbf.v4.new_code_cell(text.strip()))

# Title & Introduction
md("""
# Shopper Spectrum: Customer Segmentation & Product Recommendations in E-Commerce

**Domain:** E-Commerce & Retail Analytics  
**Objectives:**
1. Explore and clean historical online retail transaction data.
2. Perform Exploratory Data Analysis (EDA) across geography, products, time, and monetary value.
3. Segment customers using **RFM (Recency, Frequency, Monetary)** analysis and unsupervised clustering (**K-Means**), evaluated via Elbow Inertia and Silhouette Score.
4. Build an **Item-Based Collaborative Filtering** product recommendation engine using cosine similarity.
5. Persist all trained artifacts in `models/` for real-time inference in the Streamlit web application (`app.py`).

---

## Phase 1: Setup & Data Understanding
""")

# Cell 1: Imports & configuration
md("""
### 1.1 Environment Setup, Imports & Directory Configuration

We import the core data science and visualization libraries, fix `RANDOM_STATE = 42` for full reproducibility across the project, configure display formatting, and resolve project paths dynamically so the notebook runs reliably from either the project root or `notebooks/`.
""")

code("""
import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

warnings.filterwarnings("ignore")

# Global reproducibility seed
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Resolve project root (automatically mounts Google Drive when running on Google Colab)
if "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")
    PROJECT_ROOT = Path("/content/drive/MyDrive/shopper_spectrum")
else:
    PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

# Ensure output directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Clean display and plotting defaults
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 120)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
sns.set_theme(style="whitegrid", palette="viridis")

print(f"Project Root : {PROJECT_ROOT}")
print(f"Data Dir     : {DATA_DIR}")
print(f"Models Dir   : {MODELS_DIR}")
print(f"Figures Dir  : {FIGURES_DIR}")
print(f"RANDOM_STATE : {RANDOM_STATE}")
""")

# Cell 2: Load dataset (CSV or XLSX, UTF-8 with ISO-8859-1 fallback) + parse InvoiceDate
md("""
### 1.2 Load Dataset & Parse Dates

We write a robust loader that accepts either `.csv` or `.xlsx` files inside `data/`. For CSV files, it tries `utf-8` first and automatically falls back to `ISO-8859-1` (common in retail transaction exports). We then parse `InvoiceDate` into a proper `datetime64[ns]` column so all downstream temporal and RFM calculations are exact.
""")

code("""
def load_retail_dataset(data_dir: Path) -> pd.DataFrame:
    \"\"\"Load online retail data from CSV (UTF-8 -> ISO-8859-1 fallback) or Excel (.xlsx).\"\"\"
    candidates = [
        data_dir / "online_retail.csv",
        data_dir / "online_retail.xlsx",
    ]
    file_path = next((p for p in candidates if p.exists()), None)
    if file_path is None:
        raise FileNotFoundError(
            f"No dataset found in {data_dir}. Expected online_retail.csv or online_retail.xlsx."
        )

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        try:
            df_loaded = pd.read_csv(
                file_path,
                encoding="utf-8",
                dtype={"InvoiceNo": str, "StockCode": str},
            )
            encoding_used = "utf-8"
        except UnicodeDecodeError:
            df_loaded = pd.read_csv(
                file_path,
                encoding="ISO-8859-1",
                dtype={"InvoiceNo": str, "StockCode": str},
            )
            encoding_used = "ISO-8859-1"
        print(f"Loaded CSV : {file_path.name} (encoding={encoding_used})")
    elif suffix in {".xlsx", ".xls"}:
        df_loaded = pd.read_excel(
            file_path,
            dtype={"InvoiceNo": str, "StockCode": str},
            engine="openpyxl",
        )
        print(f"Loaded Excel: {file_path.name}")
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    # Parse InvoiceDate as datetime
    df_loaded["InvoiceDate"] = pd.to_datetime(df_loaded["InvoiceDate"], errors="coerce")
    return df_loaded


raw_df = load_retail_dataset(DATA_DIR)
print(f"Dataset Shape: {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns")
""")

# Cell 3: Schema, head, tail, and numeric summary statistics
md("""
### 1.3 Initial Inspection: Schema, Sample Rows & Numeric Summary

Inspecting column data types, the first/last rows (`head` and `tail`), and `describe()` for numeric fields lets us verify that columns parsed cleanly and immediately surfaces extreme values (such as negative quantities or unit prices).
""")

code("""
print("=== Data Types ===")
print(raw_df.dtypes)

print("\\n=== First 5 Rows ===")
display(raw_df.head())

print("\\n=== Last 5 Rows ===")
display(raw_df.tail())

print("\\n=== Numeric Summary Statistics ===")
display(raw_df.describe().T)
""")

# Cell 4: Missing values, duplicates, cardinalities, date range
md("""
### 1.4 Missing Values, Duplicates, Cardinalities & Date Range

Here we quantify missing values (both raw counts and percentages), exact duplicate transaction rows, unique entity counts (`CustomerID`, `StockCode`, `Description`, `InvoiceNo`, `Country`), and the overall transaction time span.
""")

code("""
total_rows = len(raw_df)

# Missing values per column
missing_summary = pd.DataFrame({
    "Missing Count": raw_df.isna().sum(),
    "Missing (%)": (raw_df.isna().mean() * 100).round(2),
})
print("=== Missing Values per Column ===")
display(missing_summary)

# Duplicate rows
duplicate_rows = int(raw_df.duplicated().sum())
print(f"Exact Duplicate Rows : {duplicate_rows:,} ({duplicate_rows / total_rows * 100:.2f}%)")

# Unique counts
cardinality_summary = pd.DataFrame({
    "Entity": [
        "Unique Customers (non-null CustomerID)",
        "Unique Products (StockCode)",
        "Unique Product Descriptions (non-null)",
        "Unique Invoices (InvoiceNo)",
        "Unique Countries",
    ],
    "Count": [
        raw_df["CustomerID"].nunique(dropna=True),
        raw_df["StockCode"].nunique(dropna=True),
        raw_df["Description"].nunique(dropna=True),
        raw_df["InvoiceNo"].nunique(dropna=True),
        raw_df["Country"].nunique(dropna=True),
    ],
})
print("\\n=== Entity Cardinalities ===")
display(cardinality_summary)

# Date range
min_date = raw_df["InvoiceDate"].min()
max_date = raw_df["InvoiceDate"].max()
invalid_dates = int(raw_df["InvoiceDate"].isna().sum())
print(f"Date Range           : {min_date}  to  {max_date}  ({(max_date - min_date).days} days)")
print(f"Unparseable Dates    : {invalid_dates:,}")
""")

# Cell 5: Data quality audit table (Phase 1 Checkpoint)
md("""
### 1.5 Data Quality Audit & Phase 1 Checkpoint

We explicitly audit every anomaly required for downstream cleaning:
- Missing `CustomerID` and missing `Description`
- Exact duplicate rows
- Cancelled invoices (`InvoiceNo` starting with `'C'`)
- Non-positive quantities (`Quantity <= 0`) and non-positive unit prices (`UnitPrice <= 0`)
- Combined non-positive rows (`Quantity <= 0` or `UnitPrice <= 0`)
- Union of all rows failing at least one core cleaning rule (missing `CustomerID`, cancelled invoice, `Quantity <= 0`, or `UnitPrice <= 0`)

This produces our Phase 1 checkpoint table of data quality issues and their exact row counts.
""")

code("""
is_missing_customer = raw_df["CustomerID"].isna()
is_missing_desc = raw_df["Description"].isna()
is_duplicate = raw_df.duplicated()
is_cancelled = raw_df["InvoiceNo"].astype(str).str.strip().str.upper().str.startswith("C")
is_qty_nonpos = raw_df["Quantity"] <= 0
is_price_nonpos = raw_df["UnitPrice"] <= 0
is_qty_or_price_nonpos = is_qty_nonpos | is_price_nonpos
is_any_core_issue = is_missing_customer | is_cancelled | is_qty_nonpos | is_price_nonpos

quality_issues_df = pd.DataFrame([
    {
        "Data Quality Issue": "Missing CustomerID",
        "Row Count": int(is_missing_customer.sum()),
        "% of Dataset": round(is_missing_customer.mean() * 100, 2),
    },
    {
        "Data Quality Issue": "Missing Description",
        "Row Count": int(is_missing_desc.sum()),
        "% of Dataset": round(is_missing_desc.mean() * 100, 2),
    },
    {
        "Data Quality Issue": "Exact Duplicate Rows",
        "Row Count": int(is_duplicate.sum()),
        "% of Dataset": round(is_duplicate.mean() * 100, 2),
    },
    {
        "Data Quality Issue": "Cancelled Invoices (InvoiceNo starts with 'C')",
        "Row Count": int(is_cancelled.sum()),
        "% of Dataset": round(is_cancelled.mean() * 100, 2),
    },
    {
        "Data Quality Issue": "Non-positive Quantity (Quantity <= 0)",
        "Row Count": int(is_qty_nonpos.sum()),
        "% of Dataset": round(is_qty_nonpos.mean() * 100, 2),
    },
    {
        "Data Quality Issue": "Non-positive UnitPrice (UnitPrice <= 0)",
        "Row Count": int(is_price_nonpos.sum()),
        "% of Dataset": round(is_price_nonpos.mean() * 100, 2),
    },
    {
        "Data Quality Issue": "Quantity <= 0 OR UnitPrice <= 0",
        "Row Count": int(is_qty_or_price_nonpos.sum()),
        "% of Dataset": round(is_qty_or_price_nonpos.mean() * 100, 2),
    },
    {
        "Data Quality Issue": "Union of Core Filtering Rules (Missing CustomerID / Cancelled / Qty<=0 / Price<=0)",
        "Row Count": int(is_any_core_issue.sum()),
        "% of Dataset": round(is_any_core_issue.mean() * 100, 2),
    },
])

print("=== PHASE 1 CHECKPOINT: DATA QUALITY ISSUES SUMMARY ===")
print(quality_issues_df.to_string(index=False))
display(quality_issues_df)
""")

md("""
### 1.6 Phase 1 Key Findings & Data Quality Summary

1. **Dataset Scale & Coverage:** The raw dataset contains **541,909 transaction line items** across **8 columns**, spanning **373 days** (`2022-12-01 08:26:00` to `2023-12-09 12:50:00`) with **0 unparseable dates**. It covers **4,372 unique identified customers**, **25,900 invoices**, **4,070 stock codes** (**4,223 unique descriptions**), and **38 countries**.
2. **Missing Customer Identifiers (24.93%):** **135,080 rows** lack a `CustomerID`. Because both RFM customer segmentation and customer-product collaborative filtering require customer attribution, these guest/unidentified transactions must be removed in Phase 2.
3. **Missing Product Descriptions (0.27%):** **1,454 rows** have a null `Description`. We will verify in Phase 2 whether any remain after removing null `CustomerID` and non-positive rows, and clean whitespace/casing inconsistencies (evidenced by 4,223 descriptions vs. 4,070 stock codes).
4. **Cancelled Invoices (1.71%):** **9,288 rows** have an `InvoiceNo` beginning with `'C'`, representing order cancellations/returns that must be excluded from completed purchase behavior.
5. **Non-Positive Quantities & Prices (2.18% combined):** **10,624 rows** have `Quantity <= 0` (down to `-80,995`, reflecting returns and inventory adjustments) and **2,517 rows** have `UnitPrice <= 0` (including zero-price promotions/adjustments and negative bad-debt entries down to `-11,062.06`). Together, **11,805 rows** fail `Quantity > 0` or `UnitPrice > 0`.
6. **Exact Duplicate Rows (0.97%):** **5,268 rows** are exact duplicates across all 8 columns and should be inspected/deduplicated during preprocessing so monetary totals and item co-occurrence counts are not inflated.
7. **Overall Filtering Impact:** Applying the four core business validity filters (non-null `CustomerID`, non-cancelled `InvoiceNo`, `Quantity > 0`, `UnitPrice > 0`) flags **144,025 rows (26.58%)**, leaving **397,884 valid customer-attributed purchase line items** before deduplication.
""")

nb.cells = cells
out_path = Path(__file__).resolve().parent.parent / "notebooks" / "shopper_spectrum.ipynb"
nbf.write(nb, out_path)
print(f"Wrote notebook with {len(nb.cells)} cells to {out_path}")
