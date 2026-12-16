import nbformat as nbf
from pathlib import Path

nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "shopper_spectrum.ipynb"
nb = nbf.read(nb_path, as_version=4)

# Ensure idempotency: if Phase 2 was already added, strip from Phase 2 header onward
phase2_idx = None
for i, cell in enumerate(nb.cells):
    if cell.cell_type == "markdown" and "## Phase 2:" in cell.source:
        phase2_idx = i
        break
if phase2_idx is not None:
    nb.cells = nb.cells[:phase2_idx]

new_cells = []

def md(text: str):
    new_cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text: str):
    new_cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
---

## Phase 2: Data Preprocessing & Feature Engineering
""")

# 2.1 Sequential Cleaning Pipeline (Steps 1-5) + Step-by-Step Audit Log
md("""
### 2.1 Core Cleaning Pipeline (Steps 1–5) & Row-Count Audit Log

We apply the first five cleaning rules strictly in order, logging exact before/after row counts at every stage:
1. Drop rows with missing `CustomerID` and cast `CustomerID` from `float` → `int` → `str` (eliminating trailing `.0`).
2. Remove cancelled invoices (`InvoiceNo` starting with `'C'`).
3. Remove rows with `Quantity <= 0` or `UnitPrice <= 0`.
4. Drop exact duplicate rows across all columns.
5. Standardize `Description` (strip whitespace and convert to uppercase) and drop any remaining null or empty descriptions.
""")

code("""
cleaning_log = []

def log_step(step_name: str, before: int, after: int):
    removed = before - after
    pct_removed = (removed / before * 100) if before > 0 else 0.0
    cleaning_log.append({
        "Step": step_name,
        "Rows Before": before,
        "Rows After": after,
        "Rows Removed": removed,
        "% Removed (Step)": round(pct_removed, 2),
    })

clean_df = raw_df.copy()

# Step 1: Drop missing CustomerID and cast to int -> str
n_before = len(clean_df)
clean_df = clean_df.dropna(subset=["CustomerID"]).copy()
clean_df["CustomerID"] = clean_df["CustomerID"].astype(int).astype(str)
log_step("1. Drop missing CustomerID & cast to str", n_before, len(clean_df))

# Step 2: Remove cancelled invoices (InvoiceNo starting with 'C')
n_before = len(clean_df)
clean_df["InvoiceNo"] = clean_df["InvoiceNo"].astype(str).str.strip()
clean_df = clean_df[~clean_df["InvoiceNo"].str.upper().str.startswith("C")].copy()
log_step("2. Remove cancelled invoices ('C...')", n_before, len(clean_df))

# Step 3: Remove rows with Quantity <= 0 or UnitPrice <= 0
n_before = len(clean_df)
clean_df = clean_df[(clean_df["Quantity"] > 0) & (clean_df["UnitPrice"] > 0)].copy()
log_step("3. Remove Quantity <= 0 or UnitPrice <= 0", n_before, len(clean_df))

# Step 4: Drop exact duplicate rows
n_before = len(clean_df)
clean_df = clean_df.drop_duplicates().copy()
log_step("4. Drop exact duplicate rows", n_before, len(clean_df))

# Step 5: Standardize Description (strip + uppercase) and drop null/empty Description
n_before = len(clean_df)
clean_df = clean_df.dropna(subset=["Description"]).copy()
clean_df["Description"] = clean_df["Description"].astype(str).str.strip().str.upper()
clean_df = clean_df[clean_df["Description"] != ""].copy()
log_step("5. Standardize & drop null Description", n_before, len(clean_df))

print(f"Rows after Steps 1–5: {len(clean_df):,}")
""")

# 2.2 Feature Engineering (Step 6)
md("""
### 2.2 Feature Engineering (Step 6)

We engineer `TotalPrice = Quantity * UnitPrice` to represent line-item revenue, along with calendar/time features (`Year`, `Month`, `DayOfWeek`, `Hour`) extracted from `InvoiceDate` to support temporal purchase-trend analysis in Phase 3.
""")

code("""
clean_df["TotalPrice"] = clean_df["Quantity"] * clean_df["UnitPrice"]
clean_df["Year"] = clean_df["InvoiceDate"].dt.year
clean_df["Month"] = clean_df["InvoiceDate"].dt.month
clean_df["DayOfWeek"] = clean_df["InvoiceDate"].dt.day_name()
clean_df["Hour"] = clean_df["InvoiceDate"].dt.hour

display(
    clean_df[["InvoiceNo", "StockCode", "Description", "Quantity", "UnitPrice", "TotalPrice", "Year", "Month", "DayOfWeek", "Hour"]].head()
)
""")

# 2.3 Non-Product StockCodes Removal (Step 7)
md("""
### 2.3 Identify & Remove Non-Product StockCodes (Step 7)

Standard merchandise SKUs in this retail catalog follow a 5-digit pattern (optionally followed by variant letters, e.g., `85123A`). Operational line items such as postage (`POST`, `DOT`), carriage (`C2`), manual accounting adjustments (`M`), discounts (`D`), bank charges (`BANK CHARGES`), and nominal £0.001 placeholder add-ons (`PADS`) are **not physical retail products**. Leaving them in would:
- Pollute the collaborative filtering item-similarity matrix (recommending "POSTAGE" or "MANUAL" alongside giftware).
- Distort product-level sales rankings and customer purchase-frequency metrics.

Below we inspect every non-standard `StockCode` present in the dataset, remove them, and log the impact in our before/after table.
""")

code("""
clean_df["StockCode"] = clean_df["StockCode"].astype(str).str.strip().str.upper()

# Explicit 5-digit StockCodes that are shipping/packing fees rather than physical merchandise
EXTRA_NON_PRODUCT_CODES = {
    "23444",  # NEXT DAY CARRIAGE (express shipping fee)
    "23574",  # PACKING CHARGE (order packing fee)
}

# Inspect all non-product StockCodes (non-standard pattern OR explicit fee codes)
non_product_mask = (~clean_df["StockCode"].str.match(r"^\\d{5}[A-Z]*$")) | (
    clean_df["StockCode"].isin(EXTRA_NON_PRODUCT_CODES)
)
non_product_summary = (
    clean_df.loc[non_product_mask]
    .groupby(["StockCode", "Description"], as_index=False)
    .agg(
        Rows=("Quantity", "size"),
        Total_Quantity=("Quantity", "sum"),
        Total_Revenue=("TotalPrice", "sum"),
    )
    .sort_values("Rows", ascending=False)
)

print("=== Non-Product StockCodes Identified for Removal ===")
display(non_product_summary)

# Remove non-product StockCodes
n_before = len(clean_df)
clean_df = clean_df.loc[~non_product_mask].copy()
log_step("7. Remove non-product StockCodes (fees/shipping/adjustments)", n_before, len(clean_df))

print(f"Rows after Step 7: {len(clean_df):,}")
""")

# 2.3b Step 8: Match and Remove Fully Reversed Sales
md("""
### 2.3b Match & Remove Fully Reversed Sales (Step 8)

Dropping `'C'` cancellation rows alone removes only the negative half of a returned order—the original positive purchase row still remains in `clean_df`, inflating customer `Monetary` spend, `Frequency`, and product demand. To remove fully reversed sales cleanly and deterministically:
1. Extract all customer-attributed cancellation rows (`InvoiceNo` starting with `'C'`) from `raw_df` with `RevQty = -Quantity > 0`.
2. Index all positive sales in `clean_df` by `(CustomerID, StockCode, Quantity)` into date-sorted lists of `(InvoiceDate, row_index)`.
3. Iterate over cancellations in chronological order and pop the **latest prior sale** (`sale_date <= cancel_date`) matching `(CustomerID, StockCode, RevQty)`, ensuring one-to-one matching.
4. Print side-by-side evidence for the top 10 matched sales by `TotalPrice`, confirm whether `581483` and `541431` are matched, drop all matched rows from `clean_df`, and log Step 8 in the audit table.
""")

code("""
from bisect import bisect_right
from collections import defaultdict

# 1. Build `cancel` from raw_df
cancel = raw_df[
    raw_df["InvoiceNo"].astype(str).str.strip().str.upper().str.startswith("C")
    & raw_df["CustomerID"].notna()
].copy()
cancel["CustomerID"] = cancel["CustomerID"].astype(int).astype(str)
cancel["StockCode"] = cancel["StockCode"].astype(str).str.strip().str.upper()
cancel["InvoiceNo"] = cancel["InvoiceNo"].astype(str).str.strip()
cancel["RevQty"] = -cancel["Quantity"]
cancel = cancel[cancel["RevQty"] > 0].sort_values("InvoiceDate")

# 2. Build date-sorted `pool` keyed by (CustomerID, StockCode, Quantity) using zip
clean_sorted = clean_df.sort_values("InvoiceDate")
pool = defaultdict(list)
for cid, sc, qty, dt, idx in zip(
    clean_sorted["CustomerID"],
    clean_sorted["StockCode"],
    clean_sorted["Quantity"],
    clean_sorted["InvoiceDate"],
    clean_sorted.index,
):
    pool[(cid, sc, qty)].append((dt, idx))

# 3. Match each cancellation to the LATEST sale with InvoiceDate <= cancellation date (1-to-1)
matched_indices = []
matched_records = []

for c_inv, cid, sc, rev_qty, c_dt, c_qty in zip(
    cancel["InvoiceNo"],
    cancel["CustomerID"],
    cancel["StockCode"],
    cancel["RevQty"],
    cancel["InvoiceDate"],
    cancel["Quantity"],
):
    key = (cid, sc, rev_qty)
    candidates = pool.get(key)
    if not candidates:
        continue
    # Find rightmost sale with sale_date <= c_dt
    # Compare against (c_dt, float('inf')) using dates list or manual bisect
    pos = bisect_right([d for d, _ in candidates], c_dt) - 1
    if pos >= 0:
        sale_dt, sale_idx = candidates.pop(pos)
        matched_indices.append(sale_idx)
        matched_records.append({
            "sale_idx": sale_idx,
            "Cancel_InvoiceNo": c_inv,
            "Cancel_Date": c_dt,
            "Cancel_Qty": int(c_qty),
        })

matched_meta = pd.DataFrame(matched_records).set_index("sale_idx")
matched_sales = clean_df.loc[matched_indices].join(matched_meta)

# 4. Side-by-side evidence for Top 10 matched sales by TotalPrice
top10_matched = matched_sales.nlargest(10, "TotalPrice")[
    [
        "InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice", "TotalPrice",
        "Cancel_InvoiceNo", "Cancel_Date", "Cancel_Qty", "Description",
    ]
].rename(columns={
    "InvoiceNo": "Sale_InvoiceNo",
    "InvoiceDate": "Sale_Date",
    "Quantity": "Sale_Qty",
    "UnitPrice": "Sale_UnitPrice",
    "TotalPrice": "Sale_TotalPrice",
})

print("=== Top 10 Fully Reversed Sales Matched to Cancellations ===")
print(top10_matched.to_string(index=False))
display(top10_matched)

matched_invoices = set(matched_sales["InvoiceNo"])
print("\\n=== Confirmation of Major Outlier Invoices ===")
print(f"Invoice 581483 (Qty 80,995) matched? : {'581483' in matched_invoices}")
print(f"Invoice 541431 (Qty 74,215) matched? : {'541431' in matched_invoices}")

# 5. Summary metrics for matched sales
n_matched = len(matched_sales)
rev_matched = matched_sales["TotalPrice"].sum()
n_above_1000 = int((matched_sales["Quantity"] > 1000).sum())
print(f"\\nMatched Reversed Sales Count : {n_matched:,}")
print(f"Matched Reversed Revenue     : £{rev_matched:,.2f}")
print(f"Matched Sales with Qty > 1000: {n_above_1000:,}")

# 6. Drop matched rows from clean_df, log Step 8, and re-print audit table
n_before = len(clean_df)
clean_df = clean_df.drop(index=matched_indices).copy()
log_step("8. Remove fully reversed sales", n_before, len(clean_df))

cleaning_log_df = pd.DataFrame(cleaning_log)
print("\\n=== Updated Step-by-Step Cleaning Audit Log ===")
print(cleaning_log_df.to_string(index=False))
display(cleaning_log_df)
""")

# 2.4 Extreme Outlier Inspection
md("""
### 2.4 Extreme Outlier Inspection in `Quantity` and `UnitPrice`

Now that fully reversed sales (including the 80,995-unit and 74,215-unit cancelled orders) have been removed, we inspect the remaining top 10 values of `Quantity` and `UnitPrice` alongside linear and log-scale boxplots saved to `outputs/figures/phase2_outlier_boxplots.png`.
""")

code("""
print("=== Top 10 Transactions by Quantity (Post-Reversal Removal) ===")
display(
    clean_df.nlargest(10, "Quantity")[
        ["InvoiceNo", "StockCode", "Description", "Quantity", "UnitPrice", "TotalPrice", "CustomerID", "Country"]
    ]
)

print("\\n=== Top 10 Transactions by UnitPrice (Post-Reversal Removal) ===")
display(
    clean_df.nlargest(10, "UnitPrice")[
        ["InvoiceNo", "StockCode", "Description", "Quantity", "UnitPrice", "TotalPrice", "CustomerID", "Country"]
    ]
)

# Quantile summary
quantiles = clean_df[["Quantity", "UnitPrice", "TotalPrice"]].quantile([0.50, 0.90, 0.95, 0.99, 0.999, 1.0])
print("\\n=== Upper Quantile Distribution ===")
display(quantiles)

# Boxplots (Linear & Log10 Scale) for Quantity and UnitPrice
fig, axes = plt.subplots(2, 2, figsize=(14, 9))

sns.boxplot(x=clean_df["Quantity"], ax=axes[0, 0], color="#4C72B0")
axes[0, 0].set_title("Quantity Distribution (Linear Scale)")
axes[0, 0].set_xlabel("Quantity")

sns.boxplot(x=np.log10(clean_df["Quantity"]), ax=axes[0, 1], color="#55A868")
axes[0, 1].set_title("Quantity Distribution (Log10 Scale)")
axes[0, 1].set_xlabel("log10(Quantity)")

sns.boxplot(x=clean_df["UnitPrice"], ax=axes[1, 0], color="#C44E52")
axes[1, 0].set_title("UnitPrice Distribution (Linear Scale)")
axes[1, 0].set_xlabel("UnitPrice (£)")

sns.boxplot(x=np.log10(clean_df["UnitPrice"]), ax=axes[1, 1], color="#8172B3")
axes[1, 1].set_title("UnitPrice Distribution (Log10 Scale)")
axes[1, 1].set_xlabel("log10(UnitPrice)")

plt.suptitle("Phase 2: Outlier Inspection for Quantity & UnitPrice (Post-Reversal Removal)", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()

outlier_fig_path = FIGURES_DIR / "phase2_outlier_boxplots.png"
plt.savefig(outlier_fig_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved figure to: {outlier_fig_path}")
""")

# Evidence-based Outlier Decision Rationale
md("""
#### Evidence-Based Outlier Decision Rationale

Cross-referencing `clean_df` against `raw_df` cancellations in Step 8 proved that **2,819 positive sale rows** worth **£428,129.49** (including **9 orders with `Quantity > 1,000`**) were fully reversed by subsequent cancellation invoices. In particular, the two largest `Quantity` spikes—invoice `581483` (`80,995` units, £168,469.60) and invoice `541431` (`74,215` units, £77,183.60)—as well as the £38,970.00 bulk wicker basket order (`556444`, 60 × £649.50) were all matched to exact cancellations and removed.

Inspecting the remaining post-reversal top 10 values confirms that the residual upper tail reflects legitimate, uncancelled B2B wholesale and high-ticket retail activity:
- **High-`UnitPrice` items (£195.00–£649.50):** Uncancelled single-unit purchases of high-ticket items (`PICNIC BASKET WICKER 60 PIECES` at £649.50, `VINTAGE RED/BLUE KITCHEN CABINET` at £295.00, and `LOVE SEAT ANTIQUE WHITE METAL` at £195.00).
- **High-`Quantity` orders (2,592–4,800 units):** Uncancelled wholesale pack orders of low-unit-price goods (£0.06–£2.10 each, such as gliders, popcorn holders, rosettes, balms, and cake cases), with maximum line-item revenue now £7,144.72 instead of £168,469.60.
- **Decision:** Retain all remaining uncancelled transactions in `data/clean_retail.csv` rather than applying arbitrary hard cutoffs, and apply `np.log1p` + `StandardScaler` in Phase 4 so right-skewed `Frequency` and `Monetary` distributions do not distort K-Means centroids.
""")

# 2.5 Save Clean Dataset & Phase 2 Checkpoint Verification
md("""
### 2.5 Save Cleaned Dataset & Phase 2 Checkpoint Verification

We persist the cleaned, feature-engineered dataset to `data/clean_retail.csv` and run automated assertions verifying the Phase 2 checkpoint criteria: final shape, zero nulls across all key columns, strictly positive `Quantity` and `UnitPrice`, zero cancelled invoices, and zero non-product `StockCode`s.
""")

code("""
clean_path = DATA_DIR / "clean_retail.csv"
clean_df.to_csv(clean_path, index=False)

# Checkpoint assertions
key_cols = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country", "TotalPrice"]
null_counts = clean_df[key_cols].isna().sum()

assert null_counts.sum() == 0, f"Found nulls in key columns: {null_counts[null_counts > 0].to_dict()}"
assert (clean_df["Quantity"] > 0).all(), "Found non-positive Quantity!"
assert (clean_df["UnitPrice"] > 0).all(), "Found non-positive UnitPrice!"
assert (~clean_df["InvoiceNo"].str.upper().str.startswith("C")).all(), "Found cancelled invoices!"
assert clean_df["StockCode"].str.match(r"^\\d{5}[A-Z]*$").all(), "Found non-product StockCodes!"
assert (~clean_df["StockCode"].isin(EXTRA_NON_PRODUCT_CODES)).all(), "Found fee StockCodes (23444/23574)!"
assert "581483" not in set(clean_df["InvoiceNo"]), "Reversed invoice 581483 still present!"
assert "541431" not in set(clean_df["InvoiceNo"]), "Reversed invoice 541431 still present!"

print("=== PHASE 2 CHECKPOINT PASSED ===")
print(f"Saved File        : {clean_path}")
print(f"Final Shape       : {clean_df.shape[0]:,} rows x {clean_df.shape[1]} columns")
print(f"Total Rows Removed: {len(raw_df) - len(clean_df):,} ({(len(raw_df) - len(clean_df)) / len(raw_df) * 100:.2f}% of raw data)")
print(f"Unique Customers  : {clean_df['CustomerID'].nunique():,}")
print(f"Unique Products   : {clean_df['StockCode'].nunique():,} StockCodes / {clean_df['Description'].nunique():,} Descriptions")
print(f"Unique Invoices   : {clean_df['InvoiceNo'].nunique():,}")
print(f"Nulls in Key Cols : {int(null_counts.sum())}")
print(f"Min Quantity      : {clean_df['Quantity'].min()} | Max Quantity  : {clean_df['Quantity'].max():,}")
print(f"Min UnitPrice     : £{clean_df['UnitPrice'].min():.2f} | Max UnitPrice : £{clean_df['UnitPrice'].max():,.2f}")
print(f"Total Revenue     : £{clean_df['TotalPrice'].sum():,.2f}")
""")

# 2.6 Phase 2 Key Findings
md("""
### 2.6 Phase 2 Key Findings

1. **Overall Data Reduction:** Sequential cleaning across 8 steps reduced the dataset from **541,909** raw rows to **388,238** clean, customer-attributed, non-reversed merchandise line items (**153,671 rows removed, 28.36%**), spanning **4,323 unique customers**, **18,274 invoices**, **3,643 unique StockCodes** (**3,841 standardized descriptions**), and **£8,307,793.15** in verified net merchandise revenue.
2. **Primary Removal Drivers:** Missing `CustomerID` drove the largest reduction (**135,080 rows**, 24.93%), followed by cancelled `'C'` invoices (**8,905 rows**), exact duplicates (**5,192 rows**), fully reversed original sales (**2,819 rows**, Step 8), non-product `StockCode`s (**1,635 rows**, Step 7), and remaining non-positive `Quantity`/`UnitPrice` rows (**40 rows**).
3. **Reversal-Matching Impact (Step 8):** Matching customer cancellations 1-to-1 against the latest prior sale removed **2,819 reversed sale rows** totaling **£428,129.49** in phantom revenue—including **9 orders with `Quantity > 1,000`** and both notorious spikes (`581483` for 80,995 units and `541431` for 74,215 units), bringing `Max Quantity` down from **80,995** to **4,800**.
4. **Non-Product `StockCode` Cleanup (Step 7):** Removing 6 non-standard operational/fee codes (`POST`, `M`, `C2`, `DOT`, `BANK CHARGES`, `PADS`) plus 2 five-digit shipping/packing fee codes (`23444` `NEXT DAY CARRIAGE`, `23574` `PACKING CHARGE`) eliminated **1,635 rows** of non-merchandise charges that would otherwise pollute product recommendations.
5. **Checkpoint Verified:** `data/clean_retail.csv` has **0 nulls** in all key columns, `Quantity` ∈ `[1, 4,800]`, `UnitPrice` ∈ `[£0.04, £649.50]`, zero cancelled invoices, zero non-product `StockCode`s, and zero matched reversed orders.
""")

nb.cells.extend(new_cells)
nbf.write(nb, nb_path)
print(f"Appended {len(new_cells)} Phase 2 cells. Total cells: {len(nb.cells)}")
