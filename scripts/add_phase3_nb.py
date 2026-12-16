import nbformat as nbf
from pathlib import Path

nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "shopper_spectrum.ipynb"
nb = nbf.read(nb_path, as_version=4)

# Ensure idempotency: if Phase 3 was already added, strip from Phase 3 header onward
phase3_idx = None
for i, cell in enumerate(nb.cells):
    if cell.cell_type == "markdown" and "## Phase 3:" in cell.source:
        phase3_idx = i
        break
if phase3_idx is not None:
    nb.cells = nb.cells[:phase3_idx]

new_cells = []

def md(text: str):
    new_cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text: str):
    new_cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
---

## Phase 3: Exploratory Data Analysis (EDA)

All EDA charts below operate on the cleaned, non-reversed transaction dataset (`data/clean_retail.csv`, **388,238 rows**) without modifying it. Every figure is displayed inline and saved to `outputs/figures/` with an `eda_` prefix.
""")

# 3.1 Country Transaction Volume
md("""
### 3.1 Transaction Volume by Country

To understand geographic concentration, we rank the top 10 countries by unique invoice count (`InvoiceNo`). Because the United Kingdom dominates order volume, we plot a side-by-side view excluding the UK so international markets are clearly visible.
""")

code("""
country_invoices = (
    clean_df.groupby("Country")["InvoiceNo"]
    .nunique()
    .sort_values(ascending=False)
)
total_invoices = clean_df["InvoiceNo"].nunique()
uk_invoices = int(country_invoices.loc["United Kingdom"])
uk_share = uk_invoices / total_invoices * 100

top10_all = country_invoices.head(10)
top10_intl = country_invoices.drop("United Kingdom").head(10)

print(f"Total Unique Invoices : {total_invoices:,} across {clean_df['Country'].nunique()} countries")
print(f"Top Country (UK)      : {uk_invoices:,} invoices ({uk_share:.2f}% share)")
print("Top 5 International Markets (Excl. UK):")
for country, cnt in top10_intl.head(5).items():
    print(f"  - {country}: {cnt:,} invoices ({cnt / total_invoices * 100:.2f}%)")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Left: Top 10 including UK
sns.barplot(
    x=top10_all.values,
    y=top10_all.index,
    ax=axes[0],
    palette="viridis",
    hue=top10_all.index,
    legend=False,
)
axes[0].set_title("Top 10 Countries by Number of Invoices (All Markets)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Unique Invoices")
axes[0].set_ylabel("Country")
for i, v in enumerate(top10_all.values):
    axes[0].text(v + 200, i, f"{v:,} ({v / total_invoices * 100:.1f}%)", va="center", fontsize=9)
axes[0].set_xlim(0, top10_all.max() * 1.22)

# Right: Top 10 excluding UK
sns.barplot(
    x=top10_intl.values,
    y=top10_intl.index,
    ax=axes[1],
    palette="mako",
    hue=top10_intl.index,
    legend=False,
)
axes[1].set_title("Top 10 International Markets (Excluding UK)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Unique Invoices")
axes[1].set_ylabel("")
for i, v in enumerate(top10_intl.values):
    axes[1].text(v + 8, i, f"{v:,}", va="center", fontsize=9)
axes[1].set_xlim(0, top10_intl.max() * 1.15)

plt.suptitle("Transaction Volume by Country", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()

fig_path = FIGURES_DIR / "eda_country_transactions.png"
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {fig_path}")
""")

md("""
**Insight:** The **United Kingdom accounts for 90.11% of all invoices** (16,467 of 18,274), making this overwhelmingly a domestic UK retail/wholesale business. Outside the UK, demand is led by nearby European markets—**Germany (443 invoices, 2.42%)**, **France (377, 2.06%)**, and **EIRE (253, 1.38%)**—which together represent over half of all international orders.
""")

# 3.2 Top 10 Best-Selling Products
md("""
### 3.2 Top 10 Best-Selling Products (by Quantity & by Revenue)

Comparing top products by **unit volume (`Quantity`)** versus **total revenue (`TotalPrice`)** distinguishes high-volume low-cost items from higher-priced revenue drivers.
""")

code("""
top10_qty = (
    clean_df.groupby("Description")["Quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)
top10_rev = (
    clean_df.groupby("Description")["TotalPrice"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print(f"#1 by Quantity : {top10_qty.index[0]} ({int(top10_qty.iloc[0]):,} units)")
print(f"#1 by Revenue  : {top10_rev.index[0]} (£{top10_rev.iloc[0]:,.2f})")
overlap = sorted(set(top10_qty.index) & set(top10_rev.index))
print(f"Products in BOTH Top 10 lists ({len(overlap)}): {overlap}")

fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))

sns.barplot(
    x=top10_qty.values,
    y=top10_qty.index,
    ax=axes[0],
    palette="crest",
    hue=top10_qty.index,
    legend=False,
)
axes[0].set_title("Top 10 Products by Units Sold", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Total Quantity Sold")
axes[0].set_ylabel("Product Description")
for i, v in enumerate(top10_qty.values):
    axes[0].text(v + 600, i, f"{int(v):,}", va="center", fontsize=8.5)
axes[0].set_xlim(0, top10_qty.max() * 1.18)

sns.barplot(
    x=top10_rev.values,
    y=top10_rev.index,
    ax=axes[1],
    palette="flare",
    hue=top10_rev.index,
    legend=False,
)
axes[1].set_title("Top 10 Products by Total Revenue (£)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Total Revenue (£)")
axes[1].set_ylabel("")
for i, v in enumerate(top10_rev.values):
    axes[1].text(v + 1800, i, f"£{v:,.0f}", va="center", fontsize=8.5)
axes[1].set_xlim(0, top10_rev.max() * 1.20)

plt.suptitle("Top 10 Best-Selling Products: Volume vs. Revenue", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()

fig_path = FIGURES_DIR / "eda_top_products.png"
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {fig_path}")
""")

md("""
**Insight:** `WORLD WAR 2 GLIDERS ASSTD DESIGNS` leads unit volume (**54,079 units**), while `REGENCY CAKESTAND 3 TIER` is the clear #1 revenue generator (**£138,324.85**)—reflecting higher unit pricing. Four products (`ASSORTED COLOUR BIRD ORNAMENT`, `JUMBO BAG RED RETROSPOT`, `RABBIT NIGHT LIGHT`, and `WHITE HANGING HEART T-LIGHT HOLDER`) rank in the **top 10 on both** volume and revenue.
""")

# 3.3a Monthly Purchase Trends (with Partial Month Flag for Dec 2023)
md("""
### 3.3a Purchase Trends Over Time: Monthly Revenue & Invoice Volume

We aggregate revenue and unique invoices by `Year-Month` to identify seasonality and holiday ramp-ups. Because the dataset ends on `2023-12-09`, **December 2023 contains only 8 active trading days** and is explicitly flagged as a partial month so it is not misinterpreted as a revenue drop.
""")

code("""
monthly_df = (
    clean_df.assign(YearMonth=clean_df["InvoiceDate"].dt.to_period("M").astype(str))
    .groupby("YearMonth", as_index=False)
    .agg(
        Revenue=("TotalPrice", "sum"),
        Invoices=("InvoiceNo", "nunique"),
        ActiveDays=("InvoiceDate", lambda s: s.dt.date.nunique()),
    )
    .sort_values("YearMonth")
)
monthly_df["RevPerDay"] = monthly_df["Revenue"] / monthly_df["ActiveDays"]

full_months = monthly_df[monthly_df["YearMonth"] != "2023-12"]
peak_rev_row = full_months.loc[full_months["Revenue"].idxmax()]
dec23_row = monthly_df.loc[monthly_df["YearMonth"] == "2023-12"].iloc[0]

print(f"Peak Full Month : {peak_rev_row['YearMonth']} — £{peak_rev_row['Revenue']:,.2f} across {int(peak_rev_row['Invoices']):,} invoices (£{peak_rev_row['RevPerDay']:,.2f}/day)")
print(f"Partial Month   : 2023-12 (Dec 1–9, {int(dec23_row['ActiveDays'])} active days) — £{dec23_row['Revenue']:,.2f} across {int(dec23_row['Invoices']):,} invoices (£{dec23_row['RevPerDay']:,.2f}/day)")

fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
x_pos = np.arange(len(monthly_df))
full_mask = monthly_df["YearMonth"] != "2023-12"

# Top panel: Monthly Revenue
axes[0].plot(x_pos[full_mask], monthly_df.loc[full_mask, "Revenue"], marker="o", linewidth=2.5, color="#1f77b4", label="Full Months")
axes[0].plot(x_pos[-2:], monthly_df["Revenue"].iloc[-2:], linestyle="--", marker="D", markersize=8, color="#d62728", label="Partial Month (Dec 1–9, 2023)")
axes[0].axvspan(x_pos[-1] - 0.4, x_pos[-1] + 0.4, color="#d62728", alpha=0.10)
axes[0].annotate(
    "Partial Month\\n(Dec 1–9 only)",
    xy=(x_pos[-1], dec23_row["Revenue"]),
    xytext=(x_pos[-1] - 2.1, dec23_row["Revenue"] + 220000),
    arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.5),
    fontsize=9.5,
    fontweight="bold",
    color="#d62728",
)
axes[0].set_title("Monthly Merchandise Revenue (£)", fontsize=12, fontweight="bold")
axes[0].set_ylabel("Revenue (£)")
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"£{x/1e6:.2f}M" if x >= 1e6 else f"£{x/1e3:.0f}K"))
axes[0].legend(loc="upper left")

# Bottom panel: Monthly Invoices
bar_colors = ["#2ca02c" if m else "#d62728" for m in full_mask]
bars = axes[1].bar(x_pos, monthly_df["Invoices"], color=bar_colors, alpha=0.85)
axes[1].axvspan(x_pos[-1] - 0.4, x_pos[-1] + 0.4, color="#d62728", alpha=0.10)
for idx, val in enumerate(monthly_df["Invoices"]):
    label = f"{int(val):,}*" if idx == len(monthly_df) - 1 else f"{int(val):,}"
    axes[1].text(idx, val + 45, label, ha="center", va="bottom", fontsize=8.5)
axes[1].set_title("Monthly Unique Invoices (*2023-12 covers Dec 1–9 only)", fontsize=12, fontweight="bold")
axes[1].set_ylabel("Unique Invoices")
axes[1].set_xlabel("Year-Month")
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(monthly_df["YearMonth"], rotation=45, ha="right")
axes[1].set_ylim(0, monthly_df["Invoices"].max() * 1.15)

plt.suptitle("Monthly Revenue & Order Volume Trends (2022-12 to 2023-12)", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()

fig_path = FIGURES_DIR / "eda_monthly_trends.png"
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {fig_path}")
""")

md("""
**Insight:** Demand exhibits strong Q4 holiday seasonality, surging from a **£439,208.63** trough in February 2023 to a full-month peak in **November 2023** (**£1,123,157.70** across **2,631 invoices**). Although December 2023 shows **£342,713.26** (771 invoices), it covers only **8 active trading days (Dec 1–9)**—its daily pace (**£42,839.16/day**) matches November's peak run rate (**£43,198.37/day**), indicating sustained holiday momentum rather than a decline.
""")

# 3.3b Day-of-Week & Hour-of-Day Patterns
md("""
### 3.3b Temporal Patterns: Day of Week & Hour of Day

Inspecting order volume by day of week and hour of day reveals customer ordering windows and operational schedules (useful for timing email campaigns and promotional pushes).
""")

code("""
dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
dow_df = (
    clean_df.groupby("DayOfWeek")["InvoiceNo"]
    .nunique()
    .reindex(dow_order, fill_value=0)
)
hour_df = (
    clean_df.groupby("Hour")["InvoiceNo"]
    .nunique()
    .sort_index()
)

peak_day = dow_df.idxmax()
peak_hour = int(hour_df.idxmax())
print(f"Peak Day of Week : {peak_day} ({int(dow_df.max()):,} invoices) | Sunday: {int(dow_df.loc['Sunday']):,} invoices")
print(f"Peak Hour of Day : {peak_hour}:00 ({int(hour_df.max()):,} invoices) | Active window: {int(hour_df.index.min())}:00–{int(hour_df.index.max())}:00")

fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))

# Left: Day of Week
sns.barplot(
    x=dow_df.index,
    y=dow_df.values,
    ax=axes[0],
    palette="Blues_d",
    hue=dow_df.index,
    legend=False,
)
axes[0].set_title("Unique Invoices by Day of Week", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Day of Week")
axes[0].set_ylabel("Unique Invoices")
axes[0].tick_params(axis="x", rotation=30)
for i, v in enumerate(dow_df.values):
    axes[0].text(i, v + 60, f"{int(v):,}", ha="center", va="bottom", fontsize=9)
axes[0].set_ylim(0, dow_df.max() * 1.14)

# Right: Hour of Day
sns.barplot(
    x=hour_df.index,
    y=hour_df.values,
    ax=axes[1],
    palette="viridis",
    hue=hour_df.index,
    legend=False,
)
axes[1].set_title("Unique Invoices by Hour of Day", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Hour of Day (24h)")
axes[1].set_ylabel("Unique Invoices")
axes[1].set_ylim(0, hour_df.max() * 1.12)

plt.suptitle("Intra-Week & Intra-Day Purchasing Patterns", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()

fig_path = FIGURES_DIR / "eda_day_hour_patterns.png"
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {fig_path}")
""")

md("""
**Insight:** Ordering activity builds across the workweek to a **Friday peak (3,978 invoices)**, with **no recorded orders on Sunday**. Intraday demand is tightly concentrated during business hours (**10:00–15:00**), peaking at **12:00 (3,104 invoices)**.
""")

# 3.4 Monetary Distributions (Per-Invoice & Per-Customer, Log-X)
md("""
### 3.4 Monetary Distributions: Per-Invoice Total & Per-Customer Total Spend

Because transaction and customer spend span multiple orders of magnitude, we plot both distributions on a **log10 x-axis** with median and mean markers to highlight skewness and the high-value wholesale tail.
""")

code("""
invoice_totals = clean_df.groupby("InvoiceNo")["TotalPrice"].sum()
customer_spend = clean_df.groupby("CustomerID")["TotalPrice"].sum()

print(f"Per-Invoice Total  -> Median: £{invoice_totals.median():,.2f} | Mean: £{invoice_totals.mean():,.2f} | P90: £{invoice_totals.quantile(0.90):,.2f} | Max: £{invoice_totals.max():,.2f}")
print(f"Per-Customer Spend -> Median: £{customer_spend.median():,.2f} | Mean: £{customer_spend.mean():,.2f} | P90: £{customer_spend.quantile(0.90):,.2f} | Max: £{customer_spend.max():,.2f}")

fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))

# Left: Per-Invoice Total (log-x)
sns.histplot(invoice_totals, bins=50, log_scale=True, kde=True, color="#4C72B0", ax=axes[0])
axes[0].axvline(invoice_totals.median(), color="#d62728", linestyle="--", linewidth=2, label=f"Median: £{invoice_totals.median():,.2f}")
axes[0].axvline(invoice_totals.mean(), color="#2ca02c", linestyle=":", linewidth=2, label=f"Mean: £{invoice_totals.mean():,.2f}")
axes[0].set_title("Per-Invoice Monetary Distribution (Log-X Scale)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Invoice Total (£, log scale)")
axes[0].set_ylabel("Number of Invoices")
axes[0].legend()

# Right: Per-Customer Total Spend (log-x)
sns.histplot(customer_spend, bins=50, log_scale=True, kde=True, color="#8172B3", ax=axes[1])
axes[1].axvline(customer_spend.median(), color="#d62728", linestyle="--", linewidth=2, label=f"Median: £{customer_spend.median():,.2f}")
axes[1].axvline(customer_spend.mean(), color="#2ca02c", linestyle=":", linewidth=2, label=f"Mean: £{customer_spend.mean():,.2f}")
axes[1].set_title("Per-Customer Total Spend Distribution (Log-X Scale)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Customer Total Spend (£, log scale)")
axes[1].set_ylabel("Number of Customers")
axes[1].legend()

plt.suptitle("Monetary Value Distributions: Order-Level vs. Customer-Level", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()

fig_path = FIGURES_DIR / "eda_monetary_distributions.png"
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {fig_path}")
""")

md("""
**Insight:** Both spend distributions are approximately log-normal with heavy right tails: the median invoice is **£300.63** (mean **£454.62**), while median customer spend is **£656.25**—nearly **3× lower than the mean (£1,921.77)**—confirming that a small cohort of high-spend accounts (up to **£278,742.02**) drives a disproportionate share of revenue and validating the need for log-transformation before K-Means clustering.
""")

# 3.5 Basket Size Distribution (Items per Invoice)
md("""
### 3.5 Basket Size Distribution (Items per Invoice)

We evaluate basket size from two complementary angles: **unique products (SKUs) per invoice** (breadth of basket) and **total units per invoice** (order depth), both plotted on log-x histograms with median and 90th-percentile benchmarks.
""")

code("""
basket_skus = clean_df.groupby("InvoiceNo")["StockCode"].nunique()
basket_units = clean_df.groupby("InvoiceNo")["Quantity"].sum()

print(f"Unique SKUs per Invoice  -> Median: {basket_skus.median():.0f} | Mean: {basket_skus.mean():.1f} | P90: {basket_skus.quantile(0.90):.0f} | Max: {basket_skus.max():,}")
print(f"Total Units per Invoice  -> Median: {basket_units.median():.0f} | Mean: {basket_units.mean():.1f} | P90: {basket_units.quantile(0.90):.0f} | Max: {basket_units.max():,}")

fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))

sns.histplot(basket_skus, bins=40, log_scale=True, kde=True, color="#55A868", ax=axes[0])
axes[0].axvline(basket_skus.median(), color="#d62728", linestyle="--", linewidth=2, label=f"Median: {basket_skus.median():.0f} SKUs")
axes[0].axvline(basket_skus.quantile(0.90), color="#ff7f0e", linestyle=":", linewidth=2, label=f"P90: {basket_skus.quantile(0.90):.0f} SKUs")
axes[0].set_title("Basket Breadth: Unique SKUs per Invoice (Log-X)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Unique Products per Invoice (log scale)")
axes[0].set_ylabel("Number of Invoices")
axes[0].legend()

sns.histplot(basket_units, bins=45, log_scale=True, kde=True, color="#C44E52", ax=axes[1])
axes[1].axvline(basket_units.median(), color="#1f77b4", linestyle="--", linewidth=2, label=f"Median: {basket_units.median():.0f} units")
axes[1].axvline(basket_units.quantile(0.90), color="#ff7f0e", linestyle=":", linewidth=2, label=f"P90: {basket_units.quantile(0.90):.0f} units")
axes[1].set_title("Basket Depth: Total Units per Invoice (Log-X)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Total Units per Invoice (log scale)")
axes[1].set_ylabel("Number of Invoices")
axes[1].legend()

plt.suptitle(f"Basket Size Distribution Across {len(basket_skus):,} Invoices", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()

fig_path = FIGURES_DIR / "eda_basket_size.png"
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {fig_path}")
""")

md("""
**Insight:** A typical basket contains a median of **15 unique SKUs** (mean **21.0**, 90th percentile **46**) and **155 total units** (mean **269.0**, 90th percentile **510**). This high multi-item co-occurrence per invoice provides dense cross-product signals ideal for item-based collaborative filtering.
""")

# 3.6 Purchases per Customer Distribution
md("""
### 3.6 Customer Purchase Frequency Distribution

Examining the number of unique invoices per customer reveals the split between one-time buyers and repeat customers, informing our RFM segmentation expectations.
""")

code("""
cust_purchases = clean_df.groupby("CustomerID")["InvoiceNo"].nunique()
one_time_count = int((cust_purchases == 1).sum())
one_time_pct = (cust_purchases == 1).mean() * 100
repeat_pct = 100.0 - one_time_pct

print(f"Purchases per Customer -> Median: {cust_purchases.median():.0f} | Mean: {cust_purchases.mean():.2f} | P90: {cust_purchases.quantile(0.90):.0f} | Max: {cust_purchases.max()}")
print(f"One-Time Buyers (1 inv): {one_time_count:,} / {len(cust_purchases):,} ({one_time_pct:.2f}%) | Repeat Buyers (2+ inv): {repeat_pct:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))

# Left: Capped histogram (1 to 20 invoices) for clear readability
capped_freq = cust_purchases.clip(upper=20)
sns.histplot(capped_freq, bins=range(1, 22), discrete=True, color="#4C72B0", ax=axes[0])
axes[0].axvline(cust_purchases.median(), color="#d62728", linestyle="--", linewidth=2, label=f"Median: {cust_purchases.median():.0f}")
axes[0].axvline(cust_purchases.mean(), color="#2ca02c", linestyle=":", linewidth=2, label=f"Mean: {cust_purchases.mean():.2f}")
axes[0].set_title("Purchases per Customer (Capped at 20+ Invoices)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Number of Unique Invoices (20 = 20+)")
axes[0].set_ylabel("Number of Customers")
axes[0].set_xticks(range(1, 21))
axes[0].legend()

# Right: Customer frequency buckets
freq_buckets = pd.cut(
    cust_purchases,
    bins=[0, 1, 3, 10, cust_purchases.max()],
    labels=["1 (One-Time)", "2–3 (Occasional)", "4–10 (Regular)", "11+ (Power/VIP)"],
)
bucket_counts = freq_buckets.value_counts().sort_index()
sns.barplot(
    x=bucket_counts.index,
    y=bucket_counts.values,
    ax=axes[1],
    palette="rocket",
    hue=bucket_counts.index,
    legend=False,
)
axes[1].set_title("Customer Breakdown by Purchase Frequency Tier", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Purchase Frequency Tier")
axes[1].set_ylabel("Number of Customers")
for i, v in enumerate(bucket_counts.values):
    axes[1].text(i, v + 35, f"{v:,}\\n({v / len(cust_purchases) * 100:.1f}%)", ha="center", va="bottom", fontsize=9)
axes[1].set_ylim(0, bucket_counts.max() * 1.18)

plt.suptitle(f"Customer Purchase Frequency Across {len(cust_purchases):,} Customers", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()

fig_path = FIGURES_DIR / "eda_customer_frequency.png"
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {fig_path}")
""")

md("""
**Insight:** Customers place a median of **2 invoices** (mean **4.23**, max **203**). While **34.72% (1,501 customers)** are one-time buyers—prime candidates for retention or reactivation campaigns—**65.28%** return for repeat orders, with a loyal power-buyer tier placing 11+ invoices over the year.
""")

# 3.7 Phase 3 Checkpoint & Key Findings
md("""
### 3.7 Phase 3 Checkpoint & Key Findings

We verify that every Phase 3 EDA figure exists in `outputs/figures/` with the `eda_` prefix and summarize the core business takeaways that inform Phase 4 (RFM Clustering) and Phase 5 (Product Recommendations).
""")

code("""
eda_figures = sorted(FIGURES_DIR.glob("eda_*.png"))
assert len(eda_figures) == 7, f"Expected 7 eda_ figures, found {len(eda_figures)}"
print("=== PHASE 3 CHECKPOINT: SAVED EDA FIGURES ===")
for p in eda_figures:
    print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")
""")

md("""
#### Phase 3 Key Findings
1. **UK Concentration & European Core:** The UK drives **90.11%** of invoice volume (16,467 of 18,274), while Germany (443), France (377), and EIRE (253) anchor international sales.
2. **Volume vs. Revenue Leaders:** Low-unit-price items lead unit volume (`WORLD WAR 2 GLIDERS ASSTD DESIGNS`, 54,079 units), while higher-ticket giftware drives revenue (`REGENCY CAKESTAND 3 TIER`, £138,324.85).
3. **Strong Q4 Seasonality & Business-Hour Purchasing:** Revenue peaks in **November 2023 (£1,123,157.70, 2,631 invoices)** with **December 2023 (Dec 1–9)** maintaining the same daily pace (£42.8K/day). Ordering peaks on **Friday (3,978 invoices)** at **12:00 (3,104 invoices)** with no recorded orders on Sunday.
4. **Heavy Right-Skew in Spend & Frequency:** Median customer spend (**£656.25**) is nearly 3× below the mean (**£1,921.77**), and **34.72%** of customers purchase only once while **65.28%** are repeat buyers—directly motivating log-transformed RFM clustering in Phase 4.
5. **Dense Multi-Item Baskets:** With a median of **15 unique SKUs** and **155 units** per invoice, transactions contain rich item co-purchase structure well suited for Phase 5 item-based collaborative filtering.
""")

nb.cells.extend(new_cells)
nbf.write(nb, nb_path)
print(f"Appended {len(new_cells)} Phase 3 cells. Total cells: {len(nb.cells)}")
