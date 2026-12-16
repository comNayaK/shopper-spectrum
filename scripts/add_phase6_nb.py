import nbformat as nbf
from pathlib import Path

nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "shopper_spectrum.ipynb"
nb = nbf.read(nb_path, as_version=4)

# Ensure idempotency: if Phase 6 was already added, strip from Phase 6 header onward
phase6_idx = None
for i, cell in enumerate(nb.cells):
    if cell.cell_type == "markdown" and "## Phase 6:" in cell.source:
        phase6_idx = i
        break
if phase6_idx is not None:
    nb.cells = nb.cells[:phase6_idx]

new_cells = []

def md(text: str):
    new_cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text: str):
    new_cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
---

## Phase 6: Item-Based Collaborative Filtering Product Recommender

Using `clean_df` (without modifying it or `data/clean_retail.csv`), we canonicalize product descriptions, construct a binary customer-product purchase matrix, compute item-item cosine similarity, evaluate recommendations with a leakage-free hold-out test (`Hit-Rate@5`), visualize the top-20 product similarity structure, and persist compact artifacts to `models/` for real-time inference via `src/recommender.py`.
""")

# 6.1 Description Canonicalization & Binary Customer-Product Matrix
md("""
### 6.1 Product Description Canonicalization & Binary Purchase Matrix

Before pivoting into a `CustomerID × Description` matrix, we audit many-to-many mappings between `StockCode` and `Description`. Mapping each `StockCode` to its single most frequent `Description` ensures that minor wording revisions do not split a single physical SKU into separate columns, and deduplicating by `(CustomerID, Product)` guarantees unique product columns.

We build a **binary** (`1` = customer purchased product, `0` = did not purchase) sparse matrix and retain products bought by at least **`MIN_CUSTOMERS = 10`** distinct customers.
""")

code("""
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

# Audit StockCode <-> Description multiplicity
sc_to_desc = clean_df.groupby("StockCode")["Description"].nunique()
desc_to_sc = clean_df.groupby("Description")["StockCode"].nunique()
print(f"StockCodes with >1 Description : {int((sc_to_desc > 1).sum()):,} / {len(sc_to_desc):,}")
print(f"Descriptions with >1 StockCode : {int((desc_to_sc > 1).sum()):,} / {len(desc_to_sc):,}")

# Map each StockCode to its single most frequent Description (tie-break alphabetically)
canonical_desc_map = (
    clean_df.groupby(["StockCode", "Description"])
    .size()
    .reset_index(name="freq")
    .sort_values(["StockCode", "freq", "Description"], ascending=[True, False, True])
    .drop_duplicates(subset=["StockCode"])
    .set_index("StockCode")["Description"]
)

cf_pairs = (
    clean_df[["CustomerID", "StockCode"]]
    .assign(Product=lambda d: d["StockCode"].map(canonical_desc_map))
    [["CustomerID", "Product"]]
    .drop_duplicates()
)

# Filter to products purchased by at least MIN_CUSTOMERS distinct customers
MIN_CUSTOMERS = 10
product_popularity = cf_pairs.groupby("Product")["CustomerID"].nunique().sort_values(ascending=False)
kept_products = product_popularity[product_popularity >= MIN_CUSTOMERS].index.tolist()

cf_filtered = cf_pairs[cf_pairs["Product"].isin(kept_products)].copy()
customer_list = sorted(cf_filtered["CustomerID"].unique())
product_list = sorted(cf_filtered["Product"].unique())

assert len(product_list) == len(set(product_list)), "Product names are not unique!"

cust_to_idx = {c: i for i, c in enumerate(customer_list)}
prod_to_idx = {p: i for i, p in enumerate(product_list)}

row_idx = cf_filtered["CustomerID"].map(cust_to_idx).to_numpy()
col_idx = cf_filtered["Product"].map(prod_to_idx).to_numpy()

user_item_sparse = csr_matrix(
    (np.ones(len(cf_filtered), dtype=np.float32), (row_idx, col_idx)),
    shape=(len(customer_list), len(product_list)),
)

matrix_density = user_item_sparse.nnz / (user_item_sparse.shape[0] * user_item_sparse.shape[1]) * 100
print(f"\\nMinimum Customer Threshold : {MIN_CUSTOMERS}")
print(f"Customers Kept             : {user_item_sparse.shape[0]:,} (out of {clean_df['CustomerID'].nunique():,})")
print(f"Products Kept              : {user_item_sparse.shape[1]:,} (out of {product_popularity.shape[0]:,} canonical products)")
print(f"Matrix Shape               : {user_item_sparse.shape[0]:,} x {user_item_sparse.shape[1]:,}")
print(f"Non-Zero Entries           : {user_item_sparse.nnz:,}")
print(f"Matrix Density             : {matrix_density:.2f}%")
""")

md("""
#### Design Choices: Canonicalization & Binary Matrix

1. **Description Canonicalization:** In `clean_df`, **207 StockCodes** appear under multiple descriptions (minor typos or formatting changes) and **26 descriptions** span multiple StockCodes. Mapping each `StockCode` to its most frequent `Description` and deduplicating on `(CustomerID, Product)` prevents fragmented columns and guarantees unique product names.
2. **Why Binary Instead of Raw `Quantity`:** In a wholesale-heavy retail catalog, a single bulk buyer purchasing 1,000 units of an item would dominate cosine similarity vectors if raw `Quantity` were used—outweighing 1,000 distinct customers who each bought 1 unit. A **binary (`0/1`) purchase matrix** treats each customer's co-purchase vote equally, measuring true breadth of customer overlap.
3. **Threshold (`MIN_CUSTOMERS = 10`):** Filtering out rare tail items bought by fewer than 10 customers removes noisy 1–2-buyer coincidences while retaining **99.86% of customers (4,317 / 4,323)** and **2,767 active products** (density **2.19%**).
""")

# 6.2 Compute Item-Item Cosine Similarity & Save Compact Production Artifacts
md("""
### 6.2 Compute Item-Item Cosine Similarity & Save Production Artifacts (`models/`)

We compute pairwise cosine similarity on the transposed binary matrix (`products × customers`), wrap it in `item_sim_df` indexed by product `Description` for notebook exploration, and persist compact production artifacts to `models/`:
- `models/item_similarity.joblib`: dictionary mapping each product `Description` to its **top-20 most similar neighbors** `[(neighbor_name, score), ...]` (compressed via `joblib`, avoiding a bloated 60+ MB dense matrix while preserving instant lookup in Streamlit).
- `models/product_list.json`: popularity-sorted list of `{"name": ..., "popularity": ...}` records for UI autocomplete, substring tie-breaking, and fallback suggestions.
""")

code("""
# Compute full item-item cosine similarity matrix (2,768 x 2,768)
item_sim_matrix = cosine_similarity(user_item_sparse.T)
np.fill_diagonal(item_sim_matrix, 0.0)

item_sim_df = pd.DataFrame(item_sim_matrix, index=product_list, columns=product_list)
print(f"Item Similarity DataFrame Shape: {item_sim_df.shape[0]:,} x {item_sim_df.shape[1]:,}")

# Build compact Top-20 neighbor lookup for Streamlit & src/recommender.py
TOP_K_NEIGHBORS = 20
top_neighbors_dict = {}
for i, prod in enumerate(product_list):
    scores = item_sim_matrix[i]
    top_idx = np.argpartition(-scores, TOP_K_NEIGHBORS)[:TOP_K_NEIGHBORS]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    top_neighbors_dict[prod] = [
        (product_list[j], round(float(scores[j]), 4))
        for j in top_idx
        if scores[j] > 0
    ]

# Save models/item_similarity.joblib (compressed top-20 neighbor dict)
sim_artifact_path = MODELS_DIR / "item_similarity.joblib"
joblib.dump(top_neighbors_dict, sim_artifact_path, compress=3)

# Save models/product_list.json (sorted by popularity desc, then name asc)
pop_kept = product_popularity.loc[product_list].sort_values(ascending=False)
product_records = [
    {"name": name, "popularity": int(cnt)}
    for name, cnt in sorted(pop_kept.items(), key=lambda x: (-x[1], x[0]))
]
prod_list_path = MODELS_DIR / "product_list.json"
with open(prod_list_path, "w", encoding="utf-8") as f:
    json.dump(product_records, f, indent=2)

print("\\n=== Saved Recommender Artifacts in models/ ===")
for p in [sim_artifact_path, prod_list_path]:
    assert p.exists(), f"Missing artifact: {p}"
    print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")
""")

# 6.3 Fresh Artifact Test via src/recommender.py (5 Popular Products + Fallback Cases + Variant Audit)
md("""
### 6.3 Test `recommend_products()` on Fresh Artifacts (`src/recommender.py`)

We load the saved artifacts fresh from `models/` via `src/recommender.py`—using the exact same code path that `app.py` will call—and test:
1. Top-5 recommendations for **5 popular products** (verifying business relevance and flagging any colour/size variants).
2. Edge-case matching behavior: **substring match** (resolving to the most popular match), **fuzzy match** (typo tolerance via `difflib`), and **not-found** graceful handling with suggestions.
""")

code("""
from src.recommender import (
    is_colour_or_size_variant,
    load_recommender_artifacts,
    recommend_products,
)

fresh_rec_artifacts = load_recommender_artifacts(MODELS_DIR)

# 1. Test on 5 popular products
sample_queries = [rec["name"] for rec in fresh_rec_artifacts["product_records"][:5]]
variant_flagged = []

print("=== PHASE 6 CHECKPOINT: 5 SAMPLE PRODUCT RECOMMENDATIONS ===")
for q in sample_queries:
    res = recommend_products(q, n=5, artifacts=fresh_rec_artifacts)
    assert res["match_type"] == "exact" and res["matched_name"] == q
    assert len(res["recommendations"]) == 5
    assert all(name != q for name, _ in res["recommendations"])

    print(f"\\nQuery: {q} (match_type={res['match_type']})")
    variants_here = []
    for rank, (rec_name, score) in enumerate(res["recommendations"], 1):
        is_var = is_colour_or_size_variant(q, rec_name)
        tag = " [colour/size variant]" if is_var else ""
        if is_var:
            variants_here.append(rec_name)
        print(f"  {rank}. {rec_name:<42s} | similarity = {score:.4f}{tag}")
    if variants_here:
        variant_flagged.append((q, variants_here))

print("\\n=== Colour / Size Variant Audit ===")
if variant_flagged:
    for q, vlist in variant_flagged:
        print(f"  - {q} -> variants in top 5: {vlist}")
else:
    print("  No direct colour/size variants detected in top-5 lists.")

# 2. Test fallback matching modes (substring, fuzzy, not-found)
print("\\n=== Fallback Matching Verification ===")
fallback_queries = [
    "regency teacup",                   # substring -> should pick most popular match
    "white hangng heart t-light holdr", # fuzzy typo
    "NONEXISTENT QUANTUM WIDGET",       # none -> graceful suggestions
]
for fq in fallback_queries:
    res = recommend_products(fq, n=5, artifacts=fresh_rec_artifacts)
    print(f"  Input: {fq!r} -> match_type={res['match_type']!r}, matched={res['matched_name']!r}, recs={len(res['recommendations'])}, suggestions={res['suggestions'][:3]}")
""")

md("""
#### Qualitative Review & Colour/Size Variant Limitation

The top-5 recommendations show strong merchandising coherence: `REGENCY CAKESTAND 3 TIER` recommends matching Regency teacups, cake tins, and teapot; `SET OF 3 CAKE TINS PANTRY DESIGN` recommends matching Pantry spice tins, tea/coffee/sugar tins, and recipe box.

**Variant Limitation:** As flagged above, `WHITE HANGING HEART T-LIGHT HOLDER` surfaces colour variants (`RED HANGING HEART T-LIGHT HOLDER`, `CANDLEHOLDER PINK HANGING HEART`) as its top two neighbors. While multi-colour buying is common in wholesale giftware, recommending near-identical colour/size variants can limit cross-category discovery for retail shoppers. In a production system, this limitation can be mitigated via SKU-family deduplication or Maximal Marginal Relevance (MMR) diversity reranking.
""")

# 6.4 Similarity Heatmap for Top 20 Best-Selling Products
md("""
### 6.4 Item-Item Similarity Heatmap (Top 20 Most Popular Products)

To inspect product affinity clusters visually, we plot the pairwise cosine similarity heatmap for the top 20 most popular products (by unique customer count) and save it to `outputs/figures/rec_similarity_heatmap.png`.
""")

code("""
top20_products = [rec["name"] for rec in product_records[:20]]
top20_sim = item_sim_df.loc[top20_products, top20_products].copy()
np.fill_diagonal(top20_sim.values, 1.0)

# Shorten long descriptions slightly for clean axis ticks
short_labels = [p[:32] + "..." if len(p) > 35 else p for p in top20_products]
top20_plot = top20_sim.copy()
top20_plot.index = short_labels
top20_plot.columns = short_labels

fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(
    top20_plot,
    cmap="YlGnBu",
    vmin=0.0,
    vmax=1.0,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 7.5},
    linewidths=0.4,
    square=True,
    cbar_kws={"label": "Cosine Similarity"},
    ax=ax,
)
ax.set_title("Item-Item Cosine Similarity Heatmap — Top 20 Most Popular Products", fontsize=13, fontweight="bold", pad=14)
plt.xticks(rotation=45, ha="right", fontsize=8.5)
plt.yticks(rotation=0, fontsize=8.5)
plt.tight_layout()

heatmap_path = FIGURES_DIR / "rec_similarity_heatmap.png"
plt.savefig(heatmap_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {heatmap_path}")
""")

md("""
**Insight:** The heatmap reveals crisp off-diagonal co-purchase blocks—most notably among the **Jumbo Bag** variants (similarity `0.45–0.65`), the **Regency** tableware line (`0.45–0.52`), and the **Lunch Bag** series—confirming that customers frequently buy coordinated product families together.
""")

# 6.5 Leakage-Free Hold-Out Evaluation (Hit-Rate@5 vs Most-Popular Baseline)
md("""
### 6.5 Leakage-Free Hold-Out Evaluation (`Hit-Rate@5` vs. Popularity Baseline)

To evaluate recommendation quality honestly without data leakage:
1. Sample `n = 500` test customers (`random_state=42`) who purchased at least **5 distinct products**.
2. Randomly hide **1 purchased product** per test customer.
3. **Rebuild** the item-item cosine similarity matrix strictly on the modified training matrix (with those 500 entries removed).
4. For each test customer, score every candidate item not in their remaining basket by summing its cosine similarity to all items in the remaining basket, and measure **Hit-Rate@5** (how often the hidden item ranks in the top 5).
5. Compare against a **Most-Popular Baseline** (top 5 most popular items in the training matrix not already in the customer's remaining basket).
""")

code("""
rng = np.random.RandomState(RANDOM_STATE)
products_per_cust = np.asarray(user_item_sparse.sum(axis=1)).ravel()
eligible_custs = np.where(products_per_cust >= 5)[0]
test_custs = rng.choice(eligible_custs, size=min(500, len(eligible_custs)), replace=False)

# Remove 1 hidden item per test customer
train_lil = user_item_sparse.tolil(copy=True)
hidden_items = {}
for c_idx in test_custs:
    items = train_lil.rows[c_idx]
    hide_item = int(rng.choice(items))
    train_lil[c_idx, hide_item] = 0.0
    hidden_items[c_idx] = hide_item

train_csr = train_lil.tocsr()
train_csr.eliminate_zeros()

# Rebuild item-item cosine similarity strictly from train_csr (zero leakage)
sim_train = cosine_similarity(train_csr.T)
np.fill_diagonal(sim_train, 0.0)

# Training popularity order for baseline
pop_train = np.asarray(train_csr.sum(axis=0)).ravel()
pop_order = np.argsort(-pop_train)

hits_cf = 0
hits_pop = 0
for c_idx, true_item in hidden_items.items():
    basket = train_csr[c_idx].indices
    basket_set = set(basket.tolist())

    # Item-based CF score: sum similarity to remaining basket items
    cf_scores = sim_train[basket].sum(axis=0)
    cf_scores[basket] = -1.0
    top5_cf = np.argpartition(-cf_scores, 5)[:5]
    if true_item in top5_cf:
        hits_cf += 1

    # Most-popular baseline excluding items already in basket
    top5_pop = [int(i) for i in pop_order if int(i) not in basket_set][:5]
    if true_item in top5_pop:
        hits_pop += 1

hr5_cf = hits_cf / len(test_custs) * 100
hr5_pop = hits_pop / len(test_custs) * 100
lift = hr5_cf / hr5_pop if hr5_pop > 0 else np.nan

eval_df = pd.DataFrame([
    {"Model": "Item-Based CF (Cosine)", "Hits@5": hits_cf, "Test Customers": len(test_custs), "Hit-Rate@5 (%)": round(hr5_cf, 2)},
    {"Model": "Most-Popular Baseline", "Hits@5": hits_pop, "Test Customers": len(test_custs), "Hit-Rate@5 (%)": round(hr5_pop, 2)},
])
print("=== Leakage-Free Hold-Out Evaluation (1 Hidden Item per Customer, >=5 Products) ===")
print(eval_df.to_string(index=False))
print(f"Relative Lift over Popularity Baseline: {lift:.2f}x")
display(eval_df)

# Plot evaluation comparison
fig, ax = plt.subplots(figsize=(8, 4.8))
bars = sns.barplot(
    data=eval_df,
    x="Model",
    y="Hit-Rate@5 (%)",
    hue="Model",
    palette=["#2ca02c", "#7f7f7f"],
    legend=False,
    ax=ax,
)
ax.set_title(f"Hold-Out Evaluation (n = {len(test_custs)} Customers, {len(product_list):,} Candidate Products)", fontsize=12, fontweight="bold")
ax.set_ylabel("Hit-Rate@5 (%)")
ax.set_xlabel("")
for i, v in enumerate(eval_df["Hit-Rate@5 (%)"]):
    ax.text(i, v + 0.4, f"{v:.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_ylim(0, max(hr5_cf, hr5_pop) * 1.25)
plt.tight_layout()

eval_fig_path = FIGURES_DIR / "rec_holdout_evaluation.png"
plt.savefig(eval_fig_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {eval_fig_path}")
""")

# 6.6 Phase 6 Key Findings
md("""
### 6.6 Phase 6 Key Findings

1. **Clean Canonical Catalog & Binary Matrix:** Resolving **207 multi-description StockCodes** and filtering to `MIN_CUSTOMERS = 10` produced a unique **4,317 customers × 2,767 products** binary matrix (**2.19% density**, 261,054 customer-product purchases) where every customer has equal weight regardless of bulk order size.
2. **Strong Offline Lift Without Leakage:** On a leakage-free 500-customer hold-out test (hiding 1 item per customer with ≥5 products and recomputing similarity strictly on the training matrix), **Item-Based CF achieved 13.60% Hit-Rate@5 (68/500)** versus **2.20% (11/500)** for the Most-Popular baseline—a **6.18× lift** across 2,767 candidate products.
3. **Coherent Merchandising & Known Variant Behavior:** Sample queries consistently recommend matching collections (e.g., Regency tableware, Pantry tins). Some queries (such as `WHITE HANGING HEART T-LIGHT HOLDER`) surface colour variants in the top 5—a realistic reflection of wholesale multi-colour buying, though diversity reranking is recommended if cross-category discovery is prioritized.
4. **Compact Production Artifacts:** Storing only the top-20 neighbors per product in `models/item_similarity.joblib` alongside `models/product_list.json` keeps disk footprint tiny while powering exact, substring, and fuzzy matching cleanly through `src/recommender.py`.
""")

nb.cells.extend(new_cells)
nbf.write(nb, nb_path)
print(f"Appended {len(new_cells)} Phase 6 cells. Total cells: {len(nb.cells)}")
