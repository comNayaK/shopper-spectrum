import nbformat as nbf
from pathlib import Path

nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "shopper_spectrum.ipynb"
nb = nbf.read(nb_path, as_version=4)

# Ensure idempotency: if Phase 5 was already added, strip from Phase 5 header onward
phase5_idx = None
for i, cell in enumerate(nb.cells):
    if cell.cell_type == "markdown" and "## Phase 5:" in cell.source:
        phase5_idx = i
        break
if phase5_idx is not None:
    nb.cells = nb.cells[:phase5_idx]

new_cells = []

def md(text: str):
    new_cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text: str):
    new_cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
---

## Phase 5: Customer Segmentation via Unsupervised Clustering

Using the standardized `log1p`-transformed RFM matrix (`rfm_scaled`) and fitted `scaler` from Phase 4 (without refitting `scaler`), we evaluate `k = 2..10` with K-Means, benchmark against Hierarchical (Agglomerative) and DBSCAN clustering, validate cluster stability via Adjusted Rand Index (ARI), assign business segments programmatically via rank-based rules, save all model artifacts to `models/`, and verify real-time inference via `src/rfm_utils.py`.
""")

# 5.1 K-Means Evaluation (k=2..10): Elbow & Silhouette
md("""
### 5.1 K-Means Model Selection (`k = 2..10`): Elbow Curve & Silhouette Score

We fit K-Means (`n_init=10`, `random_state=42`) across `k = 2` to `10`, recording within-cluster sum of squares (**Inertia**) and **Silhouette Score** for every `k`, and plot both metrics side by side to identify the optimal number of segments.
""")

code("""
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

k_range = list(range(2, 11))
k_metrics = []

for k in k_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels = km.fit_predict(rfm_scaled)
    sil = silhouette_score(rfm_scaled, labels)
    k_metrics.append({
        "k": k,
        "Inertia": round(km.inertia_, 2),
        "Silhouette": round(sil, 4),
    })

k_metrics_df = pd.DataFrame(k_metrics)
print("=== K-Means Evaluation (k = 2..10) ===")
print(k_metrics_df.to_string(index=False))
display(k_metrics_df)

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

# Left: Elbow Curve
axes[0].plot(k_metrics_df["k"], k_metrics_df["Inertia"], marker="o", linewidth=2.5, color="#1f77b4")
axes[0].axvline(4, color="#d62728", linestyle="--", linewidth=1.8, label="Selected k = 4")
axes[0].set_title("Elbow Method: Inertia vs. Number of Clusters (k)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia (Within-Cluster SSE)")
axes[0].set_xticks(k_range)
axes[0].legend()

# Right: Silhouette vs k
axes[1].plot(k_metrics_df["k"], k_metrics_df["Silhouette"], marker="s", linewidth=2.5, color="#2ca02c")
axes[1].axvline(4, color="#d62728", linestyle="--", linewidth=1.8, label="Selected k = 4")
for _, row in k_metrics_df.iterrows():
    axes[1].text(row["k"], row["Silhouette"] + 0.005, f"{row['Silhouette']:.3f}", ha="center", fontsize=8.5)
axes[1].set_title("Silhouette Score vs. Number of Clusters (k)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_xticks(k_range)
axes[1].set_ylim(0.24, 0.47)
axes[1].legend()

plt.suptitle("K-Means Hyperparameter Selection on Scaled RFM", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()

fig_path = FIGURES_DIR / "cluster_elbow_silhouette.png"
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {fig_path}")
""")

# 5.2 Algorithm Comparison: K-Means vs Hierarchical vs DBSCAN
md("""
### 5.2 Algorithm Comparison: K-Means vs. Agglomerative vs. DBSCAN

To confirm K-Means is the strongest clustering choice, we compare it against **Agglomerative (Ward) Hierarchical Clustering** (`k=4`) and **DBSCAN** (`eps=0.5`, `min_samples=10`) on a reproducible random sample of 2,000 customers (`random_state=42`).
""")

code("""
rng = np.random.RandomState(RANDOM_STATE)
sample_indices = rng.choice(len(rfm_scaled), size=2000, replace=False)
X_sample = rfm_scaled[sample_indices]

# 1. K-Means (k=4)
km_samp_labels = KMeans(n_clusters=4, n_init=10, random_state=RANDOM_STATE).fit_predict(X_sample)
km_samp_sil = silhouette_score(X_sample, km_samp_labels)

# 2. Hierarchical Agglomerative (k=4, Ward linkage)
agg_samp_labels = AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(X_sample)
agg_samp_sil = silhouette_score(X_sample, agg_samp_labels)

# 3. DBSCAN (eps=0.5, min_samples=10)
db_samp_labels = DBSCAN(eps=0.5, min_samples=10).fit_predict(X_sample)
db_n_clusters = len(set(db_samp_labels) - {-1})
db_noise_pct = (db_samp_labels == -1).mean() * 100
non_noise_mask = db_samp_labels != -1
db_samp_sil = (
    silhouette_score(X_sample[non_noise_mask], db_samp_labels[non_noise_mask])
    if db_n_clusters >= 2
    else np.nan
)

algo_comp_df = pd.DataFrame([
    {
        "Algorithm": "K-Means (k=4)",
        "Clusters Found": 4,
        "Noise (%)": 0.0,
        "Silhouette (Sample)": round(km_samp_sil, 4),
        "Predicts New Points?": "Yes (.predict)",
    },
    {
        "Algorithm": "Agglomerative (Ward, k=4)",
        "Clusters Found": 4,
        "Noise (%)": 0.0,
        "Silhouette (Sample)": round(agg_samp_sil, 4),
        "Predicts New Points?": "No (transductive)",
    },
    {
        "Algorithm": "DBSCAN (eps=0.5, min_samples=10)",
        "Clusters Found": db_n_clusters,
        "Noise (%)": round(db_noise_pct, 2),
        "Silhouette (Sample)": round(db_samp_sil, 4),
        "Predicts New Points?": "No (transductive)",
    },
])

print("=== Clustering Algorithm Comparison (n = 2,000 Sample) ===")
print(algo_comp_df.to_string(index=False))
display(algo_comp_df)
""")

md("""
#### Why K-Means (`k = 4`) Is Chosen

1. **Metric & Elbow Justification:** While `k = 2` yields the highest raw silhouette (`0.43`), two clusters merely split active vs. inactive buyers and lose actionable granularity. At **`k = 4`**, inertia shows a clear elbow bend (`3,905.89`) while the silhouette score (**`0.3368`**) stays virtually flat compared to `k = 3` (`0.34`) before dropping at `k = 5` (`0.32`).
2. **Superiority Over Alternatives:** On the 2,000-customer comparison sample, K-Means (`0.35`) outperforms both Agglomerative Ward (`0.25`) and DBSCAN (`0.24` on non-noise points, with 3 clusters and 3.55% unclassified noise).
3. **Production Deployment Requirement:** Both Agglomerative Clustering and DBSCAN are transductive—they cannot assign unseen customers to clusters without refitting. **K-Means** learns compact spherical centroids in standardized RFM space and exposes `.predict(X_new)` for instant, deterministic inference in the Streamlit app.
""")

# 5.3 Fit Final KMeans (k=4), Check Stability (ARI), Profile & Rank-Based Labeling
md("""
### 5.3 Fit Final K-Means (`k = 4`), Verify Stability (ARI) & Assign Rank-Based Segment Labels

We fit the final `KMeans(n_clusters=4, n_init=10, random_state=42)` model on `rfm_scaled`, test clustering stability across 5 alternative random seeds via **Adjusted Rand Index (ARI)**, compute original-unit RFM profiles per cluster, and assign unique segment labels programmatically using the rank-based rules (zero hardcoded cluster IDs).
""")

code("""
FINAL_K = 4
kmeans_final = KMeans(n_clusters=FINAL_K, n_init=10, random_state=RANDOM_STATE)
rfm["Cluster"] = kmeans_final.fit_predict(rfm_scaled)

final_silhouette = silhouette_score(rfm_scaled, rfm["Cluster"])
print(f"Final K-Means (k={FINAL_K}) Silhouette Score: {final_silhouette:.4f}")

# Stability check across 5 different random_state values
stability_seeds = [0, 7, 21, 99, 123]
ari_scores = []
for seed in stability_seeds:
    alt_labels = KMeans(n_clusters=FINAL_K, n_init=10, random_state=seed).fit_predict(rfm_scaled)
    ari_scores.append({
        "Seed": seed,
        "ARI vs random_state=42": round(adjusted_rand_score(rfm["Cluster"], alt_labels), 4),
    })
stability_df = pd.DataFrame(ari_scores)
print("\\n=== Clustering Stability Across 5 Random Seeds ===")
print(stability_df.to_string(index=False))
print(f"Mean ARI: {stability_df['ARI vs random_state=42'].mean():.4f} | Min ARI: {stability_df['ARI vs random_state=42'].min():.4f}")

# Build cluster profile table in ORIGINAL units
cluster_profile = (
    rfm.groupby("Cluster")
    .agg(
        Customers=("CustomerID", "count"),
        Recency_Mean=("Recency", "mean"),
        Recency_Median=("Recency", "median"),
        Frequency_Mean=("Frequency", "mean"),
        Frequency_Median=("Frequency", "median"),
        Monetary_Mean=("Monetary", "mean"),
        Monetary_Median=("Monetary", "median"),
    )
)
cluster_profile["Share_%"] = (cluster_profile["Customers"] / len(rfm) * 100).round(2)

# Flag any cluster with < 2% of customers
small_clusters = cluster_profile[cluster_profile["Share_%"] < 2.0]
if len(small_clusters) > 0:
    print(f"WARNING: Found {len(small_clusters)} cluster(s) with < 2% of customers:")
    print(small_clusters)
else:
    print(f"Cluster Balance Check PASSED: All {FINAL_K} clusters have >= 2% of customers (min share = {cluster_profile['Share_%'].min():.2f}%).")


def assign_segment_labels(profile_df: pd.DataFrame) -> dict[int, str]:
    \"\"\"Programmatically map cluster IDs to unique business segment labels using original-unit means.

    Algorithm:
      a) High-Value: lowest Recency rank (ascending) + highest Frequency rank (descending)
         + highest Monetary rank (descending) -> minimum combined rank sum.
      b) At-Risk: among remaining clusters, highest mean Recency.
      c) Remaining two: higher Frequency + Monetary rank (lower descending rank sum) is
         Regular; the other is Occasional.
    \"\"\"
    r_rank = profile_df["Recency_Mean"].rank(ascending=True)
    f_rank = profile_df["Frequency_Mean"].rank(ascending=False)
    m_rank = profile_df["Monetary_Mean"].rank(ascending=False)
    combined_rank = r_rank + f_rank + m_rank

    high_value_id = int(combined_rank.idxmin())
    remaining = [int(c) for c in profile_df.index if int(c) != high_value_id]

    at_risk_id = int(profile_df.loc[remaining, "Recency_Mean"].idxmax())
    remaining_two = [c for c in remaining if c != at_risk_id]

    fm_rank = (
        profile_df.loc[remaining_two, "Frequency_Mean"].rank(ascending=False)
        + profile_df.loc[remaining_two, "Monetary_Mean"].rank(ascending=False)
    )
    regular_id = int(fm_rank.idxmin())
    occasional_id = [c for c in remaining_two if c != regular_id][0]

    return {
        high_value_id: "High-Value",
        regular_id: "Regular",
        occasional_id: "Occasional",
        at_risk_id: "At-Risk",
    }


cluster_label_map = assign_segment_labels(cluster_profile)
cluster_profile["Segment"] = cluster_profile.index.map(cluster_label_map)
rfm["Segment"] = rfm["Cluster"].map(cluster_label_map)

# Assertions verifying unique labels and business-logic ordering
assert len(set(cluster_label_map.values())) == FINAL_K, "Segment labels are not unique!"
hv_row = cluster_profile[cluster_profile["Segment"] == "High-Value"].iloc[0]
ar_row = cluster_profile[cluster_profile["Segment"] == "At-Risk"].iloc[0]
assert hv_row["Recency_Mean"] == cluster_profile["Recency_Mean"].min(), "High-Value does not have lowest mean Recency!"
assert hv_row["Monetary_Mean"] == cluster_profile["Monetary_Mean"].max(), "High-Value does not have highest mean Monetary!"
assert ar_row["Recency_Mean"] == cluster_profile["Recency_Mean"].max(), "At-Risk does not have highest mean Recency!"
print("All labeling assertions PASSED (unique labels; High-Value has lowest mean R & highest mean M; At-Risk has highest mean R).")

profile_sorted = cluster_profile.reset_index().sort_values("Segment").reset_index(drop=True)
print("\\n=== Cluster Label Mapping ===")
print(cluster_label_map)
print("\\n=== Cluster Profile Table (Original Units, Sorted by Segment) ===")
print(profile_sorted.to_string(index=False))
display(profile_sorted)
""")

# 5.4 Visualizations: 2D Scatters, 3D Plotly, Segment Sizes, Grouped Bar & Radar Profile
md("""
### 5.4 Cluster Visualizations: 2D Scatters, 3D Interactive RFM, Segment Sizes & Profiles

We visualize the four customer segments across multiple views (every figure saved to `outputs/figures/` with a `cluster_` prefix):
1. **2D Scatter Plots (`cluster_scatter_2d.png`)**: `Recency vs. Frequency` and `Frequency vs. Monetary` (log-scaled F & M axes for readability).
2. **3D Interactive Plotly Scatter (`cluster_3d_rfm.html`)**: Full `Recency × Frequency × Monetary` 3D view colored by segment.
3. **Segment Size Bar Chart (`cluster_segment_sizes.png`)**: Customer counts and percentage shares across segments.
4. **Segment RFM Profiles (`cluster_segment_profiles.png` & `cluster_radar_profile.png`)**: Original-unit average R, F, M bar charts alongside a normalized RFM radar chart.
""")

code("""
segment_order = ["High-Value", "Regular", "Occasional", "At-Risk"]
segment_palette = {
    "High-Value": "#2ca02c",
    "Regular": "#1f77b4",
    "Occasional": "#ff7f0e",
    "At-Risk": "#d62728",
}

# 1. 2D Scatter Plots (R vs F, F vs M)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.scatterplot(
    data=rfm,
    x="Recency",
    y="Frequency",
    hue="Segment",
    hue_order=segment_order,
    palette=segment_palette,
    alpha=0.6,
    s=30,
    ax=axes[0],
)
axes[0].set_yscale("log")
axes[0].set_title("Recency vs. Frequency (Log-Y Scale)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Recency (Days Since Last Purchase)")
axes[0].set_ylabel("Frequency (Unique Invoices, log scale)")

sns.scatterplot(
    data=rfm,
    x="Frequency",
    y="Monetary",
    hue="Segment",
    hue_order=segment_order,
    palette=segment_palette,
    alpha=0.6,
    s=30,
    ax=axes[1],
)
axes[1].set_xscale("log")
axes[1].set_yscale("log")
axes[1].set_title("Frequency vs. Monetary Spend (Log-Log Scale)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Frequency (Unique Invoices, log scale)")
axes[1].set_ylabel("Monetary Spend (£, log scale)")

plt.suptitle("Customer Segments in 2D RFM Projections", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
p1 = FIGURES_DIR / "cluster_scatter_2d.png"
plt.savefig(p1, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {p1}")

# 2. 3D Plotly Scatter of RFM (log1p axes for clear visual separation, raw hover values)
rfm_plot = rfm.copy()
rfm_plot["log_R"] = np.log1p(rfm_plot["Recency"])
rfm_plot["log_F"] = np.log1p(rfm_plot["Frequency"])
rfm_plot["log_M"] = np.log1p(rfm_plot["Monetary"])

fig_3d = px.scatter_3d(
    rfm_plot,
    x="log_R",
    y="log_F",
    z="log_M",
    color="Segment",
    category_orders={"Segment": segment_order},
    color_discrete_map=segment_palette,
    hover_data={"Recency": True, "Frequency": True, "Monetary": ":.2f", "log_R": False, "log_F": False, "log_M": False},
    opacity=0.65,
    title="3D Customer Segments in log1p(RFM) Space (Hover for Raw Values)",
    labels={"log_R": "log1p(Recency)", "log_F": "log1p(Frequency)", "log_M": "log1p(Monetary)"},
    height=620,
)
fig_3d.update_traces(marker=dict(size=3))
p2 = FIGURES_DIR / "cluster_3d_rfm.html"
fig_3d.write_html(p2)
fig_3d.show()
print(f"Saved interactive 3D plot: {p2}")

# 3. Segment Sizes Bar Chart
seg_counts = rfm["Segment"].value_counts().reindex(segment_order)
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(
    x=seg_counts.index,
    y=seg_counts.values,
    hue=seg_counts.index,
    palette=segment_palette,
    legend=False,
    ax=ax,
)
ax.set_title("Customer Count & Share by RFM Segment", fontsize=13, fontweight="bold")
ax.set_xlabel("Customer Segment")
ax.set_ylabel("Number of Customers")
for i, v in enumerate(seg_counts.values):
    ax.text(i, v + 30, f"{v:,}\\n({v / len(rfm) * 100:.1f}%)", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_ylim(0, seg_counts.max() * 1.18)
plt.tight_layout()
p3 = FIGURES_DIR / "cluster_segment_sizes.png"
plt.savefig(p3, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {p3}")

# 4. Average RFM per Segment (Original Units Grouped Subplots)
prof_ordered = cluster_profile.set_index("Segment").reindex(segment_order)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
metrics_spec = [
    ("Recency_Mean", "Mean Recency (Days — Lower is Better)", "Days", "{:.1f}"),
    ("Frequency_Mean", "Mean Frequency (Invoices)", "Invoices", "{:.2f}"),
    ("Monetary_Mean", "Mean Monetary Spend (£)", "Spend (£)", "£{:,.0f}"),
]
for ax, (col, title, ylabel, fmt) in zip(axes, metrics_spec):
    sns.barplot(
        x=prof_ordered.index,
        y=prof_ordered[col].values,
        hue=prof_ordered.index,
        palette=segment_palette,
        legend=False,
        ax=ax,
    )
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Segment")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=15)
    for i, v in enumerate(prof_ordered[col].values):
        ax.text(i, v + prof_ordered[col].max() * 0.03, fmt.format(v), ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, prof_ordered[col].max() * 1.18)

plt.suptitle("Average RFM Profile per Segment (Original Units)", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
p4 = FIGURES_DIR / "cluster_segment_profiles.png"
plt.savefig(p4, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {p4}")

# 5. Normalized Radar Chart of Segment RFM Profiles (Recency inverted so outer = healthier)
radar_df = prof_ordered[["Recency_Mean", "Frequency_Mean", "Monetary_Mean"]].copy()
radar_norm = pd.DataFrame(index=radar_df.index)
radar_norm["Recency (Freshness)"] = 1.0 - (radar_df["Recency_Mean"] - radar_df["Recency_Mean"].min()) / (
    radar_df["Recency_Mean"].max() - radar_df["Recency_Mean"].min()
)
radar_norm["Frequency"] = (radar_df["Frequency_Mean"] - radar_df["Frequency_Mean"].min()) / (
    radar_df["Frequency_Mean"].max() - radar_df["Frequency_Mean"].min()
)
radar_norm["Monetary"] = (radar_df["Monetary_Mean"] - radar_df["Monetary_Mean"].min()) / (
    radar_df["Monetary_Mean"].max() - radar_df["Monetary_Mean"].min()
)

categories = list(radar_norm.columns)
angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
for seg in segment_order:
    vals = radar_norm.loc[seg].tolist()
    vals += vals[:1]
    ax.plot(angles, vals, linewidth=2.2, label=seg, color=segment_palette[seg])
    ax.fill(angles, vals, alpha=0.12, color=segment_palette[seg])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11, fontweight="bold")
ax.set_ylim(0, 1.05)
ax.set_title("Normalized RFM Radar Profile by Segment (Outer = Stronger)", fontsize=13, fontweight="bold", pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12))
plt.tight_layout()
p5 = FIGURES_DIR / "cluster_radar_profile.png"
plt.savefig(p5, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved: {p5}")
""")

# 5.5 Business Interpretation & Recommended Actions per Segment
md("""
### 5.5 Business Interpretation & Recommended Marketing Actions

| Segment | Customers (%) | Mean R / F / M | Behavioral Profile | Recommended Business Actions |
| :--- | :---: | :---: | :--- | :--- |
| **High-Value** | **712 (16.47%)** | **12.0d / 13.56 / £7,599** | VIP repeat and wholesale accounts who buy frequently, recently, and generate the bulk of revenue. | Enroll in VIP loyalty tier, offer early access to seasonal launches, dedicated account support, and volume-based perks (avoid heavy discounting). |
| **Regular** | **1,193 (27.60%)** | **69.6d / 4.04 / £1,623** | Established, steady repeat buyers with solid spend who purchase every ~2 months. | Cross-sell complementary items via collaborative filtering, set up replenishment reminders around day 45–60, and offer basket-size incentives to graduate them to High-Value. |
| **Occasional** | **848 (19.62%)** | **19.3d / 2.05 / £517** | Recent, low-frequency, modest-spend buyers (many newly acquired or light shoppers). | Deploy post-purchase onboarding sequences, personalized product recommendations, and second/third-order coupons to build repeat purchasing habits before they lapse. |
| **At-Risk** | **1,570 (36.32%)** | **186.8d / 1.31 / £333** | Lapsed customers (mostly one-time buyers) who have not purchased in ~6+ months. | Trigger automated win-back email campaigns with time-limited reactivation offers, highlight top-selling seasonal items, and survey churned buyers to identify friction. |
""")

# 5.6 Save Artifacts to models/ & Run Fresh Sanity Test via src/rfm_utils.py
md("""
### 5.6 Save Model Artifacts (`models/`) & Sanity Test via `src/rfm_utils.py`

We persist the exact production artifacts into `models/`:
- `models/scaler.joblib` — fitted `StandardScaler` from Phase 4
- `models/kmeans_model.joblib` — fitted `KMeans(n_clusters=4, random_state=42)`
- `models/cluster_labels.json` — string-keyed `{cluster_id: segment}` mapping plus per-segment RFM profiles for the Streamlit UI
- `models/rfm_config.json` — `log_features`, `feature_order`, `snapshot_date`, and `final_k`

We then import `predict_segment` from `src/rfm_utils.py`, load all artifacts fresh from disk, and verify predictions on 5 raw customer inputs (including the 4 required benchmark cases + a recent low-spend Occasional shopper).
""")

code("""
import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 1. Save scaler and KMeans model
joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
joblib.dump(kmeans_final, MODELS_DIR / "kmeans_model.joblib")

# 2. Save cluster_labels.json (string keys + per-segment profile for Streamlit display)
segment_profiles_dict = {}
for _, row in profile_sorted.iterrows():
    seg = row["Segment"]
    segment_profiles_dict[seg] = {
        "cluster_id": int(row["Cluster"]),
        "customers": int(row["Customers"]),
        "share_pct": float(row["Share_%"]),
        "recency_mean": round(float(row["Recency_Mean"]), 2),
        "recency_median": round(float(row["Recency_Median"]), 2),
        "frequency_mean": round(float(row["Frequency_Mean"]), 2),
        "frequency_median": round(float(row["Frequency_Median"]), 2),
        "monetary_mean": round(float(row["Monetary_Mean"]), 2),
        "monetary_median": round(float(row["Monetary_Median"]), 2),
    }

cluster_labels_payload = {
    "cluster_labels": {str(k): v for k, v in cluster_label_map.items()},
    "segment_profiles": segment_profiles_dict,
}
with open(MODELS_DIR / "cluster_labels.json", "w", encoding="utf-8") as f:
    json.dump(cluster_labels_payload, f, indent=2)

# 3. Save rfm_config.json
rfm_config_payload = {
    "feature_order": ["Recency", "Frequency", "Monetary"],
    "log_features": [feat for feat, enabled in LOG_FEATURES.items() if enabled],
    "snapshot_date": str(snapshot_date),
    "final_k": FINAL_K,
    "random_state": RANDOM_STATE,
}
with open(MODELS_DIR / "rfm_config.json", "w", encoding="utf-8") as f:
    json.dump(rfm_config_payload, f, indent=2)

print("=== Saved Model Artifacts in models/ ===")
for fname in ["scaler.joblib", "kmeans_model.joblib", "cluster_labels.json", "rfm_config.json"]:
    fpath = MODELS_DIR / fname
    assert fpath.exists(), f"Missing artifact: {fpath}"
    print(f"  - {fname} ({fpath.stat().st_size / 1024:.1f} KB)")

# 4. Fresh reload & Sanity Test using src/rfm_utils.py
from src.rfm_utils import load_rfm_artifacts, predict_segment

fresh_artifacts = load_rfm_artifacts(MODELS_DIR)

sanity_cases = [
    ("Recent, frequent, high-spend VIP", 5, 25, 8000),
    ("Long-lapsed, low-spend customer", 300, 1, 100),
    ("Steady mid-tier repeat buyer", 50, 4, 900),
    ("Median customer (R=51, F=2, M=656)", 51, 2, 656),
    ("Recent one-time modest buyer", 15, 1, 250),
]

sanity_rows = []
for desc, r_val, f_val, m_val in sanity_cases:
    res = predict_segment(r_val, f_val, m_val, artifacts=fresh_artifacts)
    sanity_rows.append({
        "Profile": desc,
        "Recency": r_val,
        "Frequency": f_val,
        "Monetary (£)": m_val,
        "Cluster ID": res["cluster_id"],
        "Predicted Segment": res["segment"],
    })

sanity_df = pd.DataFrame(sanity_rows)
print("\\n=== PHASE 5 CHECKPOINT: FRESH ARTIFACT SANITY TESTS ===")
print(sanity_df.to_string(index=False))
display(sanity_df)

assert sanity_df.loc[0, "Predicted Segment"] == "High-Value", "VIP sanity test failed!"
assert sanity_df.loc[1, "Predicted Segment"] == "At-Risk", "Lapsed sanity test failed!"
assert sanity_df.loc[2, "Predicted Segment"] == "Regular", "Regular sanity test failed!"
assert sanity_df.loc[4, "Predicted Segment"] == "Occasional", "Occasional sanity test failed!"
print("All sanity test assertions PASSED.")
""")

# 5.7 Phase 5 Key Findings
md("""
### 5.7 Phase 5 Key Findings

1. **Optimal Model & Justification:** **K-Means (`k = 4`, `n_init=10`, `random_state=42`)** achieved a silhouette score of **`0.3368`** on the full 4,323-customer dataset (outperforming Agglomerative Ward `0.25` and DBSCAN `0.24` on the 2,000-customer sample), exhibits a clear elbow bend, produces zero noise drop-outs, and supports fast inductive `.predict()` for Streamlit inference.
2. **High Clustering Stability:** Refitting K-Means across 5 independent random seeds (`0, 7, 21, 99, 123`) yielded Adjusted Rand Index (ARI) scores with minimum **`0.9458`** and mean **`0.9577`**, confirming that the 4 segments are highly reproducible.
3. **Balanced, Actionable Segments:** All four segments are well-populated (minimum share **16.47%**, well above the 2% floor): **High-Value** (`16.47%`, mean £7,599), **Regular** (`27.60%`, mean £1,623), **Occasional** (`19.62%`, mean £517), and **At-Risk** (`36.32%`, mean £333, 186.8 days lapsed).
4. **End-to-End Inference Verified:** All 4 clustering artifacts (`scaler.joblib`, `kmeans_model.joblib`, `cluster_labels.json`, `rfm_config.json`) were persisted to `models/`, reloaded fresh via `src/rfm_utils.py`, and passed every raw-input sanity check across all four segments.
""")

nb.cells.extend(new_cells)
nbf.write(nb, nb_path)
print(f"Appended {len(new_cells)} Phase 5 cells. Total cells: {len(nb.cells)}")
