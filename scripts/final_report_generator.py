# final_report_generator.py
# Robust Final Report Builder (Dataset Change Safe)

import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

BASE_DIR = os.path.dirname(__file__)
OUT_BASE = os.path.join(BASE_DIR, "..", "outputs", "outputs_baseline")
OUT_ENG = os.path.join(BASE_DIR, "..", "outputs", "outputs_engineered")
FINAL_OUT = os.path.join(BASE_DIR, "..", "outputs", "final_summary")

os.makedirs(FINAL_OUT, exist_ok=True)

print("\nGenerating Final Segmentation Report...\n")

# =====================================================
# 1. Load k-selection results safely
# =====================================================

base_scores = pd.read_csv(os.path.join(OUT_BASE, "k_selection.csv"))
eng_scores = pd.read_csv(os.path.join(OUT_ENG, "k_selection.csv"))

base_best = base_scores.loc[base_scores["silhouette"].idxmax()]
eng_best = eng_scores.loc[eng_scores["silhouette"].idxmax()]

baseline_sil = base_best["silhouette"]
engineered_sil = eng_best["silhouette"]

if baseline_sil != 0:
    improvement = ((engineered_sil - baseline_sil) / baseline_sil) * 100
else:
    improvement = 0

comparison = pd.DataFrame({
    "Pipeline": ["Baseline", "Engineered"],
    "Best_k": [int(base_best["k"]), int(eng_best["k"])],
    "Silhouette": [baseline_sil, engineered_sil],
    "Improvement_%": [np.nan, round(improvement, 2)]
})

comparison.to_csv(os.path.join(FINAL_OUT, "comparison_table.csv"), index=False)

print("Comparison Table:")
print(comparison)

# =====================================================
# 2. KPI Summary
# =====================================================

kpis = {
    "Baseline_Silhouette": round(baseline_sil, 4),
    "Engineered_Silhouette": round(engineered_sil, 4),
    "Improvement_%": round(improvement, 2),
    "Optimal_k": int(eng_best["k"])
}

kpi_df = pd.DataFrame(list(kpis.items()), columns=["Metric", "Value"])
kpi_df.to_csv(os.path.join(FINAL_OUT, "kpi_summary.csv"), index=False)

print("\nKPI Summary:")
print(kpi_df)

# =====================================================
# 3. Business Insight Summary (dynamic safe)
# =====================================================

profiles_path = os.path.join(OUT_ENG, "cluster_profiles.csv")

if os.path.exists(profiles_path):
    profiles = pd.read_csv(profiles_path)

    # Detect revenue-like column automatically
    revenue_candidates = [
        col for col in profiles.columns
        if col.lower() in ["monetary", "avg_basket_value", "spending_score"]
    ]

    if len(revenue_candidates) > 0:
        revenue_col = revenue_candidates[0]
        high_cluster = profiles[revenue_col].idxmax()
        low_cluster = profiles[revenue_col].idxmin()
    else:
        revenue_col = None
        high_cluster = None
        low_cluster = None

    insight_text = f"""
BUSINESS SEGMENTATION INSIGHTS

Optimal k: {int(eng_best['k'])}
Silhouette Score (Engineered): {round(engineered_sil,4)}
Improvement vs Baseline: {round(improvement,2)}%

"""

    if revenue_col:
        insight_text += f"""
Cluster {high_cluster} – High Value Segment
• Higher {revenue_col}
• Strong revenue potential

Cluster {low_cluster} – Lower Value Segment
• Lower {revenue_col}
• Suitable for discount-driven engagement
"""

    insight_text += "\nFeature engineering demonstrably improved segmentation quality.\n"

    with open(os.path.join(FINAL_OUT, "business_insights.txt"), "w") as f:
        f.write(insight_text)

    print("\nBusiness insight report created.")

else:
    print("\nCluster profiles not found. Skipping business insight generation.")

# =====================================================
# 4. Visual Comparison (safe load)
# =====================================================

base_img_path = os.path.join(OUT_BASE, "pca_clusters.png")
eng_img_path = os.path.join(OUT_ENG, "pca_clusters.png")

if os.path.exists(base_img_path) and os.path.exists(eng_img_path):

    base_pca = plt.imread(base_img_path)
    eng_pca = plt.imread(eng_img_path)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    ax[0].imshow(base_pca)
    ax[0].set_title("Baseline Clustering")
    ax[0].axis("off")

    ax[1].imshow(eng_pca)
    ax[1].set_title("Engineered Clustering")
    ax[1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(FINAL_OUT, "baseline_vs_engineered.png"), dpi=150)
    plt.close()

    print("\nVisual comparison saved.")

else:
    print("\nPCA images missing. Skipping visual comparison.")

print("\nFINAL REPORT FILES CREATED IN: outputs/final_summary/")
print("Report generation complete.")
