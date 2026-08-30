# assign_personas.py
# Dynamic persona assignment (dataset-change safe)

import pandas as pd
import os

BASE_DIR = os.path.dirname(__file__)

DATA_PATH = os.path.join(
    BASE_DIR, "..", "outputs", "outputs_engineered", "globalmart_with_clusters.csv"
)

OUT_PATH = os.path.join(
    BASE_DIR, "..", "outputs", "outputs_engineered", "globalmart_with_personas.csv"
)

print("Loading clustered dataset...")
df = pd.read_csv(DATA_PATH)


# =====================================================
# Detect best value metric automatically
# =====================================================

value_priority = [
    "Monetary",
    "Avg_Basket_Value",
    "Spending_Score",
    "Annual_Income_K"
]

value_col = None
for col in value_priority:
    if col in df.columns:
        value_col = col
        break

if value_col is None:
    raise ValueError("No spending/value-related column found for persona assignment!")

print("Using value metric for personas:", value_col)


# =====================================================
# Compute cluster value ranking
# =====================================================

cluster_means = df.groupby("cluster")[value_col].mean().sort_values(ascending=False)

high_value_cluster = cluster_means.index[0]
low_value_cluster = cluster_means.index[-1]

print("High value cluster:", high_value_cluster)
print("Low value cluster:", low_value_cluster)


# =====================================================
# Persona mapping (supports any k)
# =====================================================

persona_map = {}

for c in cluster_means.index:
    if c == high_value_cluster:
        persona_map[c] = "Premium Loyalists"
    elif c == low_value_cluster:
        persona_map[c] = "Casual Value Seekers"
    else:
        persona_map[c] = "Growth Potential Customers"


strategy_map = {
    "Premium Loyalists": "VIP rewards, early access, personalized upselling",
    "Casual Value Seekers": "Discounts, re-engagement offers, bundles",
    "Growth Potential Customers": "Cross-sell recommendations, loyalty nudges"
}


# =====================================================
# Assign personas
# =====================================================

df["Persona"] = df["cluster"].map(persona_map)
df["Recommended_Strategy"] = df["Persona"].map(strategy_map)


# =====================================================
# Save outputs
# =====================================================

df.to_csv(OUT_PATH, index=False)

print("\nPERSONA DISTRIBUTION\n")
print(df["Persona"].value_counts())

print("\nSaved persona-enriched dataset to:")
print(OUT_PATH)
