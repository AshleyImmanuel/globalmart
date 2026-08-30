# business_insights.py
# Industry-grade persona business intelligence & ROI analytics

import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(__file__)

DATA_PATH = os.path.join(
    BASE_DIR, "..", "outputs", "outputs_engineered", "globalmart_with_personas.csv"
)

OUT_DIR = os.path.join(BASE_DIR, "..", "outputs", "final_summary")
os.makedirs(OUT_DIR, exist_ok=True)

print("\nLoading persona-enriched dataset...")
df = pd.read_csv(DATA_PATH)

# =====================================================
# Detect value & frequency columns dynamically
# =====================================================

value_candidates = [
    "Monetary",
    "Avg_Basket_Value",
    "Spending_Score",
    "Annual_Income_K"
]

freq_candidates = [
    "Frequency",
    "Total_Transactions"
]

value_col = next((c for c in value_candidates if c in df.columns), None)
freq_col = next((c for c in freq_candidates if c in df.columns), None)

if value_col is None:
    raise ValueError("No revenue/value metric found for business analysis.")

print("Using revenue metric:", value_col)
if freq_col:
    print("Using frequency metric:", freq_col)

# =====================================================
# Persona Strategy Framework (scales to any k)
# =====================================================

strategy_library = {
    "Premium Loyalists": (
        "VIP rewards, personalized upselling, premium bundles, early access",
        "Retention & upselling"
    ),
    "Casual Value Seekers": (
        "Discounts, price-sensitive offers, onboarding nudges",
        "Conversion & frequency increase"
    ),
    "Growth Potential Customers": (
        "Cross-sell campaigns, loyalty programs, product discovery",
        "Customer lifetime value expansion"
    )
}

# =====================================================
# Build business summary
# =====================================================

summary = []

for persona in df["Persona"].unique():

    sub = df[df["Persona"] == persona]

    avg_value = sub[value_col].mean()
    avg_freq = sub[freq_col].mean() if freq_col else np.nan
    avg_income = (
        sub["Annual_Income_K"].mean()
        if "Annual_Income_K" in df.columns
        else np.nan
    )

    customers = len(sub)

    strategy, revenue_focus = strategy_library.get(
        persona,
        ("General engagement campaigns", "Balanced growth")
    )

    summary.append({
        "Persona": persona,
        "Customers": customers,
        f"Avg_{value_col}": round(avg_value, 2),
        "Avg_Frequency": round(avg_freq, 2) if freq_col else None,
        "Avg_Income_K": round(avg_income, 2) if not np.isnan(avg_income) else None,
        "Business_Strategy": strategy,
        "Revenue_Goal": revenue_focus
    })

summary_df = pd.DataFrame(summary)

summary_path = os.path.join(OUT_DIR, "business_strategy_summary.csv")
summary_df.to_csv(summary_path, index=False)

print("\nBUSINESS STRATEGY SUMMARY\n")
print(summary_df)
print("\nSaved to:", summary_path)

# =====================================================
# Revenue Contribution (ROI layer)
# =====================================================

total_revenue = df[value_col].sum()

revenue_by_persona = (
    df.groupby("Persona")[value_col]
    .sum()
    .reset_index()
)

revenue_by_persona["Revenue_Contribution_%"] = (
    revenue_by_persona[value_col] / total_revenue * 100
).round(2)

roi_path = os.path.join(OUT_DIR, "revenue_contribution.csv")
revenue_by_persona.to_csv(roi_path, index=False)

print("\nREVENUE CONTRIBUTION BY PERSONA\n")
print(revenue_by_persona)
print("\nSaved to:", roi_path)

# =====================================================
# Executive Insight Text (auto generated)
# =====================================================

top_persona = revenue_by_persona.sort_values(
    "Revenue_Contribution_%", ascending=False
).iloc[0]["Persona"]

insight_text = f"""
EXECUTIVE INSIGHT SUMMARY

Primary revenue driver: {top_persona}

Key observations:
- Segmentation reveals distinct customer economic behavior
- High value personas contribute disproportionate revenue share
- Feature engineering improved strategic clarity
- Enables targeted marketing ROI optimization

Recommended focus:
Prioritize retention of high value customers while nurturing
growth potential segments for long-term revenue expansion.
"""

with open(os.path.join(OUT_DIR, "executive_insights.txt"), "w") as f:
    f.write(insight_text)

print("\nExecutive insight report created.")

print("\nBusiness intelligence layer complete.")
