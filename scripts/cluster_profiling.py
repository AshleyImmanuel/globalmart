# cluster_profiling.py
# Robust cluster profiling (dataset-change safe)

import pandas as pd
import os

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(
    BASE_DIR, "..", "outputs", "outputs_engineered", "globalmart_with_clusters.csv"
)
OUT_PATH = os.path.join(
    BASE_DIR, "..", "outputs", "outputs_engineered", "cluster_profiles.csv"
)

print("Loading clustered dataset...")
df = pd.read_csv(DATA_PATH)

# ===============================
# Auto-detect numeric columns
# ===============================

numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

# Remove cluster label itself from averaging
if "cluster" in numeric_cols:
    numeric_cols.remove("cluster")

print("\nDetected numeric features for profiling:")
print(numeric_cols)

# ===============================
# Compute cluster profiles
# ===============================

profiles = df.groupby("cluster")[numeric_cols].mean()
profiles["Customer_Count"] = df["cluster"].value_counts().sort_index()

# ===============================
# Save outputs
# ===============================

profiles.to_csv(OUT_PATH)

print("\nCLUSTER PROFILES\n")
print(profiles)
print("\nSaved to:", OUT_PATH)
