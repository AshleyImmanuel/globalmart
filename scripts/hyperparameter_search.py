# hyperparameter_search.py
# Industry-grade PCA + clustering hyperparameter optimization (dataset-safe)

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import joblib

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
ENGINEERED_OUT = os.path.join(BASE_DIR, "..", "outputs", "outputs_engineered")

# =====================================================
# Auto-detect dataset (no hardcoding)
# =====================================================

csv_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".csv")]

if not csv_files:
    raise FileNotFoundError("No dataset found in data folder!")

DATA_PATH = os.path.join(DATA_DIR, csv_files[0])
print("Using dataset:", csv_files[0])

# =====================================================
# Load trained pipeline
# =====================================================

preprocessor = joblib.load(os.path.join(ENGINEERED_OUT, "preprocessor.joblib"))

df = pd.read_csv(DATA_PATH)

# =====================================================
# Add engineered features safely
# =====================================================

if "Last_Purchase_Days" in df.columns:
    df["Recency"] = df["Last_Purchase_Days"]

if "Total_Transactions" in df.columns:
    df["Frequency"] = df["Total_Transactions"]

if all(c in df.columns for c in ["Total_Transactions", "Avg_Basket_Value"]):
    df["Monetary"] = df["Total_Transactions"] * df["Avg_Basket_Value"]

# =====================================================
# Transform features
# =====================================================

X = preprocessor.transform(df)

print("\nFeature matrix shape after preprocessing:", X.shape)

# =====================================================
# Hyperparameter grid
# =====================================================

pca_levels = [0.90, 0.92, 0.95, 0.97]
k_values = range(2, 9)

results = []

print("\nRunning hyperparameter optimization...\n")

for var in pca_levels:

    pca_tmp = PCA(n_components=var, random_state=42)
    X_tmp = pca_tmp.fit_transform(X)

    print(f"PCA variance retained: {var} → components: {X_tmp.shape[1]}")

    for k in k_values:

        # ---------- KMEANS ----------

        km = KMeans(n_clusters=k, n_init=40, random_state=42)
        labels_km = km.fit_predict(X_tmp)
        sil_km = silhouette_score(X_tmp, labels_km)

        results.append([var, k, "KMeans", sil_km])

        # ---------- GMM ----------

        gmm = GaussianMixture(n_components=k, random_state=42)
        labels_gmm = gmm.fit_predict(X_tmp)
        sil_gmm = silhouette_score(X_tmp, labels_gmm)

        results.append([var, k, "GaussianMixture", sil_gmm])

# =====================================================
# Save results
# =====================================================

results_df = pd.DataFrame(
    results,
    columns=["PCA_variance", "k", "Model", "Silhouette"]
)

save_path = os.path.join(ENGINEERED_OUT, "hyperparameter_results.csv")
results_df.to_csv(save_path, index=False)

print("\nOptimization complete.\n")

best = results_df.sort_values(
    "Silhouette", ascending=False
).iloc[0]

print(" BEST CONFIGURATION FOUND:\n")
print(best)

print("\nSaved full grid search to:")
print(save_path)
