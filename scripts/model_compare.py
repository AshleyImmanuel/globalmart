# model_compare.py
# Robust clustering model comparison (dataset-change safe)

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
import joblib

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
ENGINEERED_OUT = os.path.join(BASE_DIR, "..", "outputs", "outputs_engineered")

# -----------------------------------------------------
# Auto-detect dataset (no hardcoding)
# -----------------------------------------------------

csv_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".csv")]

if len(csv_files) == 0:
    raise FileNotFoundError("No dataset found in data folder.")

DATA_PATH = os.path.join(DATA_DIR, csv_files[0])
print("Using dataset:", csv_files[0])

# -----------------------------------------------------
# Load trained pipeline artifacts
# -----------------------------------------------------

pca = joblib.load(os.path.join(ENGINEERED_OUT, "pca.joblib"))
preprocessor = joblib.load(os.path.join(ENGINEERED_OUT, "preprocessor.joblib"))

df = pd.read_csv(DATA_PATH)

# -----------------------------------------------------
# Add engineered features dynamically (if available)
# -----------------------------------------------------

if "Last_Purchase_Days" in df.columns:
    df["Recency"] = df["Last_Purchase_Days"]

if "Total_Transactions" in df.columns:
    df["Frequency"] = df["Total_Transactions"]

if all(col in df.columns for col in ["Total_Transactions", "Avg_Basket_Value"]):
    df["Monetary"] = (
        df["Total_Transactions"] * df["Avg_Basket_Value"]
    )

# -----------------------------------------------------
# Transform to PCA space
# -----------------------------------------------------

X = preprocessor.transform(df)
X_pca = pca.transform(X)

# Determine optimal k from previous run
k_selection_path = os.path.join(ENGINEERED_OUT, "k_selection.csv")
k_df = pd.read_csv(k_selection_path)
best_k = int(k_df.loc[k_df["silhouette"].idxmax(), "k"])

print("\nRunning model comparisons...")
print("Using optimal k =", best_k)

results = []

# -----------------------------------------------------
# KMeans
# -----------------------------------------------------

kmeans = KMeans(n_clusters=best_k, n_init=40, random_state=42)
labels_km = kmeans.fit_predict(X_pca)
score_km = silhouette_score(X_pca, labels_km)

results.append(["KMeans", best_k, score_km])
print(f"KMeans silhouette: {score_km:.4f}")

# -----------------------------------------------------
# Gaussian Mixture
# -----------------------------------------------------

gmm = GaussianMixture(n_components=best_k, random_state=42)
labels_gmm = gmm.fit_predict(X_pca)
score_gmm = silhouette_score(X_pca, labels_gmm)

results.append(["GaussianMixture", best_k, score_gmm])
print(f"GMM silhouette: {score_gmm:.4f}")

# -----------------------------------------------------
# Agglomerative
# -----------------------------------------------------

agg = AgglomerativeClustering(n_clusters=best_k)
labels_agg = agg.fit_predict(X_pca)
score_agg = silhouette_score(X_pca, labels_agg)

results.append(["Agglomerative", best_k, score_agg])
print(f"Agglomerative silhouette: {score_agg:.4f}")

# -----------------------------------------------------
# DBSCAN (adaptive)
# -----------------------------------------------------

db = DBSCAN(eps=0.8, min_samples=10)
labels_db = db.fit_predict(X_pca)

mask = labels_db != -1

if len(set(labels_db[mask])) > 1:
    score_db = silhouette_score(X_pca[mask], labels_db[mask])
else:
    score_db = np.nan

results.append(["DBSCAN", "auto", score_db])
print(f"DBSCAN silhouette: {score_db}")

# -----------------------------------------------------
# Save comparison
# -----------------------------------------------------

compare_df = pd.DataFrame(
    results,
    columns=["Model", "Clusters", "Silhouette"]
)

save_path = os.path.join(ENGINEERED_OUT, "model_compare.csv")
compare_df.to_csv(save_path, index=False)

print("\n==============================")
print("MODEL COMPARISON RESULTS")
print("==============================")
print(compare_df)

best_model = compare_df.sort_values(
    "Silhouette",
    ascending=False
).iloc[0]

print("\nBest performing model:")
print(best_model)

print("\nSaved to:", save_path)
