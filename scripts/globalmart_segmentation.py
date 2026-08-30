# globalmart_segmentation.py
# Industry-grade segmentation (memory-safe & dataset resilient)

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram

import joblib

# ===============================
# PATHS
# ===============================

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "globalmart_customer_segments_P3.csv")
OUTPUT_ROOT = os.path.join(BASE_DIR, "..", "outputs")

os.makedirs(OUTPUT_ROOT, exist_ok=True)


# =====================================================
# SAFE COLUMN DETECTION (NO MEMORY BLOWUPS)
# =====================================================

def detect_columns(df):

    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

    # Remove ID-like numeric columns
    numeric_cols = [
        c for c in numeric_cols
        if "id" not in c.lower()
    ]

    # Remove ID-like and high-cardinality categorical columns
    safe_cat_cols = []
    for c in cat_cols:
        if "id" in c.lower():
            continue
        if df[c].nunique() > 50:   # prevents 50k one-hot explosion
            continue
        safe_cat_cols.append(c)

    return numeric_cols, safe_cat_cols


# =====================================================
# CORE PIPELINE
# =====================================================

def run_pipeline(df, out_dir, label):

    print("\n==============================")
    print(f"Running {label} PIPELINE")
    print("==============================")

    os.makedirs(out_dir, exist_ok=True)

    numeric_cols, cat_cols = detect_columns(df)

    print("Detected numeric columns:", len(numeric_cols))
    print("Detected categorical columns:", len(cat_cols))

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    transformers = [("num", num_pipe, numeric_cols)]

    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))

    preprocessor = ColumnTransformer(transformers)

    X = preprocessor.fit_transform(df)
    print("Feature matrix size:", X.shape)

    # ===============================
    # PCA
    # ===============================

    pca = PCA(n_components=0.95, random_state=42)
    X_pca = pca.fit_transform(X)

    print("Reduced dimensions:", X_pca.shape[1])
    print("Variance retained:", round(pca.explained_variance_ratio_.sum(), 4))

    # ===============================
    # K OPTIMIZATION
    # ===============================

    results = []

    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=40, random_state=42)
        labels = km.fit_predict(X_pca)
        sil = silhouette_score(X_pca, labels)
        results.append((k, sil, km.inertia_))

    df_k = pd.DataFrame(results, columns=["k", "silhouette", "inertia"])

    print("\nK selection results:")
    print(df_k)

    df_k.to_csv(os.path.join(out_dir, "k_selection.csv"), index=False)

    best_k = int(df_k.loc[df_k["silhouette"].idxmax(), "k"])
    best_score = df_k["silhouette"].max()

    print(f"\nBest k = {best_k}")
    print(f"Best silhouette = {round(best_score,4)}")

    # ===============================
    # FINAL CLUSTERING
    # ===============================

    kmeans = KMeans(n_clusters=best_k, n_init=50, random_state=42)
    df["cluster"] = kmeans.fit_predict(X_pca)

    joblib.dump(preprocessor, os.path.join(out_dir, "preprocessor.joblib"))
    joblib.dump(pca, os.path.join(out_dir, "pca.joblib"))
    joblib.dump(kmeans, os.path.join(out_dir, "kmeans.joblib"))

    # ===============================
    # PCA VISUAL
    # ===============================

    X_2d = PCA(n_components=2, random_state=42).fit_transform(X_pca)

    plt.figure(figsize=(8,6))
    sns.scatterplot(x=X_2d[:,0], y=X_2d[:,1], hue=df["cluster"], s=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pca_clusters.png"))
    plt.close()

    # ===============================
    # DENDROGRAM
    # ===============================

    sample = X_pca[np.random.choice(len(X_pca), min(2000, len(X_pca)), replace=False)]
    Z = linkage(sample, method="ward")

    plt.figure(figsize=(12,6))
    dendrogram(Z, truncate_mode="level", p=5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "dendrogram.png"))
    plt.close()

    df.to_csv(os.path.join(out_dir, "globalmart_with_clusters.csv"), index=False)

    # ===============================
    # CLUSTER PROFILES
    # ===============================

    profile = df.groupby("cluster")[numeric_cols].mean()
    profile["Customer_Count"] = df["cluster"].value_counts().sort_index()

    profile.to_csv(os.path.join(out_dir, "cluster_profiles.csv"))

    # ===============================
    # STABILITY TEST
    # ===============================

    stability = []

    for seed in range(10):
        km = KMeans(n_clusters=best_k, n_init=20, random_state=seed)
        labels = km.fit_predict(X_pca)
        stability.append(silhouette_score(X_pca, labels))

    stab_df = pd.DataFrame({
        "run": range(1,11),
        "silhouette": stability
    })

    stab_df.to_csv(os.path.join(out_dir, "stability_test.csv"), index=False)

    print("\nMean stability silhouette:", round(np.mean(stability),4))
    print("Std deviation:", round(np.std(stability),4))

    print(f"\nSaved results to {out_dir}")
    print("="*40)


# =====================================================
# MAIN
# =====================================================

def main():

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    # -------- BASELINE --------
    run_pipeline(
        df.copy(),
        os.path.join(OUTPUT_ROOT, "outputs_baseline"),
        "BASELINE"
    )

    # -------- ENGINEERED --------
    df_eng = df.copy()

    if "Last_Purchase_Days" in df.columns:
        df_eng["Recency"] = df_eng["Last_Purchase_Days"]

    if "Total_Transactions" in df.columns:
        df_eng["Frequency"] = df_eng["Total_Transactions"]

    if all(c in df.columns for c in ["Total_Transactions", "Avg_Basket_Value"]):
        df_eng["Monetary"] = (
            df_eng["Total_Transactions"] * df_eng["Avg_Basket_Value"]
        )

    run_pipeline(
        df_eng,
        os.path.join(OUTPUT_ROOT, "outputs_engineered"),
        "ENGINEERED"
    )


if __name__ == "__main__":
    main()
