# explainability_shap.py
# Stable SHAP explainability for clustering using surrogate XGBoost model

import os
import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

# ===============================
# PATHS
# ===============================

BASE_DIR = os.path.dirname(__file__)
ENGINEERED_OUT = os.path.join(BASE_DIR, "..", "outputs", "outputs_engineered")

DATA_PATH = os.path.join(ENGINEERED_OUT, "globalmart_with_personas.csv")
PREPROCESSOR_PATH = os.path.join(ENGINEERED_OUT, "preprocessor.joblib")
PCA_PATH = os.path.join(ENGINEERED_OUT, "pca.joblib")

SAVE_DIR = os.path.join(ENGINEERED_OUT, "explainability")
os.makedirs(SAVE_DIR, exist_ok=True)

# ===============================
# LOAD DATA
# ===============================

print("\nLoading engineered clustered dataset...")
df = pd.read_csv(DATA_PATH)

y = df["cluster"].values
X_raw = df.drop(columns=["cluster", "Persona"], errors="ignore")

# ===============================
# SAMPLE FOR SPEED
# ===============================

SAMPLE_SIZE = 5000
if len(X_raw) > SAMPLE_SIZE:
    rng = np.random.RandomState(42)
    idx = rng.choice(len(X_raw), SAMPLE_SIZE, replace=False)
    X_raw = X_raw.iloc[idx]
    y = y[idx]

# ===============================
# LOAD PIPELINE
# ===============================

preprocessor = joblib.load(PREPROCESSOR_PATH)
pca = joblib.load(PCA_PATH)

X_processed = preprocessor.transform(X_raw)
X_pca = pca.transform(X_processed)

X_pca = np.asarray(X_pca)

# ===============================
# TRAIN SURROGATE CLASSIFIER
# ===============================

print("\nTraining surrogate classifier...")

X_train, X_test, y_train, y_test = train_test_split(
    X_pca,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    eval_metric="mlogloss",
    random_state=42,
    tree_method="hist"
)

model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test))
print(f"Surrogate model accuracy: {acc:.4f}")

# ===============================
# SHAP EXPLANATIONS (MODERN API)
# ===============================

print("\nGenerating SHAP explanations...")

explainer = shap.Explainer(model, X_train)
shap_values = explainer(X_test)

# ===============================
# PLOTS
# ===============================

plt.figure()
shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "shap_summary.png"), dpi=300)
plt.close()

plt.figure()
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "shap_feature_importance.png"), dpi=300)
plt.close()

# ===============================
# SAVE NUMERIC IMPORTANCE
# ===============================

mean_importance = np.abs(shap_values.values).mean(axis=0).ravel()

shap_df = pd.DataFrame({
    "PCA_Component": [f"PC{i+1}" for i in range(mean_importance.shape[0])],
    "Mean_SHAP_Impact": mean_importance
}).sort_values("Mean_SHAP_Impact", ascending=False)

shap_df.to_csv(
    os.path.join(SAVE_DIR, "shap_importance_values.csv"),
    index=False
)

print("\nSHAP plots + importance saved to:", SAVE_DIR)
print("\nEXPLAINABILITY COMPLETE")
