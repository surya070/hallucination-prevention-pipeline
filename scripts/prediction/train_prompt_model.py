import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, RocCurveDisplay
)
from sklearn.calibration import calibration_curve
import xgboost as xgb
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/prompt_features.csv")
print("Dataset loaded:", len(df))
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Drop non-feature columns
DROP_COLS = ["prompt_id", "prompt", "risk_label", "composite_risk_score", "risk_score"]
feature_cols = [c for c in df.columns if c not in DROP_COLS]

X = df[feature_cols].values
y = df["risk_label"].values

print(f"Feature matrix shape: {X.shape}")
print(f"Label distribution — 0: {(y==0).sum()}, 1: {(y==1).sum()}")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ---- Logistic Regression (baseline) ----
lr_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced"))
])

print("\nRunning 5-fold CV for Logistic Regression...")
lr_cv = cross_validate(
    lr_pipe, X, y, cv=cv,
    scoring=["accuracy", "f1", "roc_auc"],
    return_train_score=True,
    n_jobs=-1
)

print("\n=== Logistic Regression 5-Fold CV ===")
print(f"  Accuracy : {lr_cv['test_accuracy'].mean():.4f} ± {lr_cv['test_accuracy'].std():.4f}")
print(f"  F1       : {lr_cv['test_f1'].mean():.4f} ± {lr_cv['test_f1'].std():.4f}")
print(f"  ROC-AUC  : {lr_cv['test_roc_auc'].mean():.4f} ± {lr_cv['test_roc_auc'].std():.4f}")

# ---- XGBoost ----
xgb_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ))
])

print("\nRunning 5-fold CV for XGBoost...")
xgb_cv = cross_validate(
    xgb_pipe, X, y, cv=cv,
    scoring=["accuracy", "f1", "roc_auc"],
    return_train_score=True,
    n_jobs=-1
)

print("\n=== XGBoost 5-Fold CV ===")
print(f"  Accuracy : {xgb_cv['test_accuracy'].mean():.4f} ± {xgb_cv['test_accuracy'].std():.4f}")
print(f"  F1       : {xgb_cv['test_f1'].mean():.4f} ± {xgb_cv['test_f1'].std():.4f}")
print(f"  ROC-AUC  : {xgb_cv['test_roc_auc'].mean():.4f} ± {xgb_cv['test_roc_auc'].std():.4f}")

# ---- Choose best model (by ROC-AUC) ----
lr_auc  = lr_cv['test_roc_auc'].mean()
xgb_auc = xgb_cv['test_roc_auc'].mean()

if xgb_auc >= lr_auc:
    best_pipe = xgb_pipe
    best_name = "XGBoost"
else:
    best_pipe = lr_pipe
    best_name = "Logistic Regression"

print(f"\nBest model: {best_name} (ROC-AUC: {max(lr_auc, xgb_auc):.4f})")

# ---- Final evaluation on held-out 20% ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"\nTraining {best_name} on 80% split...")
best_pipe.fit(X_train, y_train)

y_pred  = best_pipe.predict(X_test)
y_proba = best_pipe.predict_proba(X_test)[:, 1]

def risk_category(score):
    if score < 0.35:
        return "LOW"
    elif score < 0.65:
        return "MEDIUM"
    else:
        return "HIGH"

# Sample predictions
print("\nSample Predictions:")
test_df = df.iloc[
    pd.Series(range(len(df))).sample(frac=0.2, random_state=42).index
].reset_index(drop=True)

for i in range(min(5, len(test_df))):
    print(f"  Prompt : {str(test_df.iloc[i]['prompt'])[:80]}...")
    print(f"  Score  : {round(y_proba[i], 4)}")
    print(f"  Level  : {risk_category(y_proba[i])}")
    print("  " + "-" * 60)

print("\n=== Final Held-Out Test Set ===")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"F1       : {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_proba):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ---- Evaluation plots ----
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

RocCurveDisplay.from_predictions(y_test, y_proba, ax=axes[0], name=best_name)
axes[0].set_title("ROC Curve — Prompt Risk Model")

prob_true, prob_pred = calibration_curve(y_test, y_proba, n_bins=10)
axes[1].plot(prob_pred, prob_true, marker="o", label=best_name)
axes[1].plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
axes[1].set_xlabel("Mean predicted probability")
axes[1].set_ylabel("Fraction of positives")
axes[1].set_title("Calibration Curve — Prompt Risk Model")
axes[1].legend()

plt.tight_layout()
plt.savefig("models/prompt_evaluation.png", dpi=150)
print("\nSaved evaluation plots to models/prompt_evaluation.png")

# ---- Save artifacts ----
joblib.dump(best_pipe,    "models/prompt_model.pkl")
joblib.dump(feature_cols, "models/prompt_feature_columns.pkl")
print("Model saved to models/prompt_model.pkl")
print("Feature columns saved to models/prompt_feature_columns.pkl")
