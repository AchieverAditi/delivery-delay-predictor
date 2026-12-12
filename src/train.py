import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROC = Path("data/processed")
Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

NUM = [
    "n_items", "n_sellers", "n_products", "price_total", "freight_total",
    "weight_total_g", "volume_total_cm3", "distance_km", "promised_days",
    "purchase_hour", "purchase_dow", "purchase_month", "freight_ratio",
    "same_state", "seller_n_past", "seller_late_rate", "seller_avg_days",
    "route_n_past", "route_late_rate", "route_avg_days",
]
CAT = ["category", "seller_state", "customer_state"]
FEATURES = NUM + CAT

df = pd.read_csv(PROC / "features.csv")
train = df[df["split"] == "train"].copy()
val = df[df["split"] == "val"].copy()
test = df[df["split"] == "test"].copy()

y_tr, y_va = train["is_late"], val["is_late"]
base_rate = y_tr.mean()


def evaluate(name, y, p):
    k = int(len(y) * 0.10)
    top = np.argsort(-np.asarray(p))[:k]
    top_precision = np.asarray(y)[top].mean()
    return {
        "model": name,
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "precision@top10%": top_precision,
        "lift@top10%": top_precision / y.mean(),
        "recall@top10%": np.asarray(y)[top].sum() / y.sum(),
    }


results = []

# --- Baseline 0: predict the training late rate for everyone ---
results.append(evaluate("constant (train rate)", y_va, np.full(len(val), base_rate)))

# --- Baseline 1: logistic regression ---
pre = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ]), NUM),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=50)),
    ]), CAT),
])
logreg = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])
logreg.fit(train[FEATURES], y_tr)
p_lr_val = logreg.predict_proba(val[FEATURES])[:, 1]
results.append(evaluate("logistic regression", y_va, p_lr_val))

# --- LightGBM (categories fixed from the training set) ---
for c in CAT:
    cats = train[c].dropna().unique()
    for part in (train, val, test):
        part[c] = pd.Categorical(part[c], categories=cats)

gbm = lgb.LGBMClassifier(
    n_estimators=2000, learning_rate=0.03, num_leaves=31,
    min_child_samples=50, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1,
)
gbm.fit(
    train[FEATURES], y_tr,
    eval_set=[(val[FEATURES], y_va)],
    eval_metric="average_precision",
    callbacks=[lgb.early_stopping(100, verbose=False)],
)
p_gbm_val = gbm.predict_proba(val[FEATURES])[:, 1]
results.append(evaluate("LightGBM", y_va, p_gbm_val))
print("LightGBM best iteration:", gbm.best_iteration_)

table = pd.DataFrame(results).set_index("model")
print("\n=== VALIDATION RESULTS (Apr-May 2018) ===")
print(f"late rate in val: {y_va.mean():.3f}")
print(table.round(3).to_string())

imp = pd.Series(
    gbm.booster_.feature_importance(importance_type="gain"), index=FEATURES
).sort_values(ascending=False)
print("\nTop 10 LightGBM features (gain):")
print((imp / imp.sum()).head(10).round(3).to_string())

# --- Save artifacts; test predictions are saved but NOT scored yet ---
joblib.dump(gbm, "models/lgbm.joblib")
joblib.dump(logreg, "models/logreg.joblib")
preds = pd.concat([
    val.assign(p_lgbm=p_gbm_val, p_logreg=p_lr_val),
    test.assign(
        p_lgbm=gbm.predict_proba(test[FEATURES])[:, 1],
        p_logreg=logreg.predict_proba(test[FEATURES])[:, 1],
    ),
])[["order_id", "split", "is_late", "p_lgbm", "p_logreg"]]
preds.to_csv(PROC / "predictions.csv", index=False)
table.round(4).to_json("reports/val_metrics.json", orient="index", indent=2)
print("\nSaved models/, data/processed/predictions.csv, reports/val_metrics.json")