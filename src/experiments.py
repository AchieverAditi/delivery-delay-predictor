from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv(Path("data/processed/features.csv"))

# Slack features: promised time vs. what is typical for this seller / route / distance
df["slack_route"] = df["promised_days"] - df["route_avg_days"]
df["slack_seller"] = df["promised_days"] - df["seller_avg_days"]
df["days_per_100km"] = df["promised_days"] / (df["distance_km"] / 100 + 1)

NUM = [
    "n_items", "n_sellers", "n_products", "price_total", "freight_total",
    "weight_total_g", "volume_total_cm3", "distance_km", "promised_days",
    "purchase_hour", "purchase_dow", "purchase_month", "freight_ratio",
    "same_state", "seller_n_past", "seller_late_rate", "seller_avg_days",
    "route_n_past", "route_late_rate", "route_avg_days",
]
CAT = ["category", "seller_state", "customer_state"]

NUM_B = [c for c in NUM if c != "purchase_month"]
NUM_C = [c for c in NUM_B if c not in ("seller_n_past", "route_n_past")]
NUM_D = NUM_C + ["slack_route", "slack_seller", "days_per_100km"]
SETS = {
    "A all features (as before)": NUM,
    "B no purchase_month": NUM_B,
    "C B + no history counters": NUM_C,
    "D C + slack features": NUM_D,
}

# LightGBM copy: categories fixed from the training set
dfg = df.copy()
for c in CAT:
    cats = df.loc[df["split"] == "train", c].dropna().unique()
    dfg[c] = pd.Categorical(dfg[c], categories=cats)


def lift_top10(y, p):
    k = int(len(y) * 0.10)
    top = np.argsort(-p)[:k]
    return y[top].mean() / y.mean()


def make_lr(num):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore",
                                               min_frequency=50))]), CAT),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])


rows = []
for name, num in SETS.items():
    feats = num + CAT

    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    y_va = va["is_late"].values
    lr = make_lr(num).fit(tr[feats], tr["is_late"])
    p = lr.predict_proba(va[feats])[:, 1]
    rows.append({"features": name, "model": "logreg",
                 "roc_auc": roc_auc_score(y_va, p),
                 "pr_auc": average_precision_score(y_va, p),
                 "lift@10%": lift_top10(y_va, p)})

    trg, vag = dfg[dfg["split"] == "train"], dfg[dfg["split"] == "val"]
    gbm = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.03, num_leaves=15,
        min_child_samples=200, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.7, reg_lambda=5.0, random_state=42, verbose=-1,
    )
    gbm.fit(
        trg[feats], trg["is_late"],
        eval_X=vag[feats], eval_y=vag["is_late"],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    p = gbm.predict_proba(vag[feats])[:, 1]
    rows.append({"features": name, "model": "lightgbm",
                 "roc_auc": roc_auc_score(y_va, p),
                 "pr_auc": average_precision_score(y_va, p),
                 "lift@10%": lift_top10(y_va, p)})

print(pd.DataFrame(rows).round(3).to_string(index=False))