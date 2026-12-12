import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/processed/features.csv", parse_dates=["order_purchase_timestamp"])
df["slack_route"] = df["promised_days"] - df["route_avg_days"]
df["slack_seller"] = df["promised_days"] - df["seller_avg_days"]
df["days_per_100km"] = df["promised_days"] / (df["distance_km"] / 100 + 1)

NUM = [
    "n_items", "n_sellers", "n_products", "price_total", "freight_total",
    "weight_total_g", "volume_total_cm3", "distance_km", "promised_days",
    "purchase_hour", "purchase_dow", "freight_ratio", "same_state",
    "seller_late_rate", "seller_avg_days", "route_late_rate", "route_avg_days",
    "slack_route", "slack_seller", "days_per_100km",
]
CAT = ["category", "seller_state", "customer_state"]
FULL = NUM + CAT
for c in CAT:
    df[c] = df[c].astype("category")

SMALL = ["slack_route", "slack_seller", "promised_days",
         "route_late_rate", "seller_late_rate"]
MONO = [-1, -1, -1, 1, 1]  # more slack/longer promise -> less late; more past lateness -> more late

ts = df["order_purchase_timestamp"]
df["month"] = ts.dt.to_period("M")
BASE = dict(learning_rate=0.03, num_leaves=15, min_child_samples=200,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_lambda=5.0, random_state=42, verbose=-1)

rows = []
for m in pd.period_range("2017-07", "2018-08", freq="M"):
    tr = df[ts < m.start_time - pd.Timedelta(days=30)]
    te = df[df["month"] == m]
    y = te["is_late"].values
    if len(np.unique(y)) < 2:
        continue

    full = lgb.LGBMClassifier(n_estimators=100, **BASE).fit(tr[FULL], tr["is_late"])
    mono = lgb.LGBMClassifier(
        n_estimators=150, monotone_constraints=MONO, **BASE
    ).fit(tr[SMALL], tr["is_late"])
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegression(max_iter=1000))
    lr.fit(tr[["slack_route", "slack_seller"]], tr["is_late"])

    rows.append({
        "month": str(m),
        "late_rate": round(y.mean(), 3),
        "A_full_lgbm": roc_auc_score(y, full.predict_proba(te[FULL])[:, 1]),
        "B_mono_lgbm": roc_auc_score(y, mono.predict_proba(te[SMALL])[:, 1]),
        "C_slack_logreg": roc_auc_score(
            y, lr.predict_proba(te[["slack_route", "slack_seller"]])[:, 1]),
        "corr(dist,promise)": te["distance_km"].corr(te["promised_days"]),
    })

out = pd.DataFrame(rows).set_index("month")
print(out.round(3).to_string())
print("\nMean ROC-AUC, all months:")
print(out[["A_full_lgbm", "B_mono_lgbm", "C_slack_logreg"]].mean().round(3).to_string())
print("\nMean ROC-AUC, 2018-07 and 2018-08 only:")
print(out.loc[["2018-07", "2018-08"],
              ["A_full_lgbm", "B_mono_lgbm", "C_slack_logreg"]].mean().round(3).to_string())