import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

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
FEATURES = NUM + CAT
for c in CAT:
    df[c] = df[c].astype("category")

ts = df["order_purchase_timestamp"]
df["month"] = ts.dt.to_period("M")

PARAMS = dict(
    n_estimators=100, learning_rate=0.03, num_leaves=15, min_child_samples=200,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
    random_state=42, verbose=-1,
)


def auc(y, s):
    sub = pd.DataFrame({"y": y, "s": s}).dropna()
    return roc_auc_score(sub["y"], sub["s"]) if sub["y"].nunique() > 1 else np.nan


rows = []
for m in pd.period_range("2017-07", "2018-08", freq="M"):
    cutoff = m.start_time - pd.Timedelta(days=30)  # labels arrive with a delay
    tr = df[ts < cutoff]
    te = df[df["month"] == m]
    if te["is_late"].nunique() < 2:
        continue
    model = lgb.LGBMClassifier(**PARAMS).fit(tr[FEATURES], tr["is_late"])
    p = model.predict_proba(te[FEATURES])[:, 1]
    y = te["is_late"].values
    k = int(len(y) * 0.10)
    top = np.argsort(-p)[:k]
    rows.append({
        "month": str(m),
        "orders": len(te),
        "late_rate": round(y.mean(), 3),
        "model_auc": round(roc_auc_score(y, p), 3),
        "pr_auc": round(average_precision_score(y, p), 3),
        "lift@10%": round(y[top].mean() / y.mean(), 2),
        "auc_promise(-)": round(auc(y, -te["promised_days"]), 3),
        "auc_distance": round(auc(y, te["distance_km"]), 3),
        "auc_route_rate": round(auc(y, te["route_late_rate"]), 3),
        "auc_slack(-)": round(auc(y, -te["slack_route"]), 3),
        "avg_promised": round(te["promised_days"].mean(), 1),
        "avg_route_days": round(te["route_avg_days"].mean(), 1),
    })

print(pd.DataFrame(rows).to_string(index=False))